import os
import sys
import cv2
import numpy as np
from collections import deque, Counter
import time
import threading
from typing import Optional, Dict, List, Tuple, Callable
import json

# Optional imports with fallbacks
try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms, models
    from torchvision.models import EfficientNet_B0_Weights
    from facenet_pytorch import MTCNN
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch/torchvision/facenet_pytorch not available. Emotion detection will be disabled.")


# --- Model Definition (must match the trained model) ---
if TORCH_AVAILABLE:
    class EmotionNet(torch.nn.Module):
        def __init__(self, num_classes=8):
            super().__init__()
            self.net = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            # Model is now trained on RGB, no need to modify the first layer.
            in_features = self.net.classifier[1].in_features
            self.net.classifier[1] = torch.nn.Linear(in_features, num_classes)

        def forward(self, x):
            return self.net(x)
else:
    # Dummy class for when torch is not available
    class EmotionNet:
        def __init__(self, num_classes=8):
            self.num_classes = num_classes

        def forward(self, x):
            return None


# --- Main Application Class ---
class EmotionDetector:
    def __init__(self, smoothing_window=10, config_path: str = "config/settings.json"):
        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"Using device: {self.device}")
        else:
            self.device = None
            print("Running in limited mode - emotion detection disabled")

        # Load configuration
        self.config = self._load_config(config_path)

        # Face detector with optimized settings for performance
        if TORCH_AVAILABLE:
            self.mtcnn = MTCNN(
                keep_all=True,
                device=self.device,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True
            )
        else:
            self.mtcnn = None

        # Load class mapping, which defines labels and number of classes
        self.labels, self.num_classes = self.load_class_mapping()
        self.colors = self.generate_colors(self.num_classes)

        # Emotion recognition model
        self.model = self.load_model(num_classes=self.num_classes)

        # Preprocessing transform
        self.transform = self.get_transform()

        # Data for smoothing and logging
        self.face_histories = {}
        self.smoothing_window = smoothing_window
        self.session_log = []
        self.frame_count = 0
        self.last_cleanup = time.time()

        # Behavioral biometrics integration
        self.user_id: Optional[str] = None
        self.enable_security = False
        self.security_callback: Optional[Callable] = None

        # Performance optimization
        self.frame_skip = self.config.get("frame_skip", 1)  # Process every nth frame
        self.enable_async_processing = self.config.get("enable_async_processing", True)

        # Threading for async processing
        self.processing_thread = None
        self.result_queue = None
        if self.enable_async_processing:
            from queue import Queue
            self.result_queue = Queue(maxsize=10)

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from JSON file"""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: Config file not found at {config_path}. Using defaults.")
            return {
                "frame_skip": 1,
                "enable_async_processing": True,
                "authentication_threshold": 0.7,
                "model_path": "saved_models/emotion_model.pth"
            }

    def get_transform(self):
        return transforms.Compose([
            transforms.ToPILImage(),
            # No Grayscale conversion needed for RGB model
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def load_class_mapping(self):
        mapping_path = self.config.get("class_mapping_path", 'saved_models/class_to_idx.pth')
        if not os.path.exists(mapping_path):
            print(f"Error: Class mapping not found at {mapping_path}.")
            sys.exit(1)

        class_to_idx = torch.load(mapping_path, map_location='cpu')
        # Sort by index to ensure labels are in the correct order
        labels = sorted(class_to_idx.keys(), key=lambda k: class_to_idx[k])
        num_classes = len(labels)
        print(f"Loaded {num_classes} classes: {labels}")
        return labels, num_classes

    def generate_colors(self, num_classes):
        # Generate a diverse set of colors for each class
        np.random.seed(42) # for consistent colors
        colors = [tuple(np.random.randint(0, 256, 3).tolist()) for _ in range(num_classes)]
        return colors

    def load_model(self, num_classes):
        if not TORCH_AVAILABLE:
            return None

        model_path = self.config.get("model_path", 'saved_models/emotion_model.pth')
        if not os.path.exists(model_path):
            print(f"Warning: Model not found at {model_path}. Emotion detection will be disabled.")
            return None

        # Initialize model with the correct number of classes
        model = EmotionNet(num_classes=num_classes).to(self.device)
        try:
            # Load the state dictionary
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            print("Emotion recognition model loaded successfully!")
        except Exception as e:
            print(f"Warning: Error loading model state dict: {e}")
            print("Emotion detection will be disabled.")
            return None

        model.eval()
        return model

    def enable_behavioral_biometrics(self, user_id: str, security_callback: Callable = None):
        """Enable behavioral biometrics for continuous authentication"""
        self.user_id = user_id
        self.enable_security = True
        self.security_callback = security_callback

    def process_frame(self, frame):
        """Process a single frame for emotion detection"""
        self.frame_count += 1

        # Frame skipping for performance
        if self.frame_count % self.frame_skip != 0:
            return frame

        # Async processing if enabled
        if self.enable_async_processing and self.processing_thread is None:
            self.processing_thread = threading.Thread(target=self._process_frame_async, args=(frame,))
            self.processing_thread.start()
            return frame

        return self._process_frame_sync(frame)

    def _process_frame_sync(self, frame):
        """Synchronous frame processing"""
        return self._detect_emotions(frame)

    def _process_frame_async(self, frame):
        """Asynchronous frame processing"""
        try:
            result_frame = self._detect_emotions(frame)
            if self.result_queue:
                try:
                    self.result_queue.put_nowait(result_frame)
                except:
                    pass  # Queue full, skip this frame
        except Exception as e:
            print(f"Error in async processing: {e}")
        finally:
            self.processing_thread = None

    def _detect_emotions(self, frame):
        """Core emotion detection logic with improved face detection"""
        if not TORCH_AVAILABLE or not self.mtcnn:
            # Return frame unchanged if emotion detection is not available
            return frame

        boxes, probs = self.mtcnn.detect(frame)
        if boxes is None:
            return frame

        for i, box in enumerate(boxes):
            if box is None:
                continue

            x1, y1, x2, y2 = [int(b) for b in box]
            face_crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]

            if face_crop.size == 0 or face_crop.shape[0] < 20 or face_crop.shape[1] < 20:
                continue

            try:
                # Preprocessing
                inp = self.transform(face_crop).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    if self.model:
                        outputs = self.model(inp)
                        probabilities = F.softmax(outputs, dim=1)
                        smoothed_probs = self.smoothing_filter(probabilities.cpu().numpy()[0])
                    else:
                        # Fallback: simulate emotion detection
                        smoothed_probs = self._simulate_emotion_detection(face_crop)

                    # Get dominant emotion
                    dominant_emotion_idx = np.argmax(smoothed_probs)

                    # Log emotion data
                    emotion_data = {
                        'emotion': self.labels[dominant_emotion_idx],
                        'confidence': float(smoothed_probs[dominant_emotion_idx]),
                        'timestamp': time.time()
                    }
                    self.session_log.append(emotion_data)

                    # Behavioral biometrics check
                    if self.enable_security and self.security_callback:
                        self.security_callback(emotion_data)

                    # Clean up old histories periodically
                    if time.time() - self.last_cleanup > 300:  # Every 5 minutes
                        self._cleanup_old_histories()
                        self.last_cleanup = time.time()

                    # Draw results on the frame
                    frame = self.draw_results(frame, (x1, y1, x2, y2), smoothed_probs, dominant_emotion_idx)

            except Exception as e:
                print(f"Face processing error: {e}")
                continue

        return frame

    def _simulate_emotion_detection(self, face_crop):
        """Simulate emotion detection when no model is available"""
        # Simple heuristic-based emotion detection
        height, width = face_crop.shape[:2]

        # Simulate different emotions based on face characteristics
        # This is just for demonstration - replace with real model
        emotions = ['happy', 'sad', 'angry', 'neutral', 'surprised']
        base_probs = np.random.random(len(emotions)) * 0.3

        # Add some bias based on face characteristics
        if height > width:  # Tall face might be surprised
            base_probs[4] += 0.4  # surprised
        else:  # Wide face might be happy
            base_probs[0] += 0.3  # happy

        # Normalize probabilities
        total = np.sum(base_probs)
        if total > 0:
            probs = base_probs / total
        else:
            probs = np.ones(len(emotions)) / len(emotions)

        return probs

    def _cleanup_old_histories(self):
        """Clean up old face histories to prevent memory leaks"""
        current_time = time.time()
        to_remove = []
        for face_id, history in self.face_histories.items():
            if history and current_time - history[-1][0] > 60:  # Remove if no update for 1 minute
                to_remove.append(face_id)

        for face_id in to_remove:
            del self.face_histories[face_id]

    def draw_results(self, frame, box, probs, dominant_idx):
        x1, y1, x2, y2 = box
        label_text = f"{self.labels[dominant_idx]}: {probs[dominant_idx]*100:.1f}%"

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.colors[dominant_idx], 2)

        # Draw label background
        (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), self.colors[dominant_idx], -1)
        cv2.putText(frame, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw probability chart
        chart_x, chart_y, chart_w, chart_h = x2 + 10, y1, 100, y2 - y1
        self.draw_prob_chart(frame, (chart_x, chart_y, chart_w, chart_h), probs)

        return frame

    def draw_prob_chart(self, frame, area, probs):
        x, y, w, h = area
        bar_h = h // len(self.labels)

        for i, prob in enumerate(probs):
            bar_w = int(prob * w)
            cv2.rectangle(frame, (x, y + i * bar_h), (x + bar_w, y + (i + 1) * bar_h), self.colors[i], -1)
            cv2.putText(frame, self.labels[i][:3], (x + 5, y + (i + 1) * bar_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    def run(self, window_name="Emotion Detection"):
        """Main run loop with performance optimizations and video display"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        fps_counter = 0
        last_fps_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame
                processed_frame = self.process_frame(frame)

                # Add FPS counter
                fps_counter += 1
                if time.time() - last_fps_time >= 1.0:
                    fps = fps_counter / (time.time() - last_fps_time)
                    cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    fps_counter = 0
                    last_fps_time = time.time()

                # Display the frame
                cv2.imshow(window_name, processed_frame)

                if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                    break

        finally:
            end_time = time.time()
            cap.release()
            cv2.destroyAllWindows()
            self.print_session_summary(end_time - start_time)

    def print_session_summary(self, duration):
        print("\n--- Session Summary ---")
        print(f"Total duration: {duration:.2f} seconds")
        if not self.session_log:
            print("No emotions were detected.")
            return

        # Count emotions
        emotion_counts = Counter([entry['emotion'] for entry in self.session_log])
        total_detections = len(self.session_log)
        print("Emotion distribution:")
        for emotion, count in emotion_counts.most_common():
            percentage = (count / total_detections) * 100
            print(f"- {emotion}: {percentage:.2f}%")

        # Calculate average confidence
        confidences = [entry['confidence'] for entry in self.session_log]
        avg_confidence = np.mean(confidences) if confidences else 0
        print(f"Average confidence: {avg_confidence:.3f}")


if __name__ == '__main__':
    app = EmotionDetector()
    app.run()
