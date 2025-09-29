#!/usr/bin/env python3
"""
Working Enhanced Dashboard - Simplified Version
Fixed auto-close issue with proper error handling
"""

import tkinter as tk
from tkinter import ttk
import threading
import time
import queue
import cv2
import numpy as np
from collections import Counter, deque
from datetime import datetime
import json

class WorkingEnhancedDashboard:
    def __init__(self):
        """Initialize the working enhanced dashboard"""
        try:
            # Set matplotlib backend first
            import matplotlib
            matplotlib.use('TkAgg')

            self.root = tk.Tk()
            self.root.title("🤖 Enhanced Behavioral Biometrics Dashboard")
            self.root.geometry("1400x900")
            self.root.configure(bg='#2E3440')

            # Emotion data storage
            self.emotion_history = deque(maxlen=100)
            self.current_emotion = "neutral"
            self.confidence = 0.0
            self.session_start = time.time()

            # Data queues
            self.data_queue = queue.Queue()
            self.frame_queue = queue.Queue(maxsize=1)

            # State
            self.is_monitoring = False

            print("🔧 Setting up dashboard...")
            self.setup_ui()
            self.start_update_thread()
            print("✅ Dashboard ready!")

        except Exception as e:
            print(f"❌ Dashboard initialization error: {e}")
            import traceback
            traceback.print_exc()
            raise

    def setup_ui(self):
        """Setup the dashboard UI"""
        try:
            # Main container
            main_frame = ttk.Frame(self.root)
            main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

            # Title
            title_label = ttk.Label(main_frame, text="🚀 Real-time Emotion Analysis Dashboard",
                                   font=("Arial", 18, "bold"), foreground="#88C0D0")
            title_label.pack(pady=15)

            # Controls
            control_frame = ttk.LabelFrame(main_frame, text="🎮 Controls", padding=10)
            control_frame.pack(fill=tk.X, pady=10)

            self.start_btn = tk.Button(control_frame, text="▶️ Start Monitoring",
                                      command=self.start_monitoring, bg="#A3BE8C", fg="#2E3440")
            self.start_btn.pack(side=tk.LEFT, padx=5)

            self.stop_btn = tk.Button(control_frame, text="⏹️ Stop & Summary",
                                     command=self.stop_monitoring, bg="#BF616A", fg="white", state=tk.DISABLED)
            self.stop_btn.pack(side=tk.LEFT, padx=5)

            # Content area
            content_frame = ttk.Frame(main_frame)
            content_frame.pack(fill=tk.BOTH, expand=True)

            # Left panel - Status
            left_panel = ttk.LabelFrame(content_frame, text="📊 Live Status", padding=15)
            left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

            # Current emotion
            self.emotion_label = tk.Label(left_panel, text="neutral (0.0%)",
                                         font=("Arial", 16, "bold"), fg="#88C0D0")
            self.emotion_label.pack(pady=10)

            # Duration
            self.duration_label = tk.Label(left_panel, text="00:00:00",
                                          font=("Arial", 14), fg="#A3BE8C")
            self.duration_label.pack(pady=10)

            # Right panel - Camera and Analytics
            right_panel = ttk.Frame(content_frame)
            right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

            # Camera preview
            camera_frame = ttk.LabelFrame(right_panel, text="📹 Camera Preview", padding=10)
            camera_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

            self.camera_label = tk.Label(camera_frame, bg="#2E3440")
            self.camera_label.pack(fill=tk.BOTH, expand=True)

            # Analytics
            analytics_frame = ttk.LabelFrame(right_panel, text="📊 Analytics", padding=10)
            analytics_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

            # Simple analytics display
            self.analytics_text = tk.Text(analytics_frame, height=8, bg="#3B4252", fg="#ECEFF4")
            self.analytics_text.pack(fill=tk.BOTH, expand=True)

            # Status bar
            status_frame = ttk.Frame(main_frame, relief="sunken")
            status_frame.pack(fill=tk.X, pady=(10, 0))

            self.status_label = tk.Label(status_frame, text="🟢 Ready",
                                        font=("Arial", 10), bg="#3B4252", fg="#A3BE8C")
            self.status_label.pack(side=tk.LEFT, padx=10, pady=5)

            print("✅ UI setup completed")

        except Exception as e:
            print(f"❌ UI setup error: {e}")
            raise

    def start_update_thread(self):
        """Start update thread"""
        def update_ui():
            while True:
                try:
                    # Update emotion display
                    if not self.data_queue.empty():
                        emotion, confidence = self.data_queue.get_nowait()
                        self.current_emotion = emotion
                        self.confidence = confidence
                        self.emotion_label.config(text=f"{emotion.upper()} ({confidence*100:.1f}%)")

                        # Update history
                        self.emotion_history.append({
                            'emotion': emotion,
                            'confidence': confidence,
                            'timestamp': time.time()
                        })

                    # Update duration
                    elapsed = int(time.time() - self.session_start)
                    hours, remainder = divmod(elapsed, 3600)
                    minutes, seconds = divmod(remainder, 60)
                    self.duration_label.config(text=f"{hours:02d}:{minutes:02d}:{seconds:02d}")

                    # Update camera preview
                    if not self.frame_queue.empty():
                        frame = self.frame_queue.get_nowait()
                        self.update_camera_preview(frame)

                    # Update analytics
                    self.update_analytics()

                    # Update status
                    if self.is_monitoring:
                        self.status_label.config(text="🟢 Monitoring Active", fg="#A3BE8C")
                    else:
                        self.status_label.config(text="🟢 Ready", fg="#A3BE8C")

                    self.root.update()
                    time.sleep(0.1)

                except Exception as e:
                    print(f"Update error: {e}")
                    time.sleep(0.1)

        thread = threading.Thread(target=update_ui, daemon=True)
        thread.start()

    def update_camera_preview(self, frame):
        """Update camera preview with optimized performance"""
        try:
            # Show camera preview, hide status
            self.camera_status_label.pack_forget()
            self.camera_label.pack(fill=tk.BOTH, expand=True)

            # Optimize frame size for better performance
            height, width = frame.shape[:2]
            target_size = (320, 240)  # Smaller size for better performance

            # Only resize if significantly larger
            if height > target_size[1] + 50 or width > target_size[0] + 50:
                frame = cv2.resize(frame, target_size)

            # Convert BGR to RGB (faster conversion)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Use JPEG encoding for better compression (faster than PPM)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]  # Slightly higher quality
            _, encoded_img = cv2.imencode('.jpg', rgb_frame, encode_param)

            # Create PhotoImage from JPEG data
            image = tk.PhotoImage(data=encoded_img.tobytes())

            # Update label
            self.camera_label.config(image=image)
            self.camera_label.image = image  # Keep reference

        except Exception as e:
            print(f"Camera preview error: {e}")
            # Show error status
            self.camera_label.pack_forget()
            self.camera_status_label.config(text="❌ Camera Error", fg="#BF616A")
            self.camera_status_label.pack(pady=20)

    def update_analytics(self):
        """Update analytics display"""
        try:
            if len(self.emotion_history) > 0:
                emotions = [entry['emotion'] for entry in self.emotion_history]
                confidences = [entry['confidence'] for entry in self.emotion_history]

                emotion_counts = Counter(emotions)
                avg_confidence = np.mean(confidences) if confidences else 0

                stats = "📊 ANALYTICS\n" + "="*30 + "\n"
                stats += f"Total Detections: {len(emotions)}\n"
                stats += f"Avg Confidence: {avg_confidence:.3f}\n\n"

                for emotion, count in emotion_counts.most_common():
                    percentage = (count / len(emotions)) * 100
                    stats += f"{emotion}: {count} ({percentage:.1f}%)\n"

                self.analytics_text.delete(1.0, tk.END)
                self.analytics_text.insert(1.0, stats)

        except Exception as e:
            print(f"Analytics error: {e}")

    def start_monitoring(self):
        """Start monitoring"""
        self.is_monitoring = True
        self.session_start = time.time()
        self.emotion_history.clear()

        self.start_btn.config(state=tk.DISABLED, bg="#81A1C1")
        self.stop_btn.config(state=tk.NORMAL, bg="#BF616A")

        # Start demo data generation
        def generate_demo_data():
            emotions = ['happy', 'sad', 'angry', 'surprised', 'neutral']
            while self.is_monitoring:
                emotion = random.choice(emotions)
                confidence = random.uniform(0.7, 0.95)
                self.data_queue.put((emotion, confidence))
                time.sleep(0.5)

        thread = threading.Thread(target=generate_demo_data, daemon=True)
        thread.start()

    def stop_monitoring(self):
        """Stop monitoring"""
        self.is_monitoring = False
        self.start_btn.config(state=tk.NORMAL, bg="#A3BE8C")
        self.stop_btn.config(state=tk.DISABLED, bg="#D08770")

        # Show summary
        self.show_summary()

    def show_summary(self):
        """Show session summary"""
        summary_window = tk.Toplevel(self.root)
        summary_window.title("📊 Session Summary")
        summary_window.geometry("500x400")

        summary_text = tk.Text(summary_window, padx=20, pady=20)
        summary_text.pack(fill=tk.BOTH, expand=True)

        if self.emotion_history:
            emotions = [entry['emotion'] for entry in self.emotion_history]
            emotion_counts = Counter(emotions)

            summary = "📊 SESSION SUMMARY\n" + "="*30 + "\n"
            summary += f"Duration: {time.time() - self.session_start:.1f}s\n"
            summary += f"Total Detections: {len(emotions)}\n\n"

            for emotion, count in emotion_counts.most_common():
                percentage = (count / len(emotions)) * 100
                summary += f"{emotion}: {count} ({percentage:.1f}%)\n"

            summary_text.insert(1.0, summary)
        else:
            summary_text.insert(1.0, "No data collected")

        summary_text.config(state=tk.DISABLED)

    def run(self):
        """Run the dashboard"""
        try:
            print("🚀 Starting dashboard...")
            self.root.mainloop()
        except KeyboardInterrupt:
            print("\n⚠️ Dashboard stopped by user")
        except Exception as e:
            print(f"\n❌ Dashboard error: {e}")
        finally:
            print("👋 Dashboard closed")
            self.root.destroy()

# Test the working dashboard
if __name__ == "__main__":
    import random
    dashboard = WorkingEnhancedDashboard()
    dashboard.run()
