#!/usr/bin/env python3
"""
Simplified Emotion Detection Dashboard
Core functionality only - clean, familiar interface with no lag
"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import time
import threading
import queue
from collections import deque, Counter

class SimpleEmotionDashboard:
    """
    Clean, responsive emotion detection dashboard
    Core functionality: camera + emotion detection + display
    """

    def __init__(self, window_title="Emotion Detection System"):
        # Initialize main window
        self.window = tk.Tk()
        self.window.title(window_title)
        self.window.geometry("1200x800")
        self.window.minsize(900, 600)
        self.window.configure(bg='#f5f5f5')

        # Camera setup
        self.cap = None
        self.camera_available = False
        self.init_camera()

        # UI state
        self.is_running = False
        self.emotion_history = deque(maxlen=50)
        self.current_emotion = "neutral"
        self.current_confidence = 0.0

        # Threading
        self.frame_queue = queue.Queue(maxsize=2)

        # Create clean interface
        self.setup_clean_ui()

        # Start camera thread if available
        if self.camera_available:
            self.camera_thread = threading.Thread(target=self._camera_worker, daemon=True)
            self.camera_thread.start()

        # Start UI updates
        self.window.after(100, self.update_ui)
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    def init_camera(self):
        """Initialize camera with optimal settings"""
        try:
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows optimization
            if not self.cap.isOpened():
                raise Exception("Camera not accessible")

            # Optimize camera settings for performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer lag

            self.camera_available = True
            print("✅ Camera ready")

        except Exception as e:
            print(f"❌ Camera error: {e}")
            self.camera_available = False

    def setup_clean_ui(self):
        """Create clean, familiar interface with no overlaps"""
        # Configure modern styling
        self.configure_modern_styles()

        # Main container with proper spacing
        main_container = ttk.Frame(self.window, padding="20")
        main_container.pack(fill=tk.BOTH, expand=True)

        # Configure responsive grid
        main_container.columnconfigure(0, weight=1)
        main_container.columnconfigure(1, weight=2)
        main_container.rowconfigure(0, weight=1)

        # Left panel - clean and simple
        self.create_left_panel(main_container)

        # Right panel - camera and results
        self.create_right_panel(main_container)

        # Clean status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.window,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=5
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def configure_modern_styles(self):
        """Configure clean, modern styling"""
        style = ttk.Style()
        style.theme_use('clam')

        # Clean color scheme
        style.configure('TFrame', background='#ffffff')
        style.configure('TLabel', background='#ffffff', foreground='#2c3e50')
        style.configure('TButton', padding=10, font=('Arial', 10))
        style.configure('Accent.TButton', background='#3498db', foreground='white')

        style.map('Accent.TButton',
                 background=[('active', '#2980b9')],
                 relief=[('pressed', 'sunken')])

        style.configure('Card.TFrame', background='#ffffff', relief='raised')
        style.configure('TLabelFrame', background='#ffffff', relief='flat')
        style.configure('TLabelFrame.Label', background='#ffffff', foreground='#2c3e50', font=('Arial', 11, 'bold'))

    def create_left_panel(self, parent):
        """Create clean left control panel"""
        left_panel = ttk.LabelFrame(
            parent,
            text="Controls",
            padding="20"
        )
        left_panel.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Configure left panel grid
        left_panel.columnconfigure(0, weight=1)
        for i in range(6):
            left_panel.rowconfigure(i, weight=1)

        # Clean button layout
        button_frame = ttk.Frame(left_panel)
        button_frame.grid(row=0, column=0, pady=15)

        self.start_btn = ttk.Button(
            button_frame,
            text="▶️ Start Detection",
            command=self.start_detection,
            style='Accent.TButton',
            width=18
        )
        self.start_btn.pack(side=tk.LEFT, padx=5)

        self.stop_btn = ttk.Button(
            button_frame,
            text="⏹️ Stop Detection",
            command=self.stop_detection,
            width=18,
            state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        # Current status card
        status_card = ttk.LabelFrame(left_panel, text="Current Status", padding="15")
        status_card.grid(row=1, column=0, sticky="ew", pady=10)

        ttk.Label(status_card, text="Emotion:", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky='w', pady=2)
        self.emotion_var = tk.StringVar(value="None")
        ttk.Label(status_card, textvariable=self.emotion_var, foreground="#3498db").grid(row=0, column=1, sticky='w', padx=10, pady=2)

        ttk.Label(status_card, text="Confidence:", font=('Arial', 10, 'bold')).grid(row=1, column=0, sticky='w', pady=2)
        self.confidence_var = tk.StringVar(value="0.0%")
        ttk.Label(status_card, textvariable=self.confidence_var, foreground="#e74c3c").grid(row=1, column=1, sticky='w', padx=10, pady=2)

        # Simple stats
        stats_card = ttk.LabelFrame(left_panel, text="Statistics", padding="15")
        stats_card.grid(row=2, column=0, sticky="ew", pady=10)

        ttk.Label(stats_card, text="Detections:", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky='w', pady=2)
        self.detections_var = tk.StringVar(value="0")
        ttk.Label(stats_card, textvariable=self.detections_var).grid(row=0, column=1, sticky='w', padx=10, pady=2)

        # Emotion breakdown (simple)
        emo_card = ttk.LabelFrame(left_panel, text="Emotion Count", padding="15")
        emo_card.grid(row=3, column=0, sticky="ew", pady=10)

        self.emo_vars = {
            'happy': tk.IntVar(value=0),
            'sad': tk.IntVar(value=0),
            'angry': tk.IntVar(value=0),
            'neutral': tk.IntVar(value=0)
        }

        for i, (emo, var) in enumerate(self.emo_vars.items()):
            frame = ttk.Frame(emo_card)
            frame.pack(fill=tk.X, pady=2)

            ttk.Label(frame, text=emo.capitalize(), width=8, anchor='w').pack(side=tk.LEFT)
            ttk.Label(frame, textvariable=var, width=3, anchor='e').pack(side=tk.RIGHT)

    def create_right_panel(self, parent):
        """Create right panel with camera and results"""
        right_panel = ttk.Frame(parent)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=3)
        right_panel.rowconfigure(1, weight=1)

        # Camera section
        camera_section = ttk.LabelFrame(right_panel, text="Camera Feed", padding="15")
        camera_section.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        camera_section.columnconfigure(0, weight=1)
        camera_section.rowconfigure(0, weight=1)

        self.camera_label = ttk.Label(camera_section, background='#000000')
        self.camera_label.grid(row=0, column=0, sticky="nsew")

        # Show message if no camera
        if not self.camera_available:
            ttk.Label(
                self.camera_label,
                text="⚠️ Camera not available\nPlease connect a camera",
                justify='center',
                foreground='#e74c3c'
            ).pack(expand=True)

        # Results section
        results_section = ttk.LabelFrame(right_panel, text="Detection Results", padding="15")
        results_section.grid(row=1, column=0, sticky="nsew")

        self.results_text = tk.Text(
            results_section,
            height=6,
            bg='#f8f9fa',
            fg='#2c3e50',
            font=('Consolas', 10),
            wrap=tk.WORD
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)

        # Add scrollbar
        scrollbar = ttk.Scrollbar(results_section, orient=tk.VERTICAL, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.configure(yscrollcommand=scrollbar.set)

        # Initial message
        self.results_text.insert(tk.END, "Detection results will appear here...\n\n")
        self.results_text.insert(tk.END, "• Click 'Start Detection' to begin\n")
        self.results_text.insert(tk.END, "• Camera feed will show live video\n")
        self.results_text.insert(tk.END, "• Results update in real-time\n")

    def _camera_worker(self):
        """Optimized camera worker thread"""
        while True:
            if not self.is_running or not self.camera_available:
                time.sleep(0.1)
                continue

            try:
                ret, frame = self.cap.read()
                if not ret:
                    continue

                # Keep only latest frame to prevent lag
                if self.frame_queue.qsize() < 2:
                    self.frame_queue.put(frame)

            except Exception as e:
                print(f"Camera error: {e}")
                break

    def update_ui(self):
        """Clean UI updates without lag"""
        try:
            current_time = time.time()

            # Update camera preview
            if self.camera_available and not self.frame_queue.empty():
                frame = self.frame_queue.get()
                self.update_camera_preview(frame)

            # Update results display periodically
            if self.is_running and current_time % 1 < 0.1:  # Update every second
                self.update_results()

        except Exception as e:
            self.status_var.set(f"Error: {str(e)}")

        # Schedule next update (60 FPS for smooth camera)
        self.window.after(16, self.update_ui)

    def update_camera_preview(self, frame):
        """Update camera preview - optimized for performance"""
        try:
            # Convert to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Resize while maintaining aspect ratio
            h, w = frame.shape[:2]
            max_size = 600
            if h > w:
                new_h = max_size
                new_w = int(w * (max_size / h))
            else:
                new_w = max_size
                new_h = int(h * (max_size / w))

            frame = cv2.resize(frame, (new_w, new_h))

            # Convert to PhotoImage
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)

            # Update label
            self.camera_label.imgtk = imgtk
            self.camera_label.configure(image=imgtk)

        except Exception as e:
            self.status_var.set(f"Camera Error: {str(e)}")

    def update_results(self):
        """Update detection results display"""
        try:
            self.results_text.delete(1.0, tk.END)

            if not self.emotion_history:
                self.results_text.insert(tk.END, "No detections yet...\n\n")
                return

            # Show recent results
            self.results_text.insert(tk.END, "Recent Detections:\n")
            self.results_text.insert(tk.END, "-" * 30 + "\n")

            # Show last 5 detections
            for i, entry in enumerate(reversed(list(self.emotion_history)[-5:])):
                emotion = entry['emotion'].capitalize()
                confidence = entry['confidence'] * 100
                self.results_text.insert(tk.END, f"{emotion}: {confidence:.1".1f"\n")

            self.results_text.insert(tk.END, f"\nTotal Detections: {len(self.emotion_history)}\n")

            # Update simple stats
            emotions = [entry['emotion'] for entry in self.emotion_history]
            emotion_counts = Counter(emotions)
            self.detections_var.set(str(len(emotions)))

            for emo, var in self.emo_vars.items():
                var.set(emotion_counts.get(emo, 0))

        except Exception as e:
            self.results_text.insert(tk.END, f"Error: {str(e)}\n")

    def start_detection(self):
        """Start emotion detection"""
        if not self.camera_available:
            self.status_var.set("Error: No camera")
            return

        self.is_running = True
        self.emotion_history.clear()

        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)

        self.status_var.set("Running")
        self.emotion_var.set("Detecting...")

        # Start simulated detection (replace with actual ML model)
        self.window.after(500, self._simulate_detection)

    def _simulate_detection(self):
        """Simulate emotion detection for demo"""
        if not self.is_running:
            return

        # Simple emotion simulation
        emotions = ['happy', 'sad', 'angry', 'neutral']
        emotion = np.random.choice(emotions)
        confidence = np.random.uniform(0.7, 0.95)

        # Store result
        self.emotion_history.append({
            'emotion': emotion,
            'confidence': confidence,
            'timestamp': time.time()
        })

        self.current_emotion = emotion
        self.current_confidence = confidence
        self.emotion_var.set(emotion.capitalize())
        self.confidence_var.set(f"{confidence*100:.1".1f"")

        # Schedule next detection
        self.window.after(800, self._simulate_detection)  # ~1.25 FPS for demo

    def stop_detection(self):
        """Stop emotion detection"""
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Stopped")
        self.emotion_var.set("None")

    def on_closing(self):
        """Clean shutdown"""
        if self.is_running:
            self.stop_detection()

        if self.cap and self.cap.isOpened():
            self.cap.release()

        self.window.destroy()

    def run(self):
        """Start the application"""
        self.window.mainloop()

if __name__ == "__main__":
    # Create and run the dashboard
    app = SimpleEmotionDashboard("🤖 Emotion Detection System")
    app.run()
