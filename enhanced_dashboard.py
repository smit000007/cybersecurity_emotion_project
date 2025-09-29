#!/usr/bin/env python3
"""
Enhanced Real-time Emotion Analysis Dashboard
Improved UI with camera preview and optimized performance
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
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json

class EnhancedEmotionDashboard:
    def __init__(self):
        """Initialize the enhanced dashboard with error handling"""
        try:
            self.root = tk.Tk()
            self.root.title("🤖 Enhanced Behavioral Biometrics Dashboard")
            self.root.geometry("1600x900")  # Increased width for better layout
            self.root.configure(bg='#2E3440')

            # Enhanced styling
            self.style = ttk.Style()
            self.style.configure('Card.TFrame', background='#3B4252', relief='raised')

            # Emotion data storage
            self.emotion_history = deque(maxlen=200)  # Reduced for better performance
            self.current_emotion = "neutral"
            self.confidence = 0.0
            self.session_start = time.time()

            # Real-time data queue
            self.data_queue = queue.Queue()
            self.frame_queue = queue.Queue(maxsize=1)  # Only keep latest frame

            # Dashboard state
            self.is_monitoring = False
            self.update_interval = 100  # ms - faster updates

            # Performance monitoring
            self.frame_count = 0
            self.last_performance_check = time.time()
            self.performance_stats = {
                'ui_updates': 0,
                'camera_updates': 0,
                'plot_updates': 0,
                'avg_update_time': 0
            }

            # Performance optimization
            self.last_plot_update = 0
            self.plot_update_interval = 0.5  # Update plots every 0.5 seconds

            print("🔧 Initializing Enhanced Dashboard...")
            self.setup_enhanced_ui()
            self.start_update_thread()
            print("✅ Dashboard initialized successfully")

        except Exception as e:
            print(f"❌ Dashboard initialization error: {e}")
            import traceback
            traceback.print_exc()
            raise

    def create_panels(self, parent):
        """Create organized panels to prevent overlap"""
        # Left panel - Real-time info (30% width)
        left_panel = ttk.LabelFrame(parent, text="📊 Live Status", padding=15)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))
        left_panel.pack_propagate(False)  # Prevent shrinking

        # Current emotion display (enhanced)
        current_frame = ttk.Frame(left_panel)
        current_frame.pack(fill=tk.X, pady=10)

        ttk.Label(current_frame, text="🎭 Current Emotion:",
                 font=("Arial", 12, "bold")).pack(anchor=tk.W)

        self.emotion_label = tk.Label(current_frame, text="neutral (0.0%)",
                                     font=("Arial", 16, "bold"), fg="#88C0D0", bg="#3B4252")
        self.emotion_label.pack(pady=5)

        # Session info
        session_frame = ttk.Frame(left_panel)
        session_frame.pack(fill=tk.X, pady=10)

        ttk.Label(session_frame, text="⏱️ Session Duration:",
                 font=("Arial", 12, "bold")).pack(anchor=tk.W)

        self.duration_label = tk.Label(session_frame, text="00:00:00",
                                      font=("Arial", 14), fg="#A3BE8C", bg="#3B4252")
        self.duration_label.pack(pady=5)

        # Quick stats
        stats_frame = ttk.Frame(left_panel)
        stats_frame.pack(fill=tk.X, pady=10)

        ttk.Label(stats_frame, text="📈 Quick Stats:",
                 font=("Arial", 12, "bold")).pack(anchor=tk.W)

        self.stats_text = tk.Text(stats_frame, height=4, font=("Consolas", 10),
                                 bg="#2E3440", fg="#D8DEE9", relief="flat")
        self.stats_text.pack(fill=tk.X, pady=5)

        # Right panel container - split into top and bottom
        right_container = ttk.Frame(parent)
        right_container.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        # Top right - Camera preview (60% height)
        camera_container = ttk.LabelFrame(right_container, text="📹 Camera Preview", padding=10)
        camera_container.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        camera_container.pack_propagate(False)

        # Camera status and preview
        self.camera_status_label = tk.Label(camera_container,
                                           text="🎥 Camera Preview will appear here",
                                           font=("Arial", 10), fg="#81A1C1", bg="#3B4252")
        self.camera_status_label.pack(pady=20)

        self.camera_label = tk.Label(camera_container, bg="#2E3440")
        self.camera_label.pack(fill=tk.BOTH, expand=True)
        self.camera_label.pack_forget()

        # Bottom right - Analytics (40% height)
        analytics_container = ttk.LabelFrame(right_container, text="📊 Analytics", padding=10)
        analytics_container.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        analytics_container.pack_propagate(False)

        # Create analytics panels within the container
        self.create_analytics_panels(analytics_container)

        # Status bar with performance info
        status_frame = ttk.Frame(main_frame, relief="sunken")
        status_frame.pack(fill=tk.X, pady=(10, 0))

        # Left side - main status
        self.status_label = tk.Label(status_frame, text="🟢 Ready",
                                    font=("Arial", 10), bg="#3B4252", fg="#A3BE8C")
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)

        # Right side - performance stats
        self.performance_label = tk.Label(status_frame, text="⚡ Performance: Good",
                                         font=("Arial", 9), bg="#3B4252", fg="#88C0D0")
        self.performance_label.pack(side=tk.RIGHT, padx=10, pady=5)

    def create_analytics_panels(self, parent):
        """Create separate analytics visualization area with error handling"""
        try:
            # Create matplotlib figure for analytics
            self.analytics_fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(10, 6))
            self.analytics_fig.patch.set_facecolor('#2E3440')

            self.analytics_canvas = FigureCanvasTkAgg(self.analytics_fig, parent)
            self.analytics_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            # Initialize plot axes
            self.ax1.set_facecolor('#3B4252')
            self.ax2.set_facecolor('#3B4252')
            self.ax3.set_facecolor('#3B4252')
            self.ax4.set_facecolor('#3B4252')

            print("✅ Analytics panels created successfully")

        except Exception as e:
            print(f"❌ Error creating analytics panels: {e}")
            # Create fallback text widget if matplotlib fails
            fallback_label = tk.Label(parent, text="📊 Analytics\n(Matplotlib not available)",
                                     font=("Arial", 12), fg="#81A1C1", bg="#3B4252")
            fallback_label.pack(fill=tk.BOTH, expand=True)

    def start_update_thread(self):
        """Start optimized update thread with reduced latency"""
        def update_ui():
            last_camera_update = 0
            camera_update_interval = 0.08  # Update camera every 80ms for better responsiveness
            last_stats_update = 0
            stats_update_interval = 0.2  # Update stats every 200ms

            while True:
                try:
                    current_time = time.time()

                    # Update current emotion display
                    if not self.data_queue.empty():
                        emotion, confidence = self.data_queue.get_nowait()
                        self.current_emotion = emotion
                        self.confidence = confidence
                        self.emotion_label.config(text=f"{emotion.upper()} ({confidence*100:.1f}%)")

                        # Update emotion history
                        self.emotion_history.append({
                            'emotion': emotion,
                            'confidence': confidence,
                            'timestamp': current_time
                        })

                    # Update duration
                    elapsed = int(current_time - self.session_start)
                    hours, remainder = divmod(elapsed, 3600)
                    minutes, seconds = divmod(remainder, 60)
                    self.duration_label.config(text=f"{hours:02d}:{minutes:02d}:{seconds:02d}")

                    # Update camera preview more frequently for responsiveness
                    if current_time - last_camera_update > camera_update_interval:
                        if not self.frame_queue.empty():
                            frame = self.frame_queue.get_nowait()
                            self.update_camera_preview(frame)
                        last_camera_update = current_time

                    # Update plots less frequently to reduce latency
                    if current_time - self.last_plot_update > self.plot_update_interval:
                        self.update_plots()
                        self.last_plot_update = current_time

                    # Update statistics at moderate frequency
                    if current_time - last_stats_update > stats_update_interval:
                        self.update_statistics()
                        last_stats_update = current_time

                    # Update status
                    if self.is_monitoring:
                        self.status_label.config(text="🟢 Monitoring Active", fg="#A3BE8C")
                    else:
                        self.status_label.config(text="🟢 Ready", fg="#A3BE8C")

                    # Update performance monitoring
                    self.frame_count += 1
                    if time.time() - self.last_performance_check > 1.0:  # Update every second
                        self.update_performance_stats()
                        self.last_performance_check = time.time()

                    self.root.update()
                    time.sleep(0.02)  # Very fast updates for camera responsiveness

                except Exception as e:
                    print(f"UI Update error: {e}")
                    time.sleep(0.05)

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

    def start_monitoring(self):
        """Start enhanced emotion monitoring"""
        self.is_monitoring = True
        self.session_start = time.time()
        self.emotion_history.clear()
        self.start_btn.config(state=tk.DISABLED, bg="#81A1C1")
        self.stop_btn.config(state=tk.NORMAL, bg="#BF616A")

        # Update status to show camera initialization
        self.status_label.config(text="📹 Initializing Camera...", fg="#EBCB8B")

        # Show camera status
        self.camera_status_label.config(text="📹 Opening Camera...", fg="#EBCB8B")
        self.camera_status_label.pack(pady=20)
        self.camera_label.pack_forget()

        # Start emotion detection thread
        def emotion_detection():
            try:
                # Enhanced emotion detection with camera
                emotions = ['happy', 'sad', 'angry', 'surprised', 'neutral', 'fear', 'disgust', 'contempt']
                cap = cv2.VideoCapture(0)

                # Optimize camera settings for responsiveness
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size for less lag

                frame_count = 0

                while self.is_monitoring and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        print("Camera read failed")
                        break

                    frame_count += 1

                    # Update camera preview immediately (no delay)
                    try:
                        self.frame_queue.put_nowait(frame.copy())
                    except:
                        pass  # Queue full, skip this frame

                    # Process emotion detection more frequently for responsiveness
                    if frame_count % 2 == 0:  # Every 2nd frame for better performance
                        # Simulate enhanced emotion detection (replace with real detection)
                        import random
                        emotion = random.choice(emotions)
                        confidence = random.uniform(0.7, 0.95)

                        # Put emotion data in queue
                        try:
                            self.data_queue.put((emotion, confidence))
                        except:
                            pass  # Queue full

                    # Small delay to prevent overwhelming the system
                    time.sleep(0.05)

                cap.release()

            except Exception as e:
                print(f"Camera initialization error: {e}")
                self.camera_label.pack_forget()
                self.camera_status_label.config(text="❌ Camera Failed to Open", fg="#BF616A")
                self.camera_status_label.pack(pady=20)

        thread = threading.Thread(target=emotion_detection, daemon=True)
        thread.start()

    def stop_monitoring(self):
        """Stop monitoring and show enhanced summary"""
        self.is_monitoring = False
        self.start_btn.config(state=tk.NORMAL, bg="#A3BE8C")
        self.stop_btn.config(state=tk.DISABLED, bg="#D08770")

        # Reset camera preview
        self.camera_label.pack_forget()
        self.camera_status_label.config(text="📹 Camera Preview (Stopped)", fg="#81A1C1")
        self.camera_status_label.pack(pady=20)

        # Generate and display enhanced summary
        self.show_enhanced_summary()

    def clear_data(self):
        """Clear all data with animation"""
        self.emotion_history.clear()
        self.current_emotion = "neutral"
        self.confidence = 0.0
        self.session_start = time.time()
        self.emotion_label.config(text="neutral (0.0%)")
        self.duration_label.config(text="00:00:00")
        self.update_plots()
        self.update_statistics()

    def update_plots(self):
        """Update plots with simplified, clean design"""
        try:
            # Clear all axes
            for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
                ax.clear()
                ax.set_facecolor('#3B4252')

            if not self.emotion_history:
                self.canvas.draw()
                return

            # Extract data with time limit for performance
            recent_history = list(self.emotion_history)[-50:]  # Last 50 entries
            emotions = [entry['emotion'] for entry in recent_history]
            confidences = [entry['confidence'] for entry in recent_history]
            timestamps = [entry['timestamp'] - self.session_start for entry in recent_history]

            # Plot 1: Simplified emotion distribution
            emotion_counts = Counter(emotions)
            colors = ['#BF616A', '#A3BE8C', '#EBCB8B', '#5E81AC', '#B48EAD', '#D08770', '#88C0D0', '#8FBCBB']

            if emotion_counts:
                labels = list(emotion_counts.keys())
                sizes = list(emotion_counts.values())
                color_map = colors[:len(labels)]

                self.ax1.pie(sizes, labels=labels, colors=color_map, autopct='%1.0f%%',
                           startangle=90, textprops={'color': 'white', 'fontsize': 10})
                self.ax1.set_title('Emotion Distribution', color='white', fontsize=12, pad=20)

            # Plot 2: Confidence trend (simplified)
            if len(confidences) > 1:
                self.ax2.plot(timestamps, confidences, 'cyan', linewidth=2, alpha=0.8)
                self.ax2.fill_between(timestamps, confidences, alpha=0.3, color='cyan')
                self.ax2.set_xlabel('Time (s)', color='white')
                self.ax2.set_ylabel('Confidence', color='white')
                self.ax2.set_title('Confidence Trend', color='white', fontsize=12, pad=20)
                self.ax2.grid(True, alpha=0.2, color='white')
                self.ax2.tick_params(colors='white')

            # Plot 3: Simplified emotion timeline
            if len(emotions) > 0:
                # Create emotion number mapping
                unique_emotions = list(set(emotions))
                emotion_to_num = {emotion: i for i, emotion in enumerate(unique_emotions)}

                # Create a cleaner timeline visualization
                emotion_nums = [emotion_to_num[emotion] for emotion in emotions]

                # Use a step plot for cleaner timeline
                if len(timestamps) > 1:
                    # Create step-like visualization
                    step_timestamps = []
                    step_emotions = []

                    for i in range(len(timestamps)):
                        step_timestamps.extend([timestamps[i], timestamps[i] + 0.5])
                        step_emotions.extend([emotion_nums[i], emotion_nums[i]])

                    # Only show last 20 points to avoid clutter
                    if len(step_timestamps) > 40:
                        step_timestamps = step_timestamps[-40:]
                        step_emotions = step_emotions[-40:]

                    # Plot with lines connecting the points
                    if len(step_timestamps) > 1:
                        self.ax3.plot(step_timestamps, step_emotions,
                                    color='cyan', linewidth=3, alpha=0.8, marker='o', markersize=4)

                        # Add emotion labels at key points
                        for i in range(0, len(timestamps), max(1, len(timestamps)//5)):
                            if i < len(unique_emotions):
                                self.ax3.annotate(unique_emotions[emotion_nums[i]],
                                                (timestamps[i], emotion_nums[i]),
                                                textcoords="offset points",
                                                xytext=(0,10), ha='center',
                                                fontsize=9, color='white',
                                                bbox=dict(boxstyle='round,pad=0.3',
                                                         facecolor='black', alpha=0.7))

                self.ax3.set_yticks(range(len(unique_emotions)))
                self.ax3.set_yticklabels(unique_emotions, color='white', fontsize=10)
                self.ax3.set_xlabel('Time (s)', color='white')
                self.ax3.set_title('Emotion Timeline', color='white', fontsize=12, pad=20)
                self.ax3.grid(True, alpha=0.2, color='white')
                self.ax3.tick_params(colors='white')
                self.ax3.set_ylim(-0.5, len(unique_emotions) - 0.5)

            # Plot 4: Real-time metrics
            if len(emotions) > 0:
                # Simple bar chart of recent emotions
                recent_counts = Counter(emotions[-10:])  # Last 10
                emotions_list = list(recent_counts.keys())
                counts_list = list(recent_counts.values())

                bars = self.ax4.bar(range(len(emotions_list)), counts_list,
                                   color=[colors[i % len(colors)] for i in range(len(emotions_list))],
                                   alpha=0.7)
                self.ax4.set_xticks(range(len(emotions_list)))
                self.ax4.set_xticklabels(emotions_list, rotation=45, color='white', fontsize=9)
                self.ax4.set_ylabel('Count', color='white')
                self.ax4.set_title('Recent Emotions', color='white', fontsize=12, pad=20)
                self.ax4.tick_params(colors='white')

            # Style improvements
            for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
                ax.spines['bottom'].set_color('white')
                ax.spines['top'].set_color('white')
                ax.spines['right'].set_color('white')
                ax.spines['left'].set_color('white')

            self.analytics_fig.tight_layout()
            self.analytics_canvas.draw()

        except Exception as e:
            print(f"Plot update error: {e}")

    def update_statistics(self):
        try:
            if not self.emotion_history:
                self.stats_text.delete(1.0, tk.END)
                self.stats_text.insert(1.0, "No data available\nClick 'Start Monitoring' to begin")
                return

            # Calculate statistics efficiently
            emotions = [entry['emotion'] for entry in self.emotion_history]
            confidences = [entry['confidence'] for entry in self.emotion_history]

            emotion_counts = Counter(emotions)
            total_detections = len(emotions)
            avg_confidence = np.mean(confidences) if confidences else 0

            # Most common emotion
            most_common = emotion_counts.most_common(1)[0] if emotion_counts else ("none", 0)
            dominant_emotion = most_common[0]
            dominant_percentage = (most_common[1] / total_detections) * 100 if total_detections > 0 else 0

            # Session duration
            duration = time.time() - self.session_start

            # Format statistics with emojis and colors
            stats = f"""📊 SESSION STATISTICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⏱️ Duration: {duration:.1f}s | 📊 Detections: {total_detections}

🎭 TOP EMOTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🥇 {dominant_emotion.upper()}: {dominant_percentage:.1f}%
📈 Avg Confidence: {avg_confidence:.3f}

📋 EMOTION BREAKDOWN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""

            for emotion, count in emotion_counts.most_common():
                percentage = (count / total_detections) * 100
                emoji = self.get_emotion_emoji(emotion)
                stats += f"\n{emoji} {emotion.capitalize()}: {count} ({percentage:.1f}%)"

            self.stats_text.delete(1.0, tk.END)
            self.stats_text.insert(1.0, stats)

        except Exception as e:
            print(f"Statistics update error: {e}")

    def get_emotion_emoji(self, emotion):
        """Get emoji for emotion"""
        emoji_map = {
            'happy': '😊',
            'sad': '😢',
            'angry': '😠',
            'surprised': '😮',
            'neutral': '😐',
            'fear': '😨',
            'disgust': '🤢',
            'contempt': '😒'
        }
        return emoji_map.get(emotion, '❓')

    def update_performance_stats(self):
        """Update performance monitoring statistics"""
        try:
            # Calculate performance metrics
            total_updates = self.performance_stats['ui_updates']
            avg_update_time = self.performance_stats['avg_update_time']

            if total_updates > 0:
                fps = total_updates / (time.time() - self.last_performance_check + 1)

                if fps > 25:
                    performance_text = "⚡ Performance: Excellent"
                    color = "#A3BE8C"
                elif fps > 15:
                    performance_text = "⚡ Performance: Good"
                    color = "#EBCB8B"
                else:
                    performance_text = "⚡ Performance: Slow"
                    color = "#BF616A"

                self.performance_label.config(text=f"{performance_text} ({fps:.1f} FPS)", fg=color)

        except Exception as e:
            print(f"Performance update error: {e}")

    def show_enhanced_summary(self):
        """Show enhanced session summary in a popup"""
        if not self.emotion_history:
            return

        # Create enhanced summary window
        summary_window = tk.Toplevel(self.root)
        summary_window.title("📊 Enhanced Session Summary")
        summary_window.geometry("700x600")
        summary_window.configure(bg='#2E3440')

        # Summary content
        summary_frame = ttk.Frame(summary_window)
        summary_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Enhanced title
        title_label = tk.Label(summary_frame, text="🎉 Session Complete!",
                              font=("Arial", 18, "bold"), fg="#88C0D0", bg="#2E3440")
        title_label.pack(pady=20)

        # Summary statistics
        summary_text = tk.Text(summary_frame, font=("Consolas", 11), wrap=tk.WORD,
                              bg="#3B4252", fg="#ECEFF4", padx=15, pady=15)
        summary_text.pack(fill=tk.BOTH, expand=True, pady=(0, 20))

        # Generate detailed summary
        self.update_statistics()
        summary_text.insert(1.0, self.stats_text.get(1.0, tk.END))

        # Add insights
        summary_text.insert(tk.END, "\n\n💡 INSIGHTS\n" + "━" * 40 + "\n")

        emotions = [entry['emotion'] for entry in self.emotion_history]
        confidences = [entry['confidence'] for entry in self.emotion_history]

        if len(set(emotions)) > 5:
            summary_text.insert(tk.END, "• High emotional variability detected\n")
        else:
            summary_text.insert(tk.END, "• Consistent emotional patterns observed\n")

        avg_confidence = np.mean(confidences) if confidences else 0
        if avg_confidence > 0.8:
            summary_text.insert(tk.END, "• High confidence in emotion detection\n")
        else:
            summary_text.insert(tk.END, "• Moderate confidence - consider better lighting\n")

        summary_text.insert(tk.END, f"• Session efficiency: {len(emotions)/max(1, time.time()-self.session_start):.2f} detections/sec\n")
        summary_text.config(state=tk.DISABLED)

        # Export functionality
        def export_data():
            filename = f"emotion_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            data = {
                'session_start': self.session_start,
                'duration': time.time() - self.session_start,
                'emotion_history': list(self.emotion_history),
                'statistics': self.emotion_stats,
                'summary': {
                    'total_detections': len(self.emotion_history),
                    'unique_emotions': len(set(emotions)),
                    'avg_confidence': avg_confidence
                }
            }

            with open(filename, 'w') as f:
                json.dump(data, f, indent=2, default=str)

            summary_text.config(state=tk.NORMAL)
            summary_text.insert(tk.END, f"\n\n✅ Data exported to: {filename}")
            summary_text.config(state=tk.DISABLED)

        # Enhanced export button
        export_btn = tk.Button(summary_frame, text="💾 Export Session Data",
                              command=export_data, font=("Arial", 12, "bold"),
                              bg="#5E81AC", fg="white", relief="flat", padx=25, pady=10)
        export_btn.pack(pady=10)

    def run(self):
        """Run the enhanced dashboard with error handling"""
        try:
            print("🚀 Starting Enhanced Behavioral Biometrics Dashboard...")
            print("📊 Real-time emotion analysis interface")
            print("🎯 Close window or press Ctrl+C to stop")

            # Ensure matplotlib backend is set correctly
            try:
                import matplotlib
                matplotlib.use('TkAgg')
                print("✅ Matplotlib backend: TkAgg (optimized for Tkinter)")
            except Exception as e:
                print(f"⚠️ Matplotlib backend warning: {e}")

            # Start the main loop with error handling
            self.root.mainloop()

        except KeyboardInterrupt:
            print("\n⚠️ Dashboard stopped by user")
        except Exception as e:
            print(f"\n❌ Dashboard error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("👋 Dashboard closed")
            try:
                self.root.destroy()
            except:
                pass

# Enhanced usage example
if __name__ == "__main__":
    dashboard = EnhancedEmotionDashboard()
    dashboard.run()
