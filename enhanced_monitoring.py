#!/usr/bin/env python3
"""
Enhanced Behavioral Biometrics System with Dashboard
Combines real-time emotion detection with live dashboard analytics
"""

import sys
import os
import time
import threading
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def run_enhanced_monitoring(user_id, enable_dashboard=True, enable_security=True):
    """Run enhanced monitoring with optional dashboard"""
    print("🚀 Starting Enhanced Behavioral Biometrics System")
    print("=" * 60)

    try:
        from main import BehavioralBiometricsSystem
        from working_dashboard import WorkingEnhancedDashboard

        # Create main system
        system = BehavioralBiometricsSystem(user_id)

        if enable_dashboard:
            print("📊 Starting Enhanced Real-time Dashboard...")
            dashboard = WorkingEnhancedDashboard()

            # Start dashboard in background thread
            def run_dashboard():
                try:
                    dashboard.run()
                except Exception as e:
                    print(f"Dashboard error: {e}")

            dashboard_thread = threading.Thread(target=run_dashboard, daemon=True)
            dashboard_thread.start()
            print("✅ Enhanced Dashboard started - Real-time emotion analytics available")

        print()
        print("🎭 Starting Enhanced Emotion Detection...")
        print("💡 Features:")
        print("   • Real-time emotion detection with visual overlays")
        print("   • Live dashboard with interactive charts")
        print("   • Camera preview and session statistics")
        print("   • Enhanced performance and reduced latency")
        print()
        print("📝 Make different facial expressions to test detection")
        print("🖥️  Dashboard will show real-time emotion analytics")
        print()

        # Start monitoring
        system.start_monitoring(enable_security)

    except KeyboardInterrupt:
        print("\n⚠️  Monitoring stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main entry point with enhanced options"""
    parser = argparse.ArgumentParser(description='Enhanced Behavioral Biometrics System')
    parser.add_argument('--user-id', type=str, required=True, help='User ID for behavioral biometrics')
    parser.add_argument('--no-dashboard', action='store_true', help='Disable real-time dashboard')
    parser.add_argument('--no-security', action='store_true', help='Disable security features')
    parser.add_argument('--demo', action='store_true', help='Run demo mode without camera')

    args = parser.parse_args()

    print("🤖 Enhanced Behavioral Biometrics Cybersecurity System")
    print("=" * 60)
    print(f"User ID: {args.user_id}")
    print(f"Dashboard: {'Enhanced UI' if not args.no_dashboard else 'Disabled'}")
    print(f"Security: {'Enabled' if not args.no_security else 'Disabled'}")
    print(f"Demo Mode: {'Yes' if args.demo else 'No'}")
    print()

    if args.demo:
        print("🎮 Running in Demo Mode...")
        run_demo_mode()
    else:
        run_enhanced_monitoring(
            args.user_id,
            enable_dashboard=not args.no_dashboard,
            enable_security=not args.no_security
        )

def run_demo_mode():
    """Run demo mode with simulated data"""
    print("🎮 Demo Mode: Enhanced Dashboard Testing...")

    try:
        from enhanced_dashboard import EnhancedEmotionDashboard
        import time
        import random

        dashboard = EnhancedEmotionDashboard()

        # Simulate emotion data
        emotions = ['happy', 'sad', 'angry', 'surprised', 'neutral', 'fear', 'disgust']

        def simulate_emotions():
            for _ in range(50):  # Simulate 50 emotion detections
                emotion = random.choice(emotions)
                confidence = random.uniform(0.6, 0.95)
                dashboard.data_queue.put((emotion, confidence))
                dashboard.emotion_history.append({
                    'emotion': emotion,
                    'confidence': confidence,
                    'timestamp': time.time()
                })
                time.sleep(0.5)

        # Start simulation in background
        sim_thread = threading.Thread(target=simulate_emotions, daemon=True)
        sim_thread.start()

        print("🎭 Simulating enhanced emotion detection...")
        print("📊 Enhanced Dashboard will show simulated emotion data")
        print("📹 Camera preview will show simulated frames")
        print()

        # Run dashboard
        dashboard.run()

    except Exception as e:
        print(f"Demo error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

def run_demo_mode():
    """Run demo mode with simulated data"""
    print("🎮 Demo Mode: Enhanced Dashboard Testing...")

    try:
        from enhanced_dashboard import EnhancedEmotionDashboard
        import time
        import random

        dashboard = EnhancedEmotionDashboard()

        # Simulate emotion data
        emotions = ['happy', 'sad', 'angry', 'surprised', 'neutral', 'fear', 'disgust']

        def simulate_emotions():
            for _ in range(50):  # Simulate 50 emotion detections
                emotion = random.choice(emotions)
                confidence = random.uniform(0.6, 0.95)
                dashboard.data_queue.put((emotion, confidence))
                dashboard.emotion_history.append({
                    'emotion': emotion,
                    'confidence': confidence,
                    'timestamp': time.time()
                })
                time.sleep(0.5)

        # Start simulation in background
        sim_thread = threading.Thread(target=simulate_emotions, daemon=True)
        sim_thread.start()

        print("🎭 Simulating enhanced emotion detection...")
        print("📊 Enhanced Dashboard will show simulated emotion data")
        print("📹 Camera preview will show simulated frames")
        print()

        # Run dashboard
        dashboard.run()

    except Exception as e:
        print(f"Demo error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
