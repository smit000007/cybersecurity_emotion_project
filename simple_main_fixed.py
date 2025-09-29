#!/usr/bin/env python3
"""
Simplified Behavioral Biometrics System
Core emotion detection only - no complex features
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.emotion_detector import EmotionDetector


class SimpleBiometricsSystem:
    """
    Simplified system with only core emotion detection
    Removed: MFA, PostgreSQL, REST API, LSTM, complex dashboards
    """

    def __init__(self, user_id: str = None):
        self.user_id = user_id

        # Initialize only emotion detector
        self.emotion_detector = EmotionDetector()

        # System state
        self.is_running = False

        # Setup basic logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("SimpleBiometrics")

    def start_monitoring(self):
        """
        Start simple emotion detection monitoring
        """
        print("🤖 Starting Simple Emotion Detection...")
        print("🎭 Real-time emotion detection enabled")
        print("📊 Basic statistics tracking")
        print()

        self.is_running = True

        try:
            self.emotion_detector.run()
        except KeyboardInterrupt:
            print("\n⚠️  Monitoring stopped by user")
        except Exception as e:
            print(f"\n❌ Monitoring error: {e}")
        finally:
            self._cleanup()

    def _cleanup(self):
        """Simple cleanup"""
        self.is_running = False
        self.logger.info("System cleanup completed")

    def get_system_status(self) -> dict:
        """Get current system status"""
        return {
            'is_running': self.is_running,
            'user_id': self.user_id,
            'emotion_detector': self.emotion_detector is not None,
            'features': ['emotion_detection']  # Only core features
        }


def main():
    """Simple main entry point"""
    parser = argparse.ArgumentParser(description='Simple Emotion Detection System')
    parser.add_argument('--user-id', type=str, help='User ID (optional)')

    args = parser.parse_args()

    # Create simple system
    system = SimpleBiometricsSystem(args.user_id)

    print("🎯 Simple Emotion Detection System")
    print("=" * 40)
    print("✅ Features:")
    print("   • Real-time emotion detection")
    print("   • Clean dashboard interface")
    print("   • Basic statistics")
    print("   • No lag camera preview")
    print()
    print("❌ Removed:")
    print("   • Multi-factor authentication")
    print("   • User profile dashboards")
    print("   • LSTM anomaly detection")
    print("   • PostgreSQL storage")
    print("   • REST API")
    print()

    if args.user_id:
        print(f"👤 User: {args.user_id}")

    print("🚀 Starting monitoring...")
    print("💡 Press Ctrl+C to stop")

    try:
        system.start_monitoring()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()
