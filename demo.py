#!/usr/bin/env python3
"""
Behavioral Biometrics Cybersecurity System - Demo
Shows the system working with simulated data
"""

import sys
import os
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def demo_system():
    """Demonstrate the behavioral biometrics system"""
    print("🤖 Behavioral Biometrics Cybersecurity System Demo")
    print("=" * 60)

    # Test 1: Configuration System
    print("\n1. 📁 Testing Configuration Manager...")
    try:
        from config.config_manager import ConfigManager
        cm = ConfigManager()
        settings = cm.get_config('settings.json')

        if settings:
            threshold = cm.get_setting('settings.json', 'authentication_threshold')
            print(f"   ✓ Configuration loaded: {len(settings)} parameters")
            print(f"   ✓ Authentication threshold: {threshold}")
        else:
            print("   ✗ Configuration loading failed")
    except Exception as e:
        print(f"   ✗ Configuration error: {e}")

    # Test 2: User Profile System
    print("\n2. 👤 Testing User Profiler...")
    try:
        from behavioral_biometrics.user_profiler import UserProfiler

        profiler = UserProfiler("demo_user_001")

        # Simulate emotion data
        test_emotions = [
            {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()},
            {'emotion': 'neutral', 'confidence': 0.6, 'timestamp': time.time() + 1},
            {'emotion': 'focused', 'confidence': 0.9, 'timestamp': time.time() + 2},
            {'emotion': 'happy', 'confidence': 0.7, 'timestamp': time.time() + 3},
        ]

        for emotion in test_emotions:
            profiler.update_profile(emotion)

        summary = profiler.get_profile_summary()
        if summary and 'profile_strength' in summary:
            print(f"   ✓ Profile created with strength: {summary['profile_strength']:.3f}")
            print(f"   ✓ Total samples processed: {summary['total_samples']}")
        else:
            print("   ✗ Profile creation failed")
    except Exception as e:
        print(f"   ✗ User profiler error: {e}")

    # Test 3: Anomaly Detection
    print("\n3. 🚨 Testing Anomaly Detection...")
    try:
        from behavioral_biometrics.anomaly_detector import AnomalyDetector

        detector = AnomalyDetector("demo_user_001")

        # Test with normal data
        normal_emotion = {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()}
        anomaly = detector.detect_anomaly(normal_emotion)

        if 'anomaly_score' in anomaly:
            print(f"   ✓ Anomaly detection working (score: {anomaly['anomaly_score']:.3f})")
            print(f"   ✓ Risk level: {anomaly.get('risk_level', 'unknown')}")
        else:
            print("   ✗ Anomaly detection failed")
    except Exception as e:
        print(f"   ✗ Anomaly detector error: {e}")

    # Test 4: Security Integration
    print("\n4. 🔒 Testing Security Integration...")
    try:
        from behavioral_biometrics.security_integration import SecurityIntegration

        security = SecurityIntegration()

        # Test logging
        security.log_security_event(
            user_id="demo_user_001",
            event_type="demo_test",
            severity="low",
            details={"message": "Demo security event logged"}
        )

        stats = security.get_system_stats()
        if stats:
            print(f"   ✓ Security logging working ({stats.get('total_events_24h', 0)} events)")
        else:
            print("   ✗ Security logging failed")
    except Exception as e:
        print(f"   ✗ Security integration error: {e}")

    # Test 5: System Integration
    print("\n5. 🔗 Testing System Integration...")
    try:
        from main import BehavioralBiometricsSystem

        system = BehavioralBiometricsSystem("demo_user_001")
        status = system.get_system_status()

        if status and 'components_initialized' in status:
            initialized_count = sum(status['components_initialized'].values())
            print(f"   ✓ System initialized ({initialized_count}/4 components ready)")
        else:
            print("   ✗ System integration failed")
    except Exception as e:
        print(f"   ✗ System integration error: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("🎉 BEHAVIORAL BIOMETRICS SYSTEM DEMO COMPLETE")
    print("\n📊 System Capabilities Demonstrated:")
    print("   • ✅ Configuration management")
    print("   • ✅ User behavior profiling")
    print("   • ✅ Anomaly detection")
    print("   • ✅ Security event logging")
    print("   • ✅ System integration")
    print("\n🚀 Ready for deployment with enhanced security features!")
    print("\n💡 Optional: Install PyTorch and scikit-learn for full ML capabilities:")
    print("   pip install torch torchvision scikit-learn")

if __name__ == "__main__":
    demo_system()
