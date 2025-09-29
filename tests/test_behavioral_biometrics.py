#!/usr/bin/env python3
"""
Basic tests for the Behavioral Biometrics Cybersecurity System
"""

import sys
import os
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test that all modules can be imported"""
    try:
        from core.emotion_detector import EmotionDetector
        from behavioral_biometrics.user_profiler import UserProfiler
        from behavioral_biometrics.auth_engine import AuthEngine
        from behavioral_biometrics.anomaly_detector import AnomalyDetector
        from config.config_manager import ConfigManager
        print("✓ All modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config_manager():
    """Test configuration manager"""
    try:
        from config.config_manager import ConfigManager

        config_manager = ConfigManager()
        settings = config_manager.get_config('settings.json')

        if settings and 'authentication_threshold' in settings:
            print("✓ Configuration manager working")
            return True
        else:
            print("✗ Configuration manager returned invalid data")
            return False
    except Exception as e:
        print(f"✗ Configuration manager error: {e}")
        return False

def test_user_profiler():
    """Test user profiler functionality"""
    try:
        from behavioral_biometrics.user_profiler import UserProfiler

        profiler = UserProfiler("test_user_001")

        # Add some test data
        test_emotions = [
            {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()},
            {'emotion': 'neutral', 'confidence': 0.6, 'timestamp': time.time() + 1},
            {'emotion': 'happy', 'confidence': 0.9, 'timestamp': time.time() + 2},
        ]

        for emotion in test_emotions:
            profiler.update_profile(emotion)

        summary = profiler.get_profile_summary()
        if summary and 'profile_strength' in summary:
            print("✓ User profiler working")
            return True
        else:
            print("✗ User profiler returned invalid data")
            return False
    except Exception as e:
        print(f"✗ User profiler error: {e}")
        return False

def test_anomaly_detector():
    """Test anomaly detector"""
    try:
        from behavioral_biometrics.anomaly_detector import AnomalyDetector

        detector = AnomalyDetector("test_user_001")

        # Add some test data
        test_emotions = [
            {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()},
            {'emotion': 'neutral', 'confidence': 0.6, 'timestamp': time.time() + 1},
        ]

        for emotion in test_emotions:
            detector.update_history(emotion)

        anomaly = detector.detect_anomaly(test_emotions[0])
        if 'is_anomalous' in anomaly and 'anomaly_score' in anomaly:
            print("✓ Anomaly detector working")
            return True
        else:
            print("✗ Anomaly detector returned invalid data")
            return False
    except Exception as e:
        print(f"✗ Anomaly detector error: {e}")
        return False

def test_system_integration():
    """Test overall system integration"""
    try:
        from main import BehavioralBiometricsSystem

        system = BehavioralBiometricsSystem("test_user_001")

        # Test system status
        status = system.get_system_status()
        if status and 'components_initialized' in status:
            print("✓ System integration working")
            return True
        else:
            print("✗ System integration failed")
            return False
    except Exception as e:
        print(f"✗ System integration error: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    print("Running Behavioral Biometrics System Tests...")
    print("=" * 50)

    tests = [
        ("Import Test", test_imports),
        ("Config Manager Test", test_config_manager),
        ("User Profiler Test", test_user_profiler),
        ("Anomaly Detector Test", test_anomaly_detector),
        ("System Integration Test", test_system_integration),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\nRunning {test_name}...")
        if test_func():
            passed += 1

    print("\n" + "=" * 50)
    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
