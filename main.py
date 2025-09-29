#!/usr/bin/env python3
"""
Behavioral Biometrics Cybersecurity System
Main application entry point that integrates all components
"""

import sys
import os
import time
import argparse
import logging
import pathlib as Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.emotion_detector import EmotionDetector


class BehavioralBiometricsSystem:
    """
    Main system class that coordinates all behavioral biometrics components
    """

    def __init__(self, user_id: str = None, config_dir: str = "config"):
        self.user_id = user_id
        self.config_dir = config_dir


        # System state
        self.is_running = False
        self.session_id = None

    def _setup_logging(self):
        """Setup logging configuration"""
        log_level = getattr(logging, self.config_manager.get_setting('settings.json', 'log_level', 'INFO'))
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('behavioral_biometrics.log'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger("BehavioralBiometricsSystem")

    def _initialize_user_components(self, user_id: str):
        """Initialize user-specific components"""
        self.logger.info(f"Simple system initialized for user: {user_id}")

    def _setup_security_callbacks(self):
        """Setup security event callbacks"""
        def on_auth_success(user_id, score):
            self.security_integration.log_security_event(
                user_id, "auth_success", "low",
                {"score": score, "timestamp": time.time()}
            )

        def on_auth_failure(user_id, score):
            self.security_integration.log_security_event(
                user_id, "auth_failure", "high",
                {"score": score, "reason": "Authentication score below threshold"}
            )

        def on_risk_detected(user_id, risk_score):
            self.security_integration.log_security_event(
                user_id, "risk_detected", "medium",
                {"risk_score": risk_score, "timestamp": time.time()}
            )

        def on_session_timeout(user_id):
            self.security_integration.update_session(
                user_id, self.session_id, time.time(),
                final_status="timeout"
            )

        # Register callbacks
        self.auth_engine.register_callback('on_auth_success', on_auth_success)
        self.auth_engine.register_callback('on_auth_failure', on_auth_failure)
        self.auth_engine.register_callback('on_risk_detected', on_risk_detected)
        self.auth_engine.register_callback('on_session_timeout', on_session_timeout)

    def start_monitoring(self, enable_security: bool = True):
        """
        Start the behavioral biometrics monitoring

        Args:
            enable_security: Whether to enable continuous authentication
        """
        if not self.emotion_detector:
            print("❌ Error: Emotion detector not initialized. Create user profile first.")
            return

        self.logger.info("Simple monitoring started")

    def _emotion_callback(self, emotion_data: dict):
        """Callback function for emotion detection events"""
        if not self.user_id:
            return

        try:
            # Update user profile
            context = {
                'session_id': self.session_id,
                'timestamp': emotion_data['timestamp']
            }
            self.user_profiler.update_profile(emotion_data, context)

            # Run authentication check
            is_authenticated = self.auth_engine.authenticate(emotion_data, context)

            # Run anomaly detection
            anomaly_result = self.anomaly_detector.detect_anomaly(emotion_data, context)

            # Log events if needed
            if not is_authenticated:
                self.security_integration.log_security_event(
                    self.user_id, "continuous_auth_check", "medium",
                    {"authenticated": False, "score": 0.0}
                )

            if anomaly_result['is_anomalous']:
                self.security_integration.log_security_event(
                    self.user_id, "behavioral_anomaly", anomaly_result['risk_level'],
                    {
                        "anomaly_score": anomaly_result['anomaly_score'],
                        "explanations": anomaly_result['explanations']
                    }
                )

            # Check for session timeout
            if self.auth_engine.check_session_timeout():
                self.logger.info("Session timed out")

        except Exception as e:
            self.logger.error(f"Error in emotion callback: {e}")

    def _cleanup(self):
        """Cleanup resources"""
        self.is_running = False

        if self.session_id and self.user_id:
            # Update session end
            self.security_integration.update_session(
                self.user_id, self.session_id, time.time(),
                auth_events=len(self.auth_engine.auth_score_history) if self.auth_engine else 0,
                risk_events=len(self.auth_engine.risk_score_history) if self.auth_engine else 0,
                anomaly_events=sum(1 for a in self.anomaly_detector.anomaly_history
                                 if a['is_anomalous']) if self.anomaly_detector else 0,
                final_status="completed"
            )

        self.logger.info("System cleanup completed")

    def get_system_status(self) -> dict:
        """Get current system status"""
        status = {
            'is_running': self.is_running,
            'user_id': self.user_id,
            'session_id': self.session_id,
            'components_initialized': {
                'emotion_detector': self.emotion_detector is not None,
                'user_profiler': self.user_profiler is not None,
                'auth_engine': self.auth_engine is not None,
                'anomaly_detector': self.anomaly_detector is not None
            }
        }

        if self.user_profiler:
            status['profile_summary'] = self.user_profiler.get_profile_summary()

        if self.auth_engine:
            status['auth_status'] = self.auth_engine.get_auth_status()

        if self.anomaly_detector:
            status['anomaly_summary'] = self.anomaly_detector.get_anomaly_summary()

        return status

    def create_user_profile(self, user_id: str) -> bool:
        """
        Create a new user profile for behavioral biometrics

        Args:
            user_id: User identifier

        Returns:
            True if profile created successfully
        """
        try:
            self.user_id = user_id
            self._initialize_user_components(user_id)

            # Log profile creation
            self.security_integration.log_security_event(
                user_id, "profile_created", "low",
                {"message": "New behavioral profile created"}
            )

            self.logger.info(f"User profile created for {user_id}")
            return True

        except Exception as e:
            self.logger.error(f"Error creating user profile: {e}")
            return False

    def run_diagnostics(self) -> dict:
        """Run system diagnostics"""
        diagnostics = {
            'timestamp': time.time(),
            'security_stats': self.security_integration.get_system_stats(),
            'model_status': 'loaded' if self.emotion_detector and self.emotion_detector.model else 'not_loaded'
        }

        if self.user_profiler:
            diagnostics['profile_strength'] = self.user_profiler.get_profile_summary().get('profile_strength', 0)

        # Config validation (if config_manager exists)
        try:
            if hasattr(self, 'config_manager'):
                diagnostics['config_validation'] = self.config_manager.validate_all_configs()
            else:
                diagnostics['config_validation'] = []
        except:
            diagnostics['config_validation'] = []

        return diagnostics


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Behavioral Biometrics Cybersecurity System')
    parser.add_argument('--user-id', type=str, help='User ID for behavioral biometrics')
    parser.add_argument('--create-profile', action='store_true', help='Create new user profile')
    parser.add_argument('--diagnostics', action='store_true', help='Run system diagnostics')
    parser.add_argument('--config-dir', type=str, default='config', help='Configuration directory')
    parser.add_argument('--no-security', action='store_true', help='Disable security features')

    args = parser.parse_args()

    # Create system
    system = BehavioralBiometricsSystem(args.user_id, args.config_dir)

    if args.diagnostics:
        # Run diagnostics
        diag = system.run_diagnostics()
        print("System Diagnostics:")
        for key, value in diag.items():
            print(f"  {key}: {value}")

    elif args.create_profile:
        if not args.user_id:
            print("Error: User ID required for profile creation")
            sys.exit(1)

        if system.create_user_profile(args.user_id):
            print(f"Profile created for user: {args.user_id}")
        else:
            print("Failed to create profile")
            sys.exit(1)

    elif args.user_id:
        # Start monitoring with security
        enable_security = not args.no_security
        print(f"Starting behavioral biometrics monitoring for user: {args.user_id}")
        print(f"Security features: {'Enabled' if enable_security else 'Disabled'}")

        try:
            system.start_monitoring(enable_security)
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")

    else:
        print("Usage: python main.py --user-id <USER_ID> [--no-security]")
        print("       python main.py --create-profile --user-id <USER_ID>")
        print("       python main.py --diagnostics")
        sys.exit(1)


if __name__ == "__main__":
    main()
