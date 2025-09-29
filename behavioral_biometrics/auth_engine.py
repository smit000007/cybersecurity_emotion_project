import time
import numpy as np
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque
import logging
import json
from datetime import datetime, timedelta


class AuthEngine:
    """
    Continuous authentication engine that monitors user behavior
    and makes authentication decisions based on behavioral biometrics.
    """

    def __init__(self, user_id: str, config_path: str = "config/settings.json"):
        self.user_id = user_id
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()

        # Authentication state
        self.is_authenticated = False
        self.last_auth_check = time.time()
        self.auth_score_history = deque(maxlen=100)
        self.risk_score_history = deque(maxlen=50)

        # Session tracking
        self.session_start = time.time()
        self.last_activity = time.time()
        self.activity_buffer = deque(maxlen=self.config.get('activity_buffer_size', 20))

        # Authentication thresholds
        self.auth_threshold = self.config.get('authentication_threshold', 0.7)
        self.risk_threshold = self.config.get('risk_threshold', 0.8)
        self.reauth_interval = self.config.get('reauth_interval', 300)  # 5 minutes

        # Behavioral monitoring
        self.profiler = None
        self._load_profiler()

        # Security callbacks
        self.security_callbacks = {
            'on_auth_success': [],
            'on_auth_failure': [],
            'on_risk_detected': [],
            'on_session_timeout': []
        }

    def _load_config(self, config_path: str) -> Dict:
        """Load authentication configuration"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                # Authentication-specific settings
                auth_config = config.get('authentication', {})
                return {
                    'authentication_threshold': auth_config.get('threshold', 0.7),
                    'risk_threshold': auth_config.get('risk_threshold', 0.8),
                    'reauth_interval': auth_config.get('reauth_interval', 300),
                    'activity_buffer_size': auth_config.get('buffer_size', 20),
                    'enable_adaptive_threshold': auth_config.get('adaptive_threshold', True),
                    'grace_period': auth_config.get('grace_period', 60),  # 1 minute grace period
                    'context_weight': auth_config.get('context_weight', 0.2),
                    'temporal_weight': auth_config.get('temporal_weight', 0.3),
                    'emotion_weight': auth_config.get('emotion_weight', 0.5)
                }
        except FileNotFoundError:
            return {
                'authentication_threshold': 0.7,
                'risk_threshold': 0.8,
                'reauth_interval': 300,
                'activity_buffer_size': 20,
                'enable_adaptive_threshold': True,
                'grace_period': 60,
                'context_weight': 0.2,
                'temporal_weight': 0.3,
                'emotion_weight': 0.5
            }

    def _setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger(f"AuthEngine_{self.user_id}")

    def _load_profiler(self):
        """Load the user profiler"""
        try:
            from .user_profiler import UserProfiler
            self.profiler = UserProfiler(self.user_id)
        except ImportError:
            self.logger.error("Could not import UserProfiler")

    def register_callback(self, event: str, callback: Callable):
        """Register security callbacks"""
        if event in self.security_callbacks:
            self.security_callbacks[event].append(callback)

    def authenticate(self, emotion_data: Dict, context: Optional[Dict] = None) -> bool:
        """
        Perform continuous authentication based on emotion data

        Args:
            emotion_data: Current emotion detection results
            context: Additional context information

        Returns:
            True if user is authenticated, False otherwise
        """
        current_time = time.time()
        self.last_activity = current_time

        # Add to activity buffer
        self.activity_buffer.append({
            'emotion_data': emotion_data,
            'context': context,
            'timestamp': current_time
        })

        # Check if re-authentication is needed
        if not self._should_check_auth():
            return self.is_authenticated

        # Calculate authentication score
        auth_score = self._calculate_auth_score()
        self.auth_score_history.append(auth_score)

        # Adaptive threshold adjustment
        if self.config['enable_adaptive_threshold']:
            self.auth_threshold = self._adapt_threshold()

        # Make authentication decision
        was_authenticated = self.is_authenticated
        self.is_authenticated = auth_score >= self.auth_threshold

        # Handle authentication changes
        if was_authenticated and not self.is_authenticated:
            self._handle_auth_failure(auth_score)
        elif not was_authenticated and self.is_authenticated:
            self._handle_auth_success(auth_score)
        elif self.is_authenticated:
            # Continuous monitoring for risks
            risk_score = self._calculate_risk_score()
            if risk_score > self.risk_threshold:
                self._handle_risk_detected(risk_score)

        self.last_auth_check = current_time
        return self.is_authenticated

    def _should_check_auth(self) -> bool:
        """Determine if authentication check is needed"""
        if not self.is_authenticated:
            return True  # Always check if not authenticated

        # Check time-based re-authentication
        if time.time() - self.last_auth_check > self.reauth_interval:
            return True

        # Check if we have enough data for assessment
        if len(self.activity_buffer) < 5:
            return False

        return True

    def _calculate_auth_score(self) -> float:
        """Calculate overall authentication score"""
        if not self.profiler or not self.activity_buffer:
            return 0.5  # Neutral score for insufficient data

        recent_emotions = [entry['emotion_data'] for entry in list(self.activity_buffer)[-10:]]

        # Get similarity score from profiler
        similarity_score = self.profiler.get_similarity_score(recent_emotions)

        # Calculate temporal consistency
        temporal_score = self._calculate_temporal_consistency()

        # Calculate context consistency
        context_score = self._calculate_context_consistency()

        # Weighted combination
        weights = [
            self.config['emotion_weight'],
            self.config['temporal_weight'],
            self.config['context_weight']
        ]

        scores = [similarity_score, temporal_score, context_score]
        auth_score = np.average(scores, weights=weights)

        return max(0.0, min(1.0, auth_score))

    def _calculate_temporal_consistency(self) -> float:
        """Calculate how consistent behavior is with temporal patterns"""
        if not self.profiler or len(self.activity_buffer) < 3:
            return 0.5

        recent_entries = list(self.activity_buffer)[-5:]
        current_hour = datetime.fromtimestamp(time.time()).hour

        # Check if current emotions match hourly patterns
        consistent_count = 0
        total_count = len(recent_entries)

        for entry in recent_entries:
            emotion = entry['emotion_data']['emotion']
            timestamp = datetime.fromtimestamp(entry['timestamp'])
            hour = timestamp.hour

            if hour in self.profiler.temporal_patterns.get('hourly', {}):
                expected_emotions = self.profiler.temporal_patterns['hourly'][hour]
                if emotion in expected_emotions:
                    consistent_count += 1

        return consistent_count / total_count if total_count > 0 else 0.5

    def _calculate_context_consistency(self) -> float:
        """Calculate context-based consistency"""
        if len(self.activity_buffer) < 3:
            return 0.5

        # Simple context consistency based on emotion confidence patterns
        confidences = [entry['emotion_data']['confidence'] for entry in list(self.activity_buffer)[-5:]]

        if len(confidences) < 2:
            return 0.5

        # Check for sudden changes in confidence (potential anomaly)
        confidence_std = np.std(confidences)
        avg_confidence = np.mean(confidences)

        # Lower standard deviation indicates more consistent behavior
        if avg_confidence > 0.5:
            consistency_score = max(0.0, 1.0 - (confidence_std / avg_confidence))
        else:
            consistency_score = 0.5

        return consistency_score

    def _calculate_risk_score(self) -> float:
        """Calculate current risk score"""
        if not self.profiler or len(self.activity_buffer) < 5:
            return 0.0

        recent_emotions = [entry['emotion_data'] for entry in list(self.activity_buffer)[-5:]]

        # Get anomalies from profiler
        total_anomaly_score = 0.0
        anomaly_count = 0

        for emotion_data in recent_emotions:
            anomaly = self.profiler.get_behavioral_anomalies(emotion_data)
            if anomaly['is_anomalous']:
                total_anomaly_score += anomaly['anomaly_score']
                anomaly_count += 1

        if anomaly_count == 0:
            return 0.0

        avg_anomaly_score = total_anomaly_score / anomaly_count

        # Additional risk factors
        session_duration = time.time() - self.session_start
        if session_duration > 3600:  # After 1 hour
            avg_anomaly_score += 0.1

        return min(1.0, avg_anomaly_score)

    def _adapt_threshold(self) -> float:
        """Adapt authentication threshold based on behavior patterns"""
        if len(self.auth_score_history) < 10:
            return self.auth_threshold

        recent_scores = list(self.auth_score_history)[-20:]

        # Calculate mean and standard deviation
        mean_score = np.mean(recent_scores)
        std_score = np.std(recent_scores)

        # Adjust threshold based on behavior stability
        if std_score < 0.1:  # Very consistent behavior
            return max(0.5, mean_score - 0.1)
        elif std_score > 0.3:  # Very variable behavior
            return min(0.9, mean_score + 0.1)
        else:
            return mean_score

    def _handle_auth_success(self, score: float):
        """Handle successful authentication"""
        self.logger.info(f"Authentication successful for user {self.user_id} (score: {score:.3f})")

        for callback in self.security_callbacks['on_auth_success']:
            try:
                callback(self.user_id, score)
            except Exception as e:
                self.logger.error(f"Auth success callback error: {e}")

    def _handle_auth_failure(self, score: float):
        """Handle authentication failure"""
        self.logger.warning(f"Authentication failed for user {self.user_id} (score: {score:.3f})")

        for callback in self.security_callbacks['on_auth_failure']:
            try:
                callback(self.user_id, score)
            except Exception as e:
                self.logger.error(f"Auth failure callback error: {e}")

    def _handle_risk_detected(self, risk_score: float):
        """Handle risk detection"""
        self.logger.warning(f"Risk detected for user {self.user_id} (score: {risk_score:.3f})")

        for callback in self.security_callbacks['on_risk_detected']:
            try:
                callback(self.user_id, risk_score)
            except Exception as e:
                self.logger.error(f"Risk detection callback error: {e}")

    def check_session_timeout(self) -> bool:
        """Check if session has timed out due to inactivity"""
        if time.time() - self.last_activity > self.config.get('session_timeout', 1800):  # 30 minutes
            self.logger.info(f"Session timeout for user {self.user_id}")
            self.is_authenticated = False

            for callback in self.security_callbacks['on_session_timeout']:
                try:
                    callback(self.user_id)
                except Exception as e:
                    self.logger.error(f"Session timeout callback error: {e}")

            return True
        return False

    def get_auth_status(self) -> Dict:
        """Get current authentication status"""
        return {
            'user_id': self.user_id,
            'is_authenticated': self.is_authenticated,
            'last_auth_check': self.last_auth_check,
            'current_score': self.auth_score_history[-1] if self.auth_score_history else 0.0,
            'session_duration': time.time() - self.session_start,
            'activity_count': len(self.activity_buffer),
            'risk_score': self.risk_score_history[-1] if self.risk_score_history else 0.0
        }

    def reset_session(self):
        """Reset authentication session"""
        self.is_authenticated = False
        self.last_auth_check = time.time()
        self.session_start = time.time()
        self.auth_score_history.clear()
        self.risk_score_history.clear()
        self.activity_buffer.clear()
        self.logger.info(f"Session reset for user {self.user_id}")


# Example usage and testing
if __name__ == "__main__":
    # Create authentication engine
    auth_engine = AuthEngine("test_user_001")

    # Register callbacks
    def on_auth_success(user_id, score):
        print(f"✓ Authentication successful for {user_id} (score: {score:.3f})")

    def on_auth_failure(user_id, score):
        print(f"✗ Authentication failed for {user_id} (score: {score:.3f})")

    auth_engine.register_callback('on_auth_success', on_auth_success)
    auth_engine.register_callback('on_auth_failure', on_auth_failure)

    # Simulate authentication checks
    test_emotions = [
        {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()},
        {'emotion': 'neutral', 'confidence': 0.6, 'timestamp': time.time() + 1},
        {'emotion': 'happy', 'confidence': 0.9, 'timestamp': time.time() + 2},
    ]

    for emotion in test_emotions:
        is_auth = auth_engine.authenticate(emotion)
        print(f"Authenticated: {is_auth}")

    # Get status
    status = auth_engine.get_auth_status()
    print("Auth Status:", status)
