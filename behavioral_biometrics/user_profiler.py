import os
import json
import numpy as np
import torch
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pickle
import hashlib
import logging
from pathlib import Path


class UserProfiler:
    """
    Manages user behavior profiles for continuous authentication.
    Builds and updates emotional behavior patterns for each user.
    """

    def __init__(self, user_id: str, config_path: str = "config/settings.json"):
        self.user_id = user_id
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()

        # Profile data structure
        self.profile_data = {
            'user_id': user_id,
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat(),
            'emotion_patterns': {},
            'session_stats': {},
            'behavioral_baseline': {},
            'activity_history': deque(maxlen=1000),  # Keep last 1000 emotion events
            'profile_strength': 0.0  # How well-established the profile is (0-1)
        }

        # Statistical models
        self.emotion_distributions = {}
        self.temporal_patterns = {}
        self.contextual_behaviors = defaultdict(dict)

        # Profile storage
        self.profile_dir = Path("user_profiles")
        self.profile_dir.mkdir(exist_ok=True)
        self.profile_path = self.profile_dir / f"{self.user_id}_profile.pkl"

        # Load existing profile if available
        self.load_profile()

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration settings"""
        default_config = {
            'min_samples_for_profile': 50,
            'profile_update_weight': 0.1,
            'temporal_window': 300,  # 5 minutes
            'context_features': ['time_of_day', 'day_of_week', 'activity_type'],
            'similarity_threshold': 0.7
        }

        try:
            with open(config_path, 'r') as f:
                loaded_config = json.load(f)
                # Merge with defaults to ensure all required keys are present
                default_config.update(loaded_config)
                return default_config
        except FileNotFoundError:
            return default_config

    def _setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger(f"UserProfiler_{self.user_id}")

    def load_profile(self):
        """Load existing user profile from disk"""
        if self.profile_path.exists():
            try:
                with open(self.profile_path, 'rb') as f:
                    self.profile_data = pickle.load(f)
                self.logger.info(f"Loaded existing profile for user {self.user_id}")
            except Exception as e:
                self.logger.warning(f"Could not load profile: {e}")

    def save_profile(self):
        """Save current profile to disk"""
        try:
            self.profile_data['last_updated'] = datetime.now().isoformat()
            with open(self.profile_path, 'wb') as f:
                pickle.dump(self.profile_data, f)
            self.logger.info(f"Saved profile for user {self.user_id}")
        except Exception as e:
            self.logger.error(f"Could not save profile: {e}")

    def update_profile(self, emotion_data: Dict, context: Optional[Dict] = None):
        """
        Update user profile with new emotion data

        Args:
            emotion_data: Dict containing 'emotion', 'confidence', 'timestamp'
            context: Optional context information (time, activity, etc.)
        """
        if not self._is_valid_emotion_data(emotion_data):
            return

        # Add to activity history
        emotion_entry = {
            'emotion': emotion_data['emotion'],
            'confidence': emotion_data['confidence'],
            'timestamp': emotion_data['timestamp'],
            'context': context or {}
        }
        self.profile_data['activity_history'].append(emotion_entry)

        # Update emotion patterns
        self._update_emotion_patterns(emotion_entry)

        # Update temporal patterns
        if len(self.profile_data['activity_history']) > 10:
            self._update_temporal_patterns()

        # Update behavioral baseline
        self._update_behavioral_baseline()

        # Update profile strength
        self._update_profile_strength()

        # Save periodically
        if len(self.profile_data['activity_history']) % 100 == 0:
            self.save_profile()

    def _is_valid_emotion_data(self, emotion_data: Dict) -> bool:
        """Validate emotion data"""
        required_keys = ['emotion', 'confidence', 'timestamp']
        return all(key in emotion_data for key in required_keys)

    def _update_emotion_patterns(self, emotion_entry: Dict):
        """Update emotion distribution patterns"""
        emotion = emotion_entry['emotion']
        confidence = emotion_entry['confidence']

        if emotion not in self.emotion_distributions:
            self.emotion_distributions[emotion] = {
                'count': 0,
                'total_confidence': 0,
                'confidence_history': deque(maxlen=100),
                'timestamps': deque(maxlen=100)
            }

        # Update statistics
        self.emotion_distributions[emotion]['count'] += 1
        self.emotion_distributions[emotion]['total_confidence'] += confidence
        self.emotion_distributions[emotion]['confidence_history'].append(confidence)
        self.emotion_distributions[emotion]['timestamps'].append(emotion_entry['timestamp'])

    def _update_temporal_patterns(self):
        """Update temporal behavior patterns"""
        recent_entries = list(self.profile_data['activity_history'])[-50:]  # Last 50 entries

        # Time-based patterns
        hourly_patterns = defaultdict(lambda: defaultdict(int))
        daily_patterns = defaultdict(lambda: defaultdict(int))

        for entry in recent_entries:
            timestamp = datetime.fromtimestamp(entry['timestamp'])
            hour = timestamp.hour
            day = timestamp.weekday()

            emotion = entry['emotion']
            hourly_patterns[hour][emotion] += 1
            daily_patterns[day][emotion] += 1

        self.temporal_patterns = {
            'hourly': dict(hourly_patterns),
            'daily': dict(daily_patterns)
        }

    def _update_behavioral_baseline(self):
        """Update the overall behavioral baseline"""
        if not self.emotion_distributions:
            return

        # Calculate emotion probabilities
        total_samples = sum(stats['count'] for stats in self.emotion_distributions.values())
        emotion_probs = {}

        for emotion, stats in self.emotion_distributions.items():
            emotion_probs[emotion] = {
                'probability': stats['count'] / total_samples,
                'avg_confidence': stats['total_confidence'] / stats['count'],
                'confidence_std': np.std(list(stats['confidence_history'])) if stats['confidence_history'] else 0
            }

        self.profile_data['behavioral_baseline'] = emotion_probs

        # Session statistics
        if self.profile_data['activity_history']:
            session_duration = (self.profile_data['activity_history'][-1]['timestamp'] -
                              self.profile_data['activity_history'][0]['timestamp'])
            self.profile_data['session_stats'] = {
                'total_entries': len(self.profile_data['activity_history']),
                'session_duration': session_duration,
                'emotions_detected': len(self.emotion_distributions)
            }

    def _update_profile_strength(self):
        """Calculate how well-established the profile is"""
        total_samples = len(self.profile_data['activity_history'])
        min_samples = self.config['min_samples_for_profile']

        if total_samples >= min_samples:
            # Profile strength based on sample count and diversity
            emotion_diversity = len(self.emotion_distributions)
            max_diversity = 8  # Assuming 8 emotion classes

            sample_score = min(total_samples / min_samples, 2.0)
            diversity_score = emotion_diversity / max_diversity

            self.profile_data['profile_strength'] = (sample_score + diversity_score) / 3.0
        else:
            self.profile_data['profile_strength'] = total_samples / min_samples

    def get_similarity_score(self, current_emotions: List[Dict]) -> float:
        """
        Calculate how similar current behavior is to the user's profile

        Args:
            current_emotions: List of recent emotion data

        Returns:
            Similarity score between 0 and 1 (1 = perfect match)
        """
        if not self.profile_data['behavioral_baseline'] or not current_emotions:
            return 0.5  # Neutral score for insufficient data

        # Count emotions in current session
        current_counts = defaultdict(int)
        for emotion_data in current_emotions:
            current_counts[emotion_data['emotion']] += 1

        total_current = len(current_emotions)

        # Calculate similarity using cosine similarity
        profile_vector = []
        current_vector = []

        for emotion in set(list(self.profile_data['behavioral_baseline'].keys()) + list(current_counts.keys())):
            profile_prob = self.profile_data['behavioral_baseline'].get(emotion, {}).get('probability', 0)
            current_prob = current_counts[emotion] / total_current if total_current > 0 else 0

            profile_vector.append(profile_prob)
            current_vector.append(current_prob)

        # Cosine similarity
        profile_array = np.array(profile_vector)
        current_array = np.array(current_vector)

        if np.all(profile_array == 0) or np.all(current_array == 0):
            return 0.0

        similarity = np.dot(profile_array, current_array) / (
            np.linalg.norm(profile_array) * np.linalg.norm(current_array)
        )

        return max(0.0, min(1.0, similarity))

    def get_behavioral_anomalies(self, emotion_data: Dict, context: Optional[Dict] = None) -> Dict:
        """
        Detect behavioral anomalies based on the user's profile

        Returns:
            Dict containing anomaly scores and explanations
        """
        anomalies = {
            'is_anomalous': False,
            'anomaly_score': 0.0,
            'explanations': [],
            'risk_level': 'low'  # low, medium, high
        }

        if not self.profile_data['behavioral_baseline']:
            return anomalies

        emotion = emotion_data['emotion']
        confidence = emotion_data['confidence']

        # Check emotion probability
        emotion_prob = self.profile_data['behavioral_baseline'].get(emotion, {}).get('probability', 0)
        if emotion_prob < 0.05:  # Very rare emotion
            anomalies['anomaly_score'] += 0.3
            anomalies['explanations'].append(f"Emotion '{emotion}' is very rare in user's profile")

        # Check confidence patterns
        avg_confidence = self.profile_data['behavioral_baseline'].get(emotion, {}).get('avg_confidence', 0.5)
        confidence_diff = abs(confidence - avg_confidence)
        if confidence_diff > 0.3:
            anomalies['anomaly_score'] += 0.2
            anomalies['explanations'].append("Unusual confidence level for this emotion")

        # Check temporal patterns
        if self.temporal_patterns:
            current_hour = datetime.fromtimestamp(emotion_data['timestamp']).hour
            hourly_pattern = self.temporal_patterns.get('hourly', {})

            if current_hour in hourly_pattern:
                emotion_count = hourly_pattern[current_hour].get(emotion, 0)
                if emotion_count == 0:
                    anomalies['anomaly_score'] += 0.2
                    anomalies['explanations'].append(f"Emotion '{emotion}' unusual at this hour")

        # Determine if anomalous and risk level
        if anomalies['anomaly_score'] > 0.6:
            anomalies['is_anomalous'] = True
            anomalies['risk_level'] = 'high'
        elif anomalies['anomaly_score'] > 0.3:
            anomalies['risk_level'] = 'medium'

        return anomalies

    def get_profile_summary(self) -> Dict:
        """Get a summary of the user's profile"""
        if not self.profile_data['behavioral_baseline']:
            return {"status": "insufficient_data"}

        top_emotions = sorted(
            self.profile_data['behavioral_baseline'].items(),
            key=lambda x: x[1]['probability'],
            reverse=True
        )[:3]

        return {
            "user_id": self.user_id,
            "profile_strength": self.profile_data['profile_strength'],
            "total_samples": len(self.profile_data['activity_history']),
            "top_emotions": top_emotions,
            "session_duration": self.profile_data['session_stats'].get('session_duration', 0),
            "created_at": self.profile_data['created_at'],
            "last_updated": self.profile_data['last_updated']
        }

    def reset_profile(self):
        """Reset the user profile (for testing or privacy)"""
        self.profile_data = {
            'user_id': self.user_id,
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat(),
            'emotion_patterns': {},
            'session_stats': {},
            'behavioral_baseline': {},
            'activity_history': deque(maxlen=1000),
            'profile_strength': 0.0
        }
        self.emotion_distributions = {}
        self.temporal_patterns = {}
        self.save_profile()
        self.logger.info(f"Profile reset for user {self.user_id}")


# Example usage and testing
if __name__ == "__main__":
    # Create a sample profiler
    profiler = UserProfiler("test_user_001")

    # Simulate some emotion data
    test_emotions = [
        {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()},
        {'emotion': 'neutral', 'confidence': 0.6, 'timestamp': time.time() + 1},
        {'emotion': 'happy', 'confidence': 0.9, 'timestamp': time.time() + 2},
    ]

    for emotion in test_emotions:
        profiler.update_profile(emotion)

    # Get profile summary
    summary = profiler.get_profile_summary()
    print("Profile Summary:", summary)

    # Test similarity
    similarity = profiler.get_similarity_score(test_emotions)
    print(f"Similarity Score: {similarity:.3f}")

    # Test anomaly detection
    anomaly = profiler.get_behavioral_anomalies(test_emotions[0])
    print("Anomaly Detection:", anomaly)
