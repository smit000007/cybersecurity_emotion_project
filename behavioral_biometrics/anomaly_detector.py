import numpy as np
import time
from typing import Dict, List, Optional, Tuple, Callable
from collections import deque, defaultdict
import logging
import json
from datetime import datetime, timedelta

# Optional imports with fallbacks
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. ML features will be disabled.")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Neural network features will be disabled.")


class AnomalyDetector:
    """
    Advanced anomaly detection system for behavioral biometrics.
    Uses multiple detection methods including statistical analysis and ML models.
    """

    def __init__(self, user_id: str, config_path: str = "config/settings.json"):
        self.user_id = user_id
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()

        # Detection models - only initialize if dependencies are available
        self.isolation_forest = None
        self.scaler = None
        if SKLEARN_AVAILABLE:
            try:
                self.scaler = StandardScaler()
            except:
                self.scaler = None

        self.statistical_model = None

        # Anomaly tracking
        self.anomaly_history = deque(maxlen=200)
        self.feature_history = deque(maxlen=1000)
        self.detection_threshold = self.config.get('anomaly_threshold', 0.7)

        # Real-time detection
        self.recent_anomalies = deque(maxlen=10)
        self.anomaly_scores = deque(maxlen=50)

        # Context awareness
        self.context_features = self.config.get('context_features', [
            'time_of_day', 'day_of_week', 'session_duration', 'activity_count'
        ])

        # ML model for anomaly detection
        self.ml_model_trained = False

    def _load_config(self, config_path: str) -> Dict:
        """Load anomaly detection configuration"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                anomaly_config = config.get('anomaly_detection', {})
                return {
                    'anomaly_threshold': anomaly_config.get('threshold', 0.7),
                    'contamination': anomaly_config.get('contamination', 0.1),
                    'window_size': anomaly_config.get('window_size', 50),
                    'context_features': anomaly_config.get('context_features', [
                        'time_of_day', 'day_of_week', 'session_duration', 'activity_count'
                    ]),
                    'enable_ml_detection': anomaly_config.get('enable_ml', True),
                    'statistical_sensitivity': anomaly_config.get('stat_sensitivity', 2.0),
                    'temporal_decay': anomaly_config.get('temporal_decay', 0.9),
                    'ensemble_weight': anomaly_config.get('ensemble_weight', 0.6)
                }
        except FileNotFoundError:
            return {
                'anomaly_threshold': 0.7,
                'contamination': 0.1,
                'window_size': 50,
                'context_features': ['time_of_day', 'day_of_week', 'session_duration', 'activity_count'],
                'enable_ml_detection': True,
                'statistical_sensitivity': 2.0,
                'temporal_decay': 0.9,
                'ensemble_weight': 0.6
            }

    def _setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger(f"AnomalyDetector_{self.user_id}")

    def extract_features(self, emotion_data: Dict, context: Optional[Dict] = None) -> np.ndarray:
        """
        Extract features from emotion data for anomaly detection

        Args:
            emotion_data: Emotion detection results
            context: Additional context information

        Returns:
            Feature vector for anomaly detection
        """
        features = []

        # Emotion-based features
        emotion = emotion_data.get('emotion', 'neutral')
        confidence = emotion_data.get('confidence', 0.5)
        timestamp = emotion_data.get('timestamp', time.time())

        # Basic emotion features
        features.extend([
            confidence,
            1.0 if emotion in ['happy', 'excited'] else 0.0,  # Positive emotion indicator
            1.0 if emotion in ['sad', 'angry', 'fearful'] else 0.0,  # Negative emotion indicator
            len(emotion),  # Emotion name length (simple complexity measure)
        ])

        # Temporal features
        current_time = datetime.fromtimestamp(timestamp)
        features.extend([
            current_time.hour / 24.0,  # Normalized hour
            current_time.weekday() / 7.0,  # Normalized day of week
            np.sin(2 * np.pi * current_time.hour / 24),  # Cyclic hour encoding
            np.cos(2 * np.pi * current_time.hour / 24),  # Cyclic hour encoding
        ])

        # Context features
        if context:
            features.extend([
                context.get('session_duration', 0) / 3600,  # Normalized session duration
                context.get('activity_count', 0) / 100,  # Normalized activity count
                context.get('typing_speed', 0),  # If available
                context.get('mouse_movement', 0),  # If available
            ])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])  # Default context values

        # Statistical features from recent history
        if len(self.feature_history) > 10:
            recent_features = np.array(list(self.feature_history)[-10:])
            features.extend([
                np.mean(recent_features, axis=0).tolist(),
                np.std(recent_features, axis=0).tolist(),
                np.min(recent_features, axis=0).tolist(),
                np.max(recent_features, axis=0).tolist(),
            ])
        else:
            # Pad with zeros if insufficient history
            features.extend([0.0] * (len(features) * 4))

        return np.array(features)

    def update_history(self, emotion_data: Dict, context: Optional[Dict] = None):
        """Update feature history with new data"""
        features = self.extract_features(emotion_data, context)
        self.feature_history.append(features)

        # Retrain ML model periodically
        if len(self.feature_history) % 50 == 0 and self.config['enable_ml_detection']:
            self._train_ml_model()

    def _train_ml_model(self):
        """Train the ML model for anomaly detection"""
        if len(self.feature_history) < 50:
            return

        try:
            # Prepare training data
            X = np.array(list(self.feature_history))

            # Remove outliers for training (clean data)
            if len(X) > 100:
                # Use statistical method to remove obvious outliers for training
                mean_features = np.mean(X, axis=0)
                std_features = np.std(X, axis=0)
                z_scores = np.abs((X - mean_features) / (std_features + 1e-8))
                clean_mask = np.all(z_scores < 3, axis=1)  # Keep data within 3 std devs
                X_clean = X[clean_mask]
            else:
                X_clean = X

            if len(X_clean) < 20:
                self.logger.warning("Insufficient clean data for ML model training")
                return

            # Train Isolation Forest
            self.isolation_forest = IsolationForest(
                n_estimators=100,
                contamination=self.config['contamination'],
                random_state=42
            )
            self.isolation_forest.fit(X_clean)
            self.scaler.fit(X_clean)

            self.ml_model_trained = True
            self.logger.info(f"ML model trained with {len(X_clean)} samples")

        except Exception as e:
            self.logger.error(f"Error training ML model: {e}")

    def detect_anomaly(self, emotion_data: Dict, context: Optional[Dict] = None) -> Dict:
        """
        Detect anomalies in the given emotion data

        Args:
            emotion_data: Current emotion detection results
            context: Additional context information

        Returns:
            Anomaly detection results with scores and explanations
        """
        # Update history
        self.update_history(emotion_data, context)

        anomaly_result = {
            'is_anomalous': False,
            'anomaly_score': 0.0,
            'confidence': 0.0,
            'method_scores': {},
            'explanations': [],
            'risk_level': 'low',  # low, medium, high, critical
            'timestamp': time.time()
        }

        # Statistical anomaly detection
        stat_score, stat_confidence, stat_explanations = self._statistical_detection(emotion_data)
        anomaly_result['method_scores']['statistical'] = stat_score
        anomaly_result['explanations'].extend(stat_explanations)

        # ML-based anomaly detection
        ml_score = 0.0
        ml_confidence = 0.0
        if self.config['enable_ml_detection'] and self.ml_model_trained:
            ml_score, ml_confidence = self._ml_detection(emotion_data, context)
            anomaly_result['method_scores']['ml'] = ml_score

        # Temporal anomaly detection
        temporal_score, temporal_explanations = self._temporal_detection(emotion_data)
        anomaly_result['method_scores']['temporal'] = temporal_score
        anomaly_result['explanations'].extend(temporal_explanations)

        # Ensemble scoring
        weights = {
            'statistical': 0.4,
            'ml': self.config['ensemble_weight'],
            'temporal': 0.2
        }

        total_weight = sum(weights.values())
        anomaly_score = (
            weights['statistical'] * stat_score +
            weights['ml'] * ml_score +
            weights['temporal'] * temporal_score
        ) / total_weight

        anomaly_result['anomaly_score'] = anomaly_score
        anomaly_result['confidence'] = max(stat_confidence, ml_confidence)

        # Determine if anomalous
        anomaly_result['is_anomalous'] = anomaly_score > self.detection_threshold

        # Determine risk level
        if anomaly_score > 0.8:
            anomaly_result['risk_level'] = 'critical'
        elif anomaly_score > 0.6:
            anomaly_result['risk_level'] = 'high'
        elif anomaly_score > 0.4:
            anomaly_result['risk_level'] = 'medium'

        # Record anomaly
        self.anomaly_history.append(anomaly_result)
        self.anomaly_scores.append(anomaly_score)

        # Update recent anomalies
        if anomaly_result['is_anomalous']:
            self.recent_anomalies.append(anomaly_result)

        return anomaly_result

    def _statistical_detection(self, emotion_data: Dict) -> Tuple[float, float, List[str]]:
        """Statistical anomaly detection using z-scores and distributions"""
        explanations = []
        score = 0.0
        confidence = 0.0

        if len(self.feature_history) < 20:
            return 0.5, 0.5, ["Insufficient data for statistical analysis"]

        # Get current features
        current_features = self.extract_features(emotion_data)

        # Calculate statistical measures
        recent_features = np.array(list(self.feature_history)[-20:])
        mean_features = np.mean(recent_features, axis=0)
        std_features = np.std(recent_features, axis=0)

        # Z-score analysis
        z_scores = np.abs((current_features - mean_features) / (std_features + 1e-8))
        max_z_score = np.max(z_scores)

        # Mahalanobis distance (simplified)
        if len(recent_features) > 10:
            cov_matrix = np.cov(recent_features.T)
            if np.linalg.det(cov_matrix) > 1e-8:
                inv_cov = np.linalg.inv(cov_matrix)
                diff = current_features - mean_features
                mahalanobis_dist = np.sqrt(np.dot(np.dot(diff, inv_cov), diff))
                score = min(1.0, mahalanobis_dist / 10.0)  # Normalize
                confidence = 0.8

                if mahalanobis_dist > 5:
                    explanations.append(f"High Mahalanobis distance: {mahalanobis_dist:.2f}")
            else:
                score = min(1.0, max_z_score / 3.0)
                confidence = 0.6
        else:
            score = min(1.0, max_z_score / 3.0)
            confidence = 0.6

        if max_z_score > self.config['statistical_sensitivity']:
            explanations.append(f"High z-score detected: {max_z_score:.2f}")

        return score, confidence, explanations

    def _ml_detection(self, emotion_data: Dict, context: Optional[Dict] = None) -> Tuple[float, float]:
        """ML-based anomaly detection using Isolation Forest"""
        if not self.ml_model_trained or not self.isolation_forest or not SKLEARN_AVAILABLE:
            return 0.5, 0.0

        try:
            features = self.extract_features(emotion_data, context).reshape(1, -1)
            if self.scaler:
                scaled_features = self.scaler.transform(features)
            else:
                scaled_features = features

            # Get anomaly score from Isolation Forest
            anomaly_score = -self.isolation_forest.decision_function(scaled_features)[0]

            # Convert to 0-1 scale (higher = more anomalous)
            ml_score = min(1.0, anomaly_score / 2.0)

            return ml_score, 0.9  # High confidence in ML predictions

        except Exception as e:
            self.logger.error(f"ML detection error: {e}")
            return 0.5, 0.0

    def _temporal_detection(self, emotion_data: Dict) -> Tuple[float, List[str]]:
        """Temporal pattern-based anomaly detection"""
        explanations = []
        score = 0.0

        if len(self.anomaly_history) < 10:
            return 0.5, ["Insufficient temporal data"]

        # Check for sudden changes in anomaly scores
        recent_scores = list(self.anomaly_scores)[-10:]
        if len(recent_scores) > 1:
            score_variation = np.std(recent_scores)
            if score_variation > 0.3:
                score += 0.3
                explanations.append(f"High variation in recent anomaly scores: {score_variation:.2f}")

        # Check for patterns in recent anomalies
        recent_anomaly_count = sum(1 for a in list(self.recent_anomalies)[-5:] if a['is_anomalous'])
        if recent_anomaly_count >= 3:
            score += 0.4
            explanations.append(f"Multiple recent anomalies detected: {recent_anomaly_count}")

        # Check timing patterns
        current_time = datetime.fromtimestamp(emotion_data['timestamp'])
        if 0 <= current_time.hour <= 6:  # Late night/early morning
            score += 0.2
            explanations.append("Unusual timing (late night/early morning)")

        return min(1.0, score), explanations

    def get_anomaly_summary(self) -> Dict:
        """Get summary of recent anomaly detection results"""
        if not self.anomaly_history:
            return {"status": "no_data"}

        recent_anomalies = list(self.anomaly_history)[-20:]

        anomalous_count = sum(1 for a in recent_anomalies if a['is_anomalous'])
        avg_score = np.mean([a['anomaly_score'] for a in recent_anomalies])

        return {
            'user_id': self.user_id,
            'total_detections': len(recent_anomalies),
            'anomalous_detections': anomalous_count,
            'anomaly_rate': anomalous_count / len(recent_anomalies),
            'average_anomaly_score': avg_score,
            'risk_level': 'high' if avg_score > 0.7 else 'medium' if avg_score > 0.5 else 'low',
            'recent_trend': 'increasing' if len(self.anomaly_scores) > 5 and
                           np.mean(list(self.anomaly_scores)[-5:]) > np.mean(list(self.anomaly_scores)[-10:-5]) else 'stable'
        }

    def adjust_sensitivity(self, false_positive_rate: float = 0.1):
        """Adjust detection sensitivity based on false positive rate"""
        if false_positive_rate > 0.2:  # Too many false positives
            self.detection_threshold = min(0.9, self.detection_threshold + 0.1)
            self.logger.info(f"Increased threshold to {self.detection_threshold:.2f}")
        elif false_positive_rate < 0.05:  # Too few detections
            self.detection_threshold = max(0.3, self.detection_threshold - 0.1)
            self.logger.info(f"Decreased threshold to {self.detection_threshold:.2f}")


# Example usage and testing
if __name__ == "__main__":
    # Create anomaly detector
    detector = AnomalyDetector("test_user_001")

    # Simulate some emotion data
    test_emotions = [
        {'emotion': 'happy', 'confidence': 0.8, 'timestamp': time.time()},
        {'emotion': 'neutral', 'confidence': 0.6, 'timestamp': time.time() + 1},
        {'emotion': 'surprised', 'confidence': 0.9, 'timestamp': time.time() + 2},  # Potential anomaly
    ]

    for emotion in test_emotions:
        anomaly = detector.detect_anomaly(emotion)
        print(f"Anomaly Detection: {anomaly}")

    # Get summary
    summary = detector.get_anomaly_summary()
    print("Anomaly Summary:", summary)
