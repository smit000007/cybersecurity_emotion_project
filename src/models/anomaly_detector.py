"""
Advanced Anomaly Detection with LSTM
Deep learning-based behavioral anomaly detection
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import time
from typing import Dict, List, Tuple, Optional
from collections import deque
import logging
import json

class LSTMAnomalyDetector(nn.Module):
    """
    LSTM-based anomaly detector for behavioral biometrics
    Features:
    - Sequence modeling for temporal patterns
    - Attention mechanism for important features
    - Multi-head output for different anomaly types
    - Online learning capability
    """

    def __init__(self, input_size: int = 64, hidden_size: int = 128, num_layers: int = 2):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )

        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=8,
            dropout=0.1
        )

        # Output layers for different anomaly types
        self.anomaly_classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # 3 anomaly types: behavioral, temporal, contextual
        )

        # Confidence scoring
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # LSTM processing
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Attention mechanism
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)

        # Global average pooling
        sequence_repr = torch.mean(attn_out, dim=1)

        # Anomaly classification
        anomaly_scores = self.anomaly_classifier(sequence_repr)

        # Confidence scores
        confidence = self.confidence_head(sequence_repr)

        return anomaly_scores, confidence, attn_weights

class BehavioralSequenceDataset(Dataset):
    """Dataset for behavioral sequence data"""

    def __init__(self, sequences: List[np.ndarray], labels: List[int], sequence_length: int = 50):
        self.sequences = sequences
        self.labels = labels
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]

        # Pad or truncate sequence
        if len(sequence) < self.sequence_length:
            # Pad with zeros
            padded = np.zeros((self.sequence_length, sequence.shape[1]))
            padded[:len(sequence)] = sequence
            sequence = padded
        else:
            # Truncate
            sequence = sequence[:self.sequence_length]

        return torch.FloatTensor(sequence), torch.LongTensor([label])

class AdvancedAnomalyDetector:
    """
    Advanced anomaly detection system with LSTM
    Features:
    - Deep learning-based sequence analysis
    - Multi-type anomaly detection
    - Online learning and adaptation
    - Real-time performance monitoring
    """

    def __init__(self, user_id: str, config_path: str = "config/anomaly_config.json"):
        self.user_id = user_id
        self.config = self._load_config(config_path)
        self.logger = logging.getLogger(f"AnomalyDetector_{user_id}")

        # LSTM model
        self.model = None
        self.scaler = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Data storage
        self.behavioral_sequences = deque(maxlen=1000)
        self.anomaly_history = deque(maxlen=500)
        self.feature_history = deque(maxlen=2000)

        # Training state
        self.model_trained = False
        self.last_training = 0
        self.training_interval = 3600  # Train every hour

        # Load or initialize model
        self._initialize_model()

    def _load_config(self, config_path: str) -> Dict:
        """Load anomaly detection configuration"""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {
                'sequence_length': 50,
                'feature_dim': 64,
                'hidden_size': 128,
                'num_layers': 2,
                'anomaly_threshold': 0.8,
                'training_batch_size': 32,
                'learning_rate': 0.001,
                'enable_online_learning': True
            }

    def _initialize_model(self):
        """Initialize or load LSTM model"""
        try:
            # Try to load existing model
            model_path = self.config.get('model_path', f'models/lstm_anomaly_{self.user_id}.pth')
            if os.path.exists(model_path):
                self.model = LSTMAnomalyDetector(
                    input_size=self.config['feature_dim'],
                    hidden_size=self.config['hidden_size'],
                    num_layers=self.config['num_layers']
                )
                self.model.load_state_dict(torch.load(model_path, map_location=self.device'))
                self.model.to(self.device)
                self.model.eval()
                self.model_trained = True
                self.logger.info("Loaded existing LSTM model")
            else:
                # Create new model
                self.model = LSTMAnomalyDetector(
                    input_size=self.config['feature_dim'],
                    hidden_size=self.config['hidden_size'],
                    num_layers=self.config['num_layers']
                )
                self.model.to(self.device)
                self.logger.info("Created new LSTM model")

        except Exception as e:
            self.logger.error(f"Error initializing model: {e}")
            self.model = None

    def extract_features(self, emotion_data: Dict, context: Optional[Dict] = None) -> np.ndarray:
        """Extract features from emotion data for LSTM input"""
        features = []

        # Basic emotion features
        emotion = emotion_data.get('emotion', 'neutral')
        confidence = emotion_data.get('confidence', 0.0)
        timestamp = emotion_data.get('timestamp', time.time())

        # Emotion encoding (one-hot)
        emotion_map = {'happy': 0, 'sad': 1, 'angry': 2, 'surprised': 3,
                      'neutral': 4, 'fear': 5, 'disgust': 6, 'contempt': 7}
        emotion_encoded = [0] * 8
        emotion_encoded[emotion_map.get(emotion, 4)] = 1

        features.extend(emotion_encoded)
        features.append(confidence)

        # Temporal features
        current_time = datetime.fromtimestamp(timestamp)
        features.extend([
            current_time.hour / 24.0,  # Hour of day
            current_time.weekday() / 7.0,  # Day of week
            np.sin(2 * np.pi * current_time.hour / 24),  # Hour sine
            np.cos(2 * np.pi * current_time.hour / 24),  # Hour cosine
        ])

        # Context features
        if context:
            features.extend([
                context.get('session_duration', 0) / 3600,  # Normalize to hours
                len(context.get('activity_history', [])),
                context.get('risk_score', 0.0)
            ])

        # Statistical features from history
        if len(self.feature_history) > 0:
            recent_features = list(self.feature_history)[-10:]  # Last 10 features
            features.extend([
                np.mean(recent_features),  # Mean of recent features
                np.std(recent_features),   # Standard deviation
                np.min(recent_features),   # Minimum
                np.max(recent_features),   # Maximum
            ])

        # Pad or truncate to feature dimension
        target_dim = self.config['feature_dim']
        if len(features) < target_dim:
            features.extend([0] * (target_dim - len(features)))
        else:
            features = features[:target_dim]

        return np.array(features, dtype=np.float32)

    def detect_anomaly(self, emotion_data: Dict, context: Optional[Dict] = None) -> Dict:
        """Detect anomalies using LSTM model"""
        try:
            # Extract features
            features = self.extract_features(emotion_data, context)
            self.feature_history.append(features)

            # Prepare sequence for LSTM
            if len(self.feature_history) >= self.config['sequence_length']:
                sequence = np.array(list(self.feature_history)[-self.config['sequence_length']:])
                sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)

                if self.model and self.model_trained:
                    # Get LSTM predictions
                    self.model.eval()
                    with torch.no_grad():
                        anomaly_scores, confidence, attention_weights = self.model(sequence_tensor)

                    # Convert to probabilities
                    anomaly_probs = F.softmax(anomaly_scores, dim=1).cpu().numpy()[0]

                    # Calculate overall anomaly score
                    overall_anomaly_score = np.max(anomaly_probs)
                    confidence_score = confidence.cpu().numpy()[0][0]

                    # Determine anomaly types
                    anomaly_types = ['behavioral', 'temporal', 'contextual']
                    dominant_anomaly = anomaly_types[np.argmax(anomaly_probs)]

                    # Determine if anomalous
                    is_anomalous = overall_anomaly_score > self.config['anomaly_threshold']
                    risk_level = 'high' if overall_anomaly_score > 0.9 else 'medium' if overall_anomaly_score > 0.7 else 'low'

                    anomaly_result = {
                        'is_anomalous': is_anomalous,
                        'anomaly_score': float(overall_anomaly_score),
                        'confidence': float(confidence_score),
                        'risk_level': risk_level,
                        'anomaly_types': {
                            'behavioral': float(anomaly_probs[0]),
                            'temporal': float(anomaly_probs[1]),
                            'contextual': float(anomaly_probs[2])
                        },
                        'dominant_type': dominant_anomaly,
                        'explanations': self._generate_explanations(anomaly_probs, dominant_anomaly),
                        'detection_method': 'lstm_deep_learning'
                    }

                else:
                    # Fallback to statistical method
                    anomaly_result = self._statistical_detection(features, emotion_data)

                # Store result
                self.anomaly_history.append(anomaly_result)

                # Trigger online learning if enabled
                if self.config.get('enable_online_learning', True):
                    self._online_learning_update(features, anomaly_result)

                return anomaly_result

            else:
                # Not enough data for LSTM
                return {
                    'is_anomalous': False,
                    'anomaly_score': 0.0,
                    'confidence': 0.0,
                    'risk_level': 'low',
                    'explanations': ['Insufficient data for analysis'],
                    'detection_method': 'insufficient_data'
                }

        except Exception as e:
            self.logger.error(f"Error in anomaly detection: {e}")
            return {
                'is_anomalous': False,
                'anomaly_score': 0.0,
                'confidence': 0.0,
                'risk_level': 'low',
                'explanations': ['Detection error'],
                'detection_method': 'error'
            }

    def _statistical_detection(self, features: np.ndarray, emotion_data: Dict) -> Dict:
        """Fallback statistical anomaly detection"""
        # Simple statistical method when LSTM is not available
        anomaly_score = 0.0
        explanations = []

        # Check feature deviations
        if len(self.feature_history) > 10:
            recent_features = np.array(list(self.feature_history)[-10:])
            feature_mean = np.mean(recent_features, axis=0)
            feature_std = np.std(recent_features, axis=0)

            # Z-score calculation
            z_scores = np.abs((features - feature_mean) / (feature_std + 1e-8))
            max_z_score = np.max(z_scores)

            if max_z_score > 2.0:
                anomaly_score = min(1.0, max_z_score / 4.0)
                explanations.append(f"Unusual feature pattern detected (z-score: {max_z_score:.2f})")

        # Check emotion confidence
        confidence = emotion_data.get('confidence', 0.0)
        if confidence < 0.5:
            anomaly_score = max(anomaly_score, 0.3)
            explanations.append("Low confidence in emotion detection")

        risk_level = 'high' if anomaly_score > 0.8 else 'medium' if anomaly_score > 0.5 else 'low'

        return {
            'is_anomalous': anomaly_score > 0.6,
            'anomaly_score': anomaly_score,
            'confidence': 0.7,
            'risk_level': risk_level,
            'explanations': explanations,
            'detection_method': 'statistical_fallback'
        }

    def _generate_explanations(self, anomaly_probs: np.ndarray, dominant_type: str) -> List[str]:
        """Generate human-readable explanations for anomalies"""
        explanations = []

        if anomaly_probs[0] > 0.7:  # Behavioral anomaly
            explanations.append("Unusual behavioral pattern detected")
        if anomaly_probs[1] > 0.7:  # Temporal anomaly
            explanations.append("Unusual timing of emotional response")
        if anomaly_probs[2] > 0.7:  # Contextual anomaly
            explanations.append("Emotional response inconsistent with context")

        if not explanations:
            explanations.append(f"Potential {dominant_type} anomaly detected")

        return explanations

    def _online_learning_update(self, features: np.ndarray, anomaly_result: Dict):
        """Update model with online learning"""
        try:
            # Only update if we have enough data and anomaly is detected
            if len(self.feature_history) > 100 and anomaly_result['is_anomalous']:
                # This would implement online learning
                # For now, we'll log the need for retraining
                current_time = time.time()
                if current_time - self.last_training > self.training_interval:
                    self.logger.info("Online learning update triggered")
                    self.last_training = current_time

        except Exception as e:
            self.logger.error(f"Online learning error: {e}")

    def get_anomaly_summary(self) -> Dict:
        """Get summary of recent anomalies"""
        try:
            if not self.anomaly_history:
                return {"total_anomalies": 0, "recent_rate": 0.0}

            recent_anomalies = list(self.anomaly_history)[-50:]  # Last 50 detections
            anomalous_count = sum(1 for a in recent_anomalies if a['is_anomalous'])

            return {
                "total_detections": len(recent_anomalies),
                "anomalous_count": anomalous_count,
                "anomaly_rate": anomalous_count / len(recent_anomalies),
                "avg_confidence": np.mean([a['confidence'] for a in recent_anomalies]),
                "dominant_detection_method": max(
                    set([a['detection_method'] for a in recent_anomalies]),
                    key=[a['detection_method'] for a in recent_anomalies].count
                )
            }

        except Exception as e:
            self.logger.error(f"Error getting anomaly summary: {e}")
            return {"error": str(e)}

    def train_model(self, training_data: List[Tuple[np.ndarray, int]]) -> bool:
        """Train the LSTM model with provided data"""
        try:
            if not training_data:
                self.logger.error("No training data provided")
                return False

            # Prepare training data
            sequences = [seq for seq, _ in training_data]
            labels = [label for _, label in training_data]

            dataset = BehavioralSequenceDataset(sequences, labels, self.config['sequence_length'])
            dataloader = DataLoader(dataset, batch_size=self.config['training_batch_size'], shuffle=True)

            # Training setup
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config['learning_rate'])

            self.model.train()

            # Training loop
            for epoch in range(10):  # Quick training
                epoch_loss = 0
                for sequences_batch, labels_batch in dataloader:
                    sequences_batch = sequences_batch.to(self.device)
                    labels_batch = labels_batch.squeeze().to(self.device)

                    optimizer.zero_grad()

                    # Forward pass
                    anomaly_scores, _, _ = self.model(sequences_batch)
                    loss = criterion(anomaly_scores, labels_batch)

                    # Backward pass
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()

                self.logger.info(f"Training epoch {epoch+1}/10, loss: {epoch_loss:.4f}")

            # Save trained model
            model_path = self.config.get('model_path', f'models/lstm_anomaly_{self.user_id}.pth')
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save(self.model.state_dict(), model_path)

            self.model_trained = True
            self.logger.info("LSTM model trained and saved")

            return True

        except Exception as e:
            self.logger.error(f"Error training model: {e}")
            return False
