import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import time


class ConfigManager:
    """
    Centralized configuration manager for the behavioral biometrics system.
    Handles loading, validation, and updating of configuration settings.
    """

    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        self.logger = self._setup_logging()

        # Default configurations
        self.default_configs = {
            'settings.json': self._get_default_settings(),
            'training_config.json': self._get_default_training_config(),
            'privacy_config.json': self._get_default_privacy_config()
        }

        # Load all configurations
        self.configs = {}
        self.load_all_configs()

    def _setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger("ConfigManager")

    def _get_default_settings(self) -> Dict[str, Any]:
        """Get default system settings"""
        return {
            "model_path": "saved_models/emotion_model.pth",
            "class_mapping_path": "saved_models/class_to_idx.pth",
            "frame_skip": 2,
            "enable_async_processing": True,
            "authentication_threshold": 0.7,
            "risk_threshold": 0.8,
            "session_timeout": 1800,
            "log_level": "INFO",
            "camera_settings": {
                "width": 640,
                "height": 480,
                "fps": 30
            },
            "performance": {
                "max_memory_usage": 512,  # MB
                "enable_profiling": False
            }
        }

    def _get_default_training_config(self) -> Dict[str, Any]:
        """Get default training configuration"""
        return {
            "batch_size": 64,
            "epochs": 30,
            "learning_rate": 0.001,
            "data_augmentation": {
                "rotation": 15,
                "horizontal_flip": True,
                "brightness_jitter": 0.3,
                "contrast_jitter": 0.3
            },
            "model_architecture": "efficientnet_b0",
            "validation_split": 0.2,
            "early_stopping": {
                "patience": 5,
                "min_delta": 0.001
            }
        }

    def _get_default_privacy_config(self) -> Dict[str, Any]:
        """Get default privacy configuration"""
        return {
            "data_retention": {
                "profile_data_days": 90,
                "session_logs_days": 30,
                "video_frames_hours": 24
            },
            "consent_required": True,
            "data_minimization": {
                "store_raw_emotions": False,
                "store_video_frames": False,
                "anonymize_user_ids": False
            },
            "user_rights": {
                "allow_profile_deletion": True,
                "allow_data_export": True,
                "allow_consent_withdrawal": True
            },
            "third_party_sharing": {
                "share_with_siem": True,
                "share_with_security_team": True,
                "share_anonymized_data": False
            }
        }

    def load_all_configs(self):
        """Load all configuration files"""
        for config_name in self.default_configs.keys():
            config_path = self.config_dir / config_name
            self.configs[config_name] = self.load_config(config_path)

    def load_config(self, config_path: Path) -> Dict[str, Any]:
        """Load a specific configuration file"""
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    user_config = json.load(f)
                # Merge with defaults
                default_config = self.default_configs.get(config_path.name, {})
                merged_config = self._deep_merge(default_config, user_config)
                self._validate_config(merged_config, config_path.name)
                return merged_config
            except json.JSONDecodeError as e:
                self.logger.error(f"Invalid JSON in {config_path}: {e}")
                return self.default_configs.get(config_path.name, {})
            except Exception as e:
                self.logger.error(f"Error loading {config_path}: {e}")
                return self.default_configs.get(config_path.name, {})
        else:
            # Create default config file
            self.save_config(config_path, self.default_configs.get(config_path.name, {}))
            return self.default_configs.get(config_path.name, {})

    def _deep_merge(self, base: Dict, update: Dict) -> Dict:
        """Deep merge two dictionaries"""
        result = base.copy()
        for key, value in update.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _validate_config(self, config: Dict, config_name: str):
        """Validate configuration structure"""
        # Basic validation - can be extended
        if config_name == 'settings.json':
            required_keys = ['model_path', 'authentication_threshold']
            for key in required_keys:
                if key not in config:
                    self.logger.warning(f"Missing required key '{key}' in settings.json")

        elif config_name == 'privacy_config.json':
            if not isinstance(config.get('data_retention', {}).get('profile_data_days'), int):
                self.logger.warning("Invalid data_retention.profile_data_days value")

    def save_config(self, config_path: Path, config: Dict):
        """Save configuration to file"""
        try:
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            self.logger.info(f"Saved configuration to {config_path}")
        except Exception as e:
            self.logger.error(f"Error saving config to {config_path}: {e}")

    def update_config(self, config_name: str, updates: Dict):
        """Update a configuration with new values"""
        if config_name not in self.configs:
            self.logger.error(f"Configuration '{config_name}' not found")
            return

        self.configs[config_name] = self._deep_merge(self.configs[config_name], updates)
        config_path = self.config_dir / config_name
        self.save_config(config_path, self.configs[config_name])

    def get_config(self, config_name: str) -> Optional[Dict]:
        """Get a specific configuration"""
        return self.configs.get(config_name)

    def get_setting(self, config_name: str, key_path: str, default: Any = None) -> Any:
        """Get a specific setting using dot notation (e.g., 'authentication.threshold')"""
        config = self.get_config(config_name)
        if not config:
            return default

        keys = key_path.split('.')
        value = config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

    def create_user_config(self, user_id: str, base_config: str = "privacy_config.json") -> Path:
        """Create a user-specific configuration file"""
        base_config_data = self.get_config(base_config)
        if not base_config_data:
            return None

        user_config_path = self.config_dir / f"user_{user_id}_config.json"
        self.save_config(user_config_path, base_config_data)

        self.logger.info(f"Created user config for {user_id} at {user_config_path}")
        return user_config_path

    def validate_all_configs(self) -> List[str]:
        """Validate all configurations and return list of issues"""
        issues = []

        for config_name, config in self.configs.items():
            try:
                self._validate_config(config, config_name)
            except Exception as e:
                issues.append(f"Validation error in {config_name}: {e}")

        return issues

    def export_configs(self, export_path: str) -> bool:
        """Export all configurations to a single file"""
        try:
            export_data = {
                'export_timestamp': time.time(),
                'configs': self.configs
            }

            with open(export_path, 'w') as f:
                json.dump(export_data, f, indent=2)

            self.logger.info(f"Exported configurations to {export_path}")
            return True

        except Exception as e:
            self.logger.error(f"Export error: {e}")
            return False

    def import_configs(self, import_path: str) -> bool:
        """Import configurations from a file"""
        try:
            with open(import_path, 'r') as f:
                import_data = json.load(f)

            if 'configs' in import_data:
                self.configs = import_data['configs']
                self.save_all_configs()
                self.logger.info(f"Imported configurations from {import_path}")
                return True

        except Exception as e:
            self.logger.error(f"Import error: {e}")

        return False

    def save_all_configs(self):
        """Save all configurations to their respective files"""
        for config_name, config in self.configs.items():
            config_path = self.config_dir / config_name
            self.save_config(config_path, config)

    def get_config_summary(self) -> Dict:
        """Get a summary of all configurations"""
        return {
            'config_files': list(self.configs.keys()),
            'settings_count': len(self.configs.get('settings.json', {})),
            'training_params': len(self.configs.get('training_config.json', {})),
            'privacy_settings': len(self.configs.get('privacy_config.json', {})),
            'validation_issues': self.validate_all_configs()
        }


# Example usage
if __name__ == "__main__":
    # Create config manager
    config_manager = ConfigManager()

    # Get a specific setting
    threshold = config_manager.get_setting('settings.json', 'authentication.threshold')
    print(f"Authentication threshold: {threshold}")

    # Update a setting
    config_manager.update_config('settings.json', {
        'authentication_threshold': 0.8,
        'frame_skip': 1
    })

    # Get config summary
    summary = config_manager.get_config_summary()
    print("Config Summary:", summary)
