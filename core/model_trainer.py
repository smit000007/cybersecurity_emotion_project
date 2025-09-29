import os
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from typing import Dict, List, Tuple, Optional
import time
import logging
from pathlib import Path

# Optional imports with fallbacks
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
    from torch.utils.data import DataLoader, random_split
    from torchvision.datasets import ImageFolder
    import torchvision.transforms as transforms
    from torchvision import models
    from torchvision.models import EfficientNet_B0_Weights
    from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
    import seaborn as sns
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch and related libraries not available. Model training will be disabled.")


# --- Advanced Augmentation Functions ---
if TORCH_AVAILABLE:
    def mixup_data(x, y, alpha=1.0, use_cuda=True):
        '''Returns mixed inputs, pairs of targets, and lambda'''
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        if use_cuda:
            index = torch.randperm(batch_size).cuda()
        else:
            index = torch.randperm(batch_size)

        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam


    def mixup_criterion(criterion, pred, y_a, y_b, lam):
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


    def rand_bbox(size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2
else:
    def mixup_data(x, y, alpha=1.0, use_cuda=True):
        return x, y, y, 1.0

    def mixup_criterion(criterion, pred, y_a, y_b, lam):
        return criterion(pred, y_a)

    def rand_bbox(size, lam):
        return 0, 0, size[2], size[3]


# --- Model Definition ---
if TORCH_AVAILABLE:
    class EmotionNet(nn.Module):
        def __init__(self, num_classes=8, dropout_rate=0.5):
            super().__init__()
            self.net = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

            # Replace the classifier with a new one for our number of classes
            in_features = self.net.classifier[1].in_features
            self.net.classifier[1] = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(in_features, num_classes)
            )

        def forward(self, x):
            return self.net(x)
else:
    # Dummy class for when torch is not available
    class EmotionNet:
        def __init__(self, num_classes=8, dropout_rate=0.5):
            self.num_classes = num_classes

        def forward(self, x):
            return None


class ModelTrainer:
    def __init__(self, config_path: str = "config/training_config.json"):
        self.config = self._load_config(config_path)
        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.logger = self._setup_logging()

            # Set random seeds for reproducibility
            torch.manual_seed(self.config.get("random_seed", 42))
            np.random.seed(self.config.get("random_seed", 42))
        else:
            self.device = None
            self.logger = logging.getLogger("ModelTrainer")

    def _load_config(self, config_path: str) -> Dict:
        """Load training configuration"""
        default_config = {
            "batch_size": 64,
            "epochs": 30,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "patience": 5,
            "model_path": "saved_models/emotion_model.pth",
            "data_path": "d:/project/archive/archive (3)",
            "random_seed": 42,
            "cutmix_prob": 0.5,
            "mixup_prob": 0.5,
            "beta": 1.0,
            "dropout_rate": 0.5,
            "validation_split": 0.2,
            "num_workers": 4,
            "scheduler": "cosine",
            "warmup_epochs": 5
        }

        try:
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        except FileNotFoundError:
            self.logger.warning(f"Config file not found at {config_path}. Using defaults.")

        return default_config

    def _setup_logging(self):
        """Setup logging for training process"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)

    def get_transforms(self):
        """Get data augmentation transforms"""
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
        ])

        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        return train_transform, val_transform

    def prepare_datasets(self):
        """Prepare training and validation datasets"""
        train_transform, val_transform = self.get_transforms()

        root_dir = Path(self.config["data_path"])
        train_dir = root_dir / "Train"
        test_dir = root_dir / "Test"

        if not train_dir.exists() or not test_dir.exists():
            raise FileNotFoundError(f"Train or Test directories not found in {root_dir}")

        # Load datasets
        full_train_dataset = ImageFolder(root=str(train_dir), transform=train_transform)

        # Split training data for validation
        val_size = int(len(full_train_dataset) * self.config["validation_split"])
        train_size = len(full_train_dataset) - val_size

        train_dataset, val_dataset = random_split(
            full_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.config["random_seed"])
        )

        # Use test directory for additional validation
        test_dataset = ImageFolder(root=str(test_dir), transform=val_transform)

        # Save class mapping
        class_to_idx = full_train_dataset.class_to_idx
        os.makedirs('saved_models', exist_ok=True)
        torch.save(class_to_idx, 'saved_models/class_to_idx.pth')

        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)} + {len(test_dataset)}")
        self.logger.info(f"Classes: {list(class_to_idx.keys())}")

        return train_dataset, val_dataset, test_dataset, class_to_idx

    def create_dataloaders(self, train_dataset, val_dataset, test_dataset):
        """Create data loaders with performance optimizations"""
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            num_workers=self.config["num_workers"],
            pin_memory=True,
            persistent_workers=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=self.config["num_workers"],
            pin_memory=True,
            persistent_workers=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=self.config["num_workers"],
            pin_memory=True,
            persistent_workers=True
        )

        return train_loader, val_loader, test_loader

    def train_epoch(self, model, train_loader, optimizer, criterion, epoch):
        """Train for one epoch with advanced augmentations"""
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['epochs']} [Train]")
        for images, labels in train_pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            optimizer.zero_grad()

            # Apply advanced augmentations
            r = np.random.rand(1)
            if self.config["beta"] > 0 and r < self.config["cutmix_prob"]:
                # CutMix augmentation
                lam = np.random.beta(self.config["beta"], self.config["beta"])
                rand_index = torch.randperm(images.size()[0]).to(self.device)
                target_a = labels
                target_b = labels[rand_index]
                bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
                images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size()[-1] * images.size()[-2]))

                outputs = model(images)
                loss = criterion(outputs, target_a) * lam + criterion(outputs, target_b) * (1. - lam)
            elif self.config["beta"] > 0 and r < (self.config["cutmix_prob"] + self.config["mixup_prob"]):
                # MixUp augmentation
                images, targets_a, targets_b, lam = mixup_data(images, labels, self.config["beta"], True)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                # Standard training
                outputs = model(images)
                loss = criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{((predicted == labels).sum().item()/labels.size(0))*100:.2f}%'
            })

        return running_loss / total_samples, correct_predictions / total_samples

    def validate(self, model, val_loader, criterion):
        """Validate the model"""
        model.eval()
        val_running_loss = 0.0
        val_correct_predictions = 0
        val_total_samples = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc="Validation")
            for images, labels in val_pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total_samples += labels.size(0)
                val_correct_predictions += (predicted == labels).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                val_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{((predicted == labels).sum().item()/labels.size(0))*100:.2f}%'
                })

        val_loss = val_running_loss / val_total_samples
        val_accuracy = val_correct_predictions / val_total_samples

        # Calculate additional metrics
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')

        return val_loss, val_accuracy, precision, recall, f1

    def plot_training_history(self, history):
        """Plot training history"""
        epochs = range(1, len(history['train_loss']) + 1)

        plt.figure(figsize=(15, 5))

        # Loss plot
        plt.subplot(1, 3, 1)
        plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
        plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()

        # Accuracy plot
        plt.subplot(1, 3, 2)
        plt.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
        plt.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()

        # F1 Score plot
        plt.subplot(1, 3, 3)
        plt.plot(epochs, history['val_f1'], 'g-', label='Validation F1 Score')
        plt.title('Validation F1 Score')
        plt.xlabel('Epochs')
        plt.ylabel('F1 Score')
        plt.legend()

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def train(self):
        """Main training function"""
        start_time = time.time()

        # Prepare datasets and loaders
        train_dataset, val_dataset, test_dataset, class_to_idx = self.prepare_datasets()
        train_loader, val_loader, test_loader = self.create_dataloaders(train_dataset, val_dataset, test_dataset)

        # Calculate class weights for imbalanced dataset
        targets = [train_dataset[i][1] for i in range(len(train_dataset))]
        class_counts = np.bincount(targets)
        class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
        class_weights = class_weights / class_weights.sum() * len(class_counts)
        class_weights = class_weights.to(self.device)

        # Initialize model, optimizer, and loss function
        num_classes = len(class_to_idx)
        model = EmotionNet(num_classes=num_classes, dropout_rate=self.config["dropout_rate"]).to(self.device)

        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"]
        )

        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Setup scheduler
        if self.config["scheduler"] == "cosine":
            scheduler = CosineAnnealingLR(optimizer, T_max=self.config["epochs"])
        else:
            scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=self.config["patience"])

        # Training history
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'val_f1': []
        }

        best_val_accuracy = 0.0

        # Training loop
        for epoch in range(self.config["epochs"]):
            # Training
            train_loss, train_acc = self.train_epoch(model, train_loader, optimizer, criterion, epoch)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)

            # Validation
            val_loss, val_acc, precision, recall, f1 = self.validate(model, val_loader, criterion)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(f1)

            # Step scheduler
            if isinstance(scheduler, CosineAnnealingLR):
                scheduler.step()
            else:
                scheduler.step(val_acc)

            self.logger.info(f"Epoch {epoch+1}/{self.config['epochs']} - "
                           f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                           f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {f1:.4f}")

            # Save best model
            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_accuracy': val_acc,
                    'config': self.config
                }, self.config["model_path"])
                self.logger.info(f"New best model saved with validation accuracy: {val_acc:.4f}")

        # Final test evaluation
        self.logger.info("Evaluating on test set...")
        model.load_state_dict(torch.load(self.config["model_path"])['model_state_dict'])
        test_loss, test_acc, test_precision, test_recall, test_f1 = self.validate(model, test_loader, criterion)

        self.logger.info(f"Test Results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}, "
                        f"Precision: {test_precision:.4f}, Recall: {test_recall:.4f}, F1: {test_f1:.4f}")

        # Plot training history
        self.plot_training_history(history)

        training_time = time.time() - start_time
        self.logger.info(f"Training completed in {training_time:.2f} seconds")

        return history, test_acc


def main():
    trainer = ModelTrainer()
    history, test_accuracy = trainer.train()

    print(f"\nTraining completed! Final test accuracy: {test_accuracy:.4f}")
    print(f"Training history saved to training_history.png")
    print(f"Best model saved to {trainer.config['model_path']}")


if __name__ == '__main__':
    main()
