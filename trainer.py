"""
Training module for Wine Quality Classification.

This module contains:
1. Trainer class with training loop
2. Validation logic
3. Early stopping
4. Learning rate scheduling
5. Loss curve visualization
"""

import logging
import os
import time
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import yaml

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early stopping utility to prevent overfitting."""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = "min",
        verbose: bool = True,
    ):
        """
        Args:
            patience: Number of epochs to wait after last time validation loss improved
            min_delta: Minimum change in the monitored quantity to qualify as improvement
            mode: 'min' (loss) or 'max' (accuracy)
            verbose: If True, prints early stopping messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == "min":
            self.best_score = np.inf
        else:
            self.best_score = -np.inf
    
    def __call__(self, score: float) -> bool:
        """
        Check if early stopping condition is met.
        
        Args:
            score: Current score (loss or accuracy)
        
        Returns:
            True if early stopping should be triggered
        """
        if self.mode == "min":
            improve_condition = score < self.best_score - self.min_delta
        else:
            improve_condition = score > self.best_score + self.min_delta
        
        if improve_condition:
            self.best_score = score
            self.counter = 0
            if self.verbose:
                logger.info(f"EarlyStopping: New best score: {score:.6f}")
            return False
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"EarlyStopping: Counter {self.counter} of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


class Trainer:
    """
    Trainer class for training and validating the wine classifier."""
    
    def __init__(
        self,
        model: nn.Module,
        config_path: str = "config.yaml",
        device: Optional[str] = None,
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The neural network model
            config_path: Path to configuration file
            device: Device to use for training ('cpu'cuda' if available, else 'cpu')
        """
        self.model = model
        self.config_path = config_path
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        self.model.to(self.device)
        
        # Load configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.training_config = self.config["training"]
        self.es_config = self.config["early_stopping"]
        self.exp_config = self.config["experiment"]
        
        # Initialize training components
        self._init_optimizer()
        self._init_criterion()
        self._init_lr_scheduler()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.best_model_state = None
        
        # Early stopping
        self.early_stopping = None
        if self.es_config["enabled"]:
            self.early_stopping = EarlyStopping(
                patience=self.es_config["patience"],
                min_delta=self.es_config["min_delta"],
                mode=self.es_config["mode"],
            )
    
    def _init_optimizer(self):
        """Initialize optimizer based on config."""
        optimizer_name = self.training_config["optimizer"].lower()
        lr = self.training_config["learning_rate"]
        
        if optimizer_name == "adam":
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        elif optimizer_name == "sgd":
            self.optimizer = optim.SGD(
                self.model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)
        elif optimizer_name == "rmsprop":
            self.optimizer = optim.RMSprop(self.model.parameters(), lr=lr, weight_decay=1e-5)
        else:
            logger.warning(f"Unknown optimizer {optimizer_name}, using Adam")
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        
        logger.info(f"Optimizer: {optimizer_name} with learning rate: {lr}")
    
    def _init_criterion(self):
        """Initialize loss function based on config."""
        loss_name = self.training_config["loss_function"].lower()
        
        if loss_name == "cross_entropy":
            self.criterion = nn.CrossEntropyLoss()
        else:
            logger.warning(f"Unknown loss function {loss_name}, using CrossEntropyLoss")
            self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Loss function: {loss_name}")
    
    def _init_lr_scheduler(self):
        """Initialize learning rate scheduler if enabled."""
        self.lr_scheduler = None
        if self.training_config["lr_scheduler"]["enabled"]:
            scheduler_config = self.training_config["lr_scheduler"]
            self.lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=float(scheduler_config["factor"]),
                patience=int(scheduler_config["patience"]),
                min_lr=float(scheduler_config["min_lr"]),
                verbose=True,
            )
            logger.info("Learning rate scheduler enabled")
    
    def _create_data_loaders(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create PyTorch DataLoaders for training and validation.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
        
        Returns:
            Tuple of (train_loader, val_loader)
        """
        batch_size = self.training_config["batch_size"]
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: DataLoader for training data
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: DataLoader for validation data
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(val_loader.dataset)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        save_dir: Optional[str] = None,
    ) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs with early stopping.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            save_dir: Directory to save best model
        
        Returns:
            Dictionary containing training history
        """
        logger.info("Starting training...")
        start_time = time.time()
        
        train_loader, val_loader = self._create_data_loaders(
            X_train, y_train, X_val, y_val
        )
        
        epochs = self.training_config["epochs"]
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Train and validate
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate_epoch(val_loader)
            
            # Update history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Print progress
            epoch_time = time.time() - epoch_start
            logger.info(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Train Acc: {train_acc:.4f} - "
                f"Val Loss: {val_loss:.4f} - "
                f"Val Acc: {val_acc:.4f} - "
                f"Time: {epoch_time:.2f}s"
            )
            
            # Update learning rate scheduler
            if self.lr_scheduler is not None:
                self.lr_scheduler.step(val_loss)
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                
                if save_dir and self.exp_config["save_best_model"]:
                    self.save_model(os.path.join(save_dir, "model_best.pth"))
                    logger.info(f"New best model saved with val_loss: {val_loss:.4f}")
            
            # Check early stopping
            if self.early_stopping is not None:
                if self.es_config["mode"] == "min":
                    early_stop = self.early_stopping(val_loss)
                else:
                    early_stop = self.early_stopping(val_acc)
                
                if early_stop:
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    break
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s")
        logger.info(
            f"Best validation - Loss: {self.best_val_loss:.4f}, "
            f"Accuracy: {self.best_val_acc:.4f}"
        )
        
        # Load best model state
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "train_accuracies": self.train_accuracies,
            "val_accuracies": self.val_accuracies,
        }
    
    def save_model(self, path: str):
        """Save the model state dict to a file."""
        try:
            torch.save(self.model.state_dict(), path)
            logger.info(f"Model saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save model: {str(e)}")
            raise
    
    def load_model(self, path: str):
        """Load model state dict from a file."""
        try:
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def plot_loss_curves(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot training and validation loss curves.
        
        Args:
            save_path: Optional path to save the plot
        
        Returns:
            Matplotlib figure object
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(self.train_losses, label="Train Loss")
        ax1.plot(self.val_losses, label="Val Loss")
        ax1.set_title("Training and Validation Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label="Train Accuracy")
        ax2.plot(self.val_accuracies, label="Val Accuracy")
        ax2.set_title("Training and Validation Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                logger.info(f"Loss curves saved to {save_path}")
            except Exception as e:
                logger.error(f"Failed to save loss curves: {str(e)}")
        
        return fig