import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, monitor: str = "val_loss"):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        if self.monitor == "val_loss":
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.best_epoch = epoch
                self.counter = 0
                logger.info(f"New best {self.monitor}: {score:.4f} at epoch {epoch}")
                return False
            else:
                self.counter += 1
                logger.debug(f"No improvement. Patience: {self.counter}/{self.patience}")
                if self.counter >= self.patience:
                    self.early_stop = True
                    logger.warning(f"Early stopping triggered at epoch {epoch}")
                    logger.warning(f"Best {self.monitor}: {self.best_score:.4f} at epoch {self.best_epoch}")
                    return True
        else:
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.best_epoch = epoch
                self.counter = 0
                logger.info(f"New best {self.monitor}: {score:.4f} at epoch {epoch}")
                return False
            else:
                self.counter += 1
                logger.debug(f"No improvement. Patience: {self.counter}/{self.patience}")
                if self.counter >= self.patience:
                    self.early_stop = True
                    logger.warning(f"Early stopping triggered at epoch {epoch}")
                    return True
        return False


class Trainer:
    def __init__(self, model: nn.Module, config: Dict, run_dir: str):
        self.model = model
        self.config = config
        self.run_dir = run_dir
        self.training_config = config["training"]
        self.early_stopping_config = config["early_stopping"]
        self.scheduler_config = config["scheduler"]
        self.paths_config = config["paths"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler()
        self.early_stopping = EarlyStopping(
            patience=self.early_stopping_config["patience"],
            min_delta=self.early_stopping_config["min_delta"],
            monitor=self.early_stopping_config["monitor"],
        )

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_loss = float("inf")
        self.best_model_state: Optional[Dict] = None

    def _get_optimizer(self):
        optimizer_name = self.training_config.get("optimizer", "adam").lower()
        lr = self.training_config["learning_rate"]
        weight_decay = self.training_config.get("weight_decay", 0.0)

        optimizers = {
            "adam": Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay),
            "sgd": SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9),
            "adamw": AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay),
        }

        if optimizer_name not in optimizers:
            logger.warning(f"Unknown optimizer '{optimizer_name}', using Adam")
            return optimizers["adam"]

        logger.info(f"Using optimizer: {optimizer_name}")
        return optimizers[optimizer_name]

    def _get_scheduler(self):
        scheduler_type = self.scheduler_config.get("type", "ReduceLROnPlateau")
        if scheduler_type == "ReduceLROnPlateau":
            scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.scheduler_config.get("factor", 0.5),
                patience=self.scheduler_config.get("patience", 5),
                min_lr=self.scheduler_config.get("min_lr", 1e-5),
            )
            logger.info("Using ReduceLROnPlateau scheduler")
            return scheduler
        elif scheduler_type == "StepLR":
            scheduler = StepLR(
                self.optimizer,
                step_size=self.scheduler_config.get("step_size", 10),
                gamma=self.scheduler_config.get("gamma", 0.1),
            )
            logger.info("Using StepLR scheduler")
            return scheduler
        else:
            logger.warning(f"Unknown scheduler type '{scheduler_type}', using ReduceLROnPlateau")
            return None

    def _train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def _validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        epochs = self.training_config["epochs"]

        logger.info(f"Starting training for {epochs} epochs...")
        logger.info(f"Early stopping patience: {self.early_stopping.patience}")

        try:
            for epoch in range(1, epochs + 1):
                train_loss, train_acc = self._train_epoch(train_loader)
                val_loss, val_acc = self._validate(val_loader)

                self.train_losses.append(train_loss)
                self.val_losses.append(val_loss)
                self.val_accuracies.append(val_acc)

                current_lr = self.optimizer.param_groups[0]["lr"]

                logger.info(
                    f"Epoch [{epoch}/{epochs}] "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc:.2f}% | "
                    f"LR: {current_lr:.6f}"
                )

                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()

                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                    self.best_model_state = self.model.state_dict().copy()
                    logger.info(f"New best model saved with val_loss: {val_loss:.4f}")

                if self.early_stopping(val_loss, epoch):
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break

            if self.best_model_state is not None:
                self.model.load_state_dict(self.best_model_state)
                self._save_model()

            self._save_loss_curve()

            final_metrics = {
                "best_val_loss": self.best_val_loss,
                "final_train_loss": self.train_losses[-1],
                "final_val_loss": self.val_losses[-1],
                "final_val_accuracy": self.val_accuracies[-1],
                "total_epochs": len(self.train_losses),
            }
            logger.info(f"Training completed. Best val_loss: {self.best_val_loss:.4f}")
            return final_metrics

        except KeyboardInterrupt:
            logger.warning("Training interrupted by user")
            if self.best_model_state is not None:
                logger.info("Loading best model before interruption")
                self.model.load_state_dict(self.best_model_state)
                self._save_model()
            raise
        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise

    def _save_model(self):
        try:
            model_path = Path(self.run_dir) / self.paths_config["model_filename"]
            torch.save(self.model.state_dict(), model_path)
            logger.info(f"Model saved to {model_path}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            raise

    def _save_loss_curve(self):
        try:
            plt.figure(figsize=(10, 6))
            epochs = range(1, len(self.train_losses) + 1)
            plt.plot(epochs, self.train_losses, "b-", label="Train Loss", linewidth=2)
            plt.plot(epochs, self.val_losses, "r-", label="Val Loss", linewidth=2)
            plt.xlabel("Epoch", fontsize=12)
            plt.ylabel("Loss", fontsize=12)
            plt.title("Training and Validation Loss", fontsize=14)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            loss_curve_path = Path(self.run_dir) / self.paths_config["loss_curve_filename"]
            plt.savefig(loss_curve_path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info(f"Loss curve saved to {loss_curve_path}")
        except Exception as e:
            logger.error(f"Failed to save loss curve: {e}")
            raise

    def load_checkpoint(self, checkpoint_path: str) -> None:
        try:
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
            logger.info(f"Model loaded from {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            raise
