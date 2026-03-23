import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class Evaluator:
    def __init__(self, model: nn.Module, device: torch.device, class_names: List[str] = None):
        self.model = model
        self.device = device
        self.class_names = class_names or ["Class 0", "Class 1", "Class 2"]

    def evaluate(self, test_loader: DataLoader) -> Dict:
        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)

        metrics = self._compute_metrics(all_targets, all_predictions)
        report = classification_report(
            all_targets, all_predictions, target_names=self.class_names, output_dict=True
        )
        cm = confusion_matrix(all_targets, all_predictions)

        metrics["classification_report"] = report
        metrics["confusion_matrix"] = cm.tolist()

        logger.info("=" * 50)
        logger.info("Test Set Evaluation Results")
        logger.info("=" * 50)
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision (macro): {metrics['precision_macro']:.4f}")
        logger.info(f"Recall (macro): {metrics['recall_macro']:.4f}")
        logger.info(f"F1 Score (macro): {metrics['f1_macro']:.4f}")
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(all_targets, all_predictions, target_names=self.class_names))

        return metrics

    def _compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro"),
            "recall_macro": recall_score(y_true, y_pred, average="macro"),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
            "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        }
        return metrics

    def save_metrics(self, metrics: Dict, save_path: str) -> None:
        try:
            metrics_to_save = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
            metrics_to_save["confusion_matrix"] = metrics["confusion_matrix"]

            with open(save_path, "w") as f:
                json.dump(metrics_to_save, f, indent=2)
            logger.info(f"Metrics saved to {save_path}")
        except Exception as e:
            logger.error(f"Failed to save metrics: {e}")
            raise

    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, save_path: str) -> None:
        try:
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                confusion_matrix,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=self.class_names,
                yticklabels=self.class_names,
                cbar_kws={"label": "Count"},
            )
            plt.xlabel("Predicted Label", fontsize=12)
            plt.ylabel("True Label", fontsize=12)
            plt.title("Confusion Matrix", fontsize=14)
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info(f"Confusion matrix saved to {save_path}")
        except Exception as e:
            logger.error(f"Failed to plot confusion matrix: {e}")
            raise

    def evaluate_and_save(self, test_loader: DataLoader, run_dir: str, config: Dict) -> Dict:
        metrics = self.evaluate(test_loader)

        metrics_path = Path(run_dir) / config["paths"]["metrics_filename"]
        self.save_metrics(metrics, str(metrics_path))

        cm = np.array(metrics["confusion_matrix"])
        cm_path = Path(run_dir) / config["paths"]["confusion_matrix_filename"]
        self.plot_confusion_matrix(cm, str(cm_path))

        return metrics
