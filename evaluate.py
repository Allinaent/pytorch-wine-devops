"""
Evaluation module for Wine Quality Classification.

This module contains:
1. Model evaluation metrics (accuracy, precision, recall, F1-score)
2. Confusion matrix visualization
3. Classification report generation
"""

import json
import logging
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def evaluate_model(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str = "cpu",
    batch_size: int = 32,
) -> Tuple[float, Dict, np.ndarray]:
    """
    Evaluate the model on test data.
    
    Args:
        model: Trained PyTorch model
        X_test: Test features
        y_test: Test labels
        device: Device to use for evaluation
        batch_size: Batch size for evaluation
    
    Returns:
        Tuple of (accuracy, metrics_dict, confusion_matrix)
    """
    logger.info("Starting model evaluation...")
    
    device = torch.device(device)
    model.to(device)
    model.eval()
    
    # Create DataLoader
    X_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_tensor = torch.tensor(y_test, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted"
    )
    
    metrics_dict = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }
    
    cm = confusion_matrix(all_labels, all_preds)
    
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    logger.info(f"Test Precision: {precision:.4f}")
    logger.info(f"Test Recall: {recall:.4f}")
    logger.info(f"Test F1-Score: {f1:.4f}")
    
    # Print classification report
    class_report = classification_report(all_labels, all_preds)
    logger.info("\nClassification Report:\n" + class_report)
    
    return accuracy, metrics_dict, cm


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str = None,
    title: str = "Confusion Matrix",
    figsize: Tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot confusion matrix using seaborn.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        save_path: Optional path to save the plot
        title: Plot title
        figsize: Figure size
    
    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    
    plt.tight_layout()
    
    if save_path:
        try:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Confusion matrix saved to {save_path}")
        except Exception as e:
            logger.error(f"Failed to save confusion matrix: {str(e)}")
    
    return fig


def save_metrics(metrics: Dict, save_path: str):
    """
    Save metrics to a JSON file.
    
    Args:
        metrics: Dictionary of metrics
        save_path: Path to save the JSON file
    """
    try:
        with open(save_path, "w") as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Metrics saved to {save_path}")
    except Exception as e:
        logger.error(f"Failed to save metrics: {str(e)}")
        raise


def load_metrics(load_path: str) -> Dict:
    """
    Load metrics from a JSON file.
    
    Args:
        load_path: Path to the JSON file
    
    Returns:
        Dictionary of metrics
    """
    try:
        with open(load_path, "r") as f:
            metrics = json.load(f)
        logger.info(f"Metrics loaded from {load_path}")
        return metrics
    except Exception as e:
        logger.error(f"Failed to load metrics: {str(e)}")
        raise