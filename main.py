"""
Main entry point for Wine Quality Classification MLOps Project.

This script orchestrates the entire workflow:
1. Configuration loading
2. Data loading and preprocessing
3. Model initialization
4. Training with early stopping
5. Model evaluation
6. Experiment tracking and artifact saving
"""

import datetime
import logging
import os
import shutil
import sys

import yaml
import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Import custom modules
from data_loader import load_and_split_data
from model import create_model_from_config
from trainer import Trainer
from evaluate import evaluate_model, plot_confusion_matrix, save_metrics


def create_experiment_dir(base_dir: str = "runs") -> str:
    """
    Create a timestamped experiment directory.
    
    Args:
        base_dir: Base directory for experiments
    
    Returns:
        Path to the created experiment directory
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, timestamp)
    
    try:
        os.makedirs(exp_dir, exist_ok=True)
        logger.info(f"Created experiment directory: {exp_dir}")
        return exp_dir
    except Exception as e:
        logger.error(f"Failed to create experiment directory: {str(e)}")
        raise


def copy_config(config_path: str, dest_dir: str):
    """
    Copy configuration file to experiment directory.
    
    Args:
        config_path: Path to source config file
        dest_dir: Destination directory
    """
    try:
        dest_path = os.path.join(dest_dir, "config.yaml")
        shutil.copy2(config_path, dest_path)
        logger.info(f"Configuration copied to {dest_path}")
    except Exception as e:
        logger.error(f"Failed to copy configuration: {str(e)}")
        raise


def main():
    """Main pipeline execution."""
    config_path = "config.yaml"
    
    try:
        # Step 1: Create experiment directory
        logger.info("=" * 60)
        logger.info("Starting Wine Quality Classification Pipeline")
        logger.info("=" * 60)
        
        exp_dir = create_experiment_dir()
        copy_config(config_path, exp_dir)
        
        # Step 2: Load and preprocess data
        logger.info("\n" + "=" * 60)
        logger.info("Step 1: Loading and Preprocessing Data")
        logger.info("=" * 60)
        
        (
            X_train, X_val, X_test,
            y_train, y_val, y_test,
            data_info
        ) = load_and_split_data(config_path)
        
        # Save data info
        data_info_path = os.path.join(exp_dir, "data_info.yaml")
        with open(data_info_path, "w") as f:
            yaml.dump(data_info, f, default_flow_style=False)
        
        # Step 3: Create model
        logger.info("\n" + "=" * 60)
        logger.info("Step 2: Creating Model")
        logger.info("=" * 60)
        
        model = create_model_from_config(config_path)
        
        # Step 4: Train model
        logger.info("\n" + "=" * 60)
        logger.info("Step 3: Training Model")
        logger.info("=" * 60)
        
        trainer = Trainer(model, config_path)
        history = trainer.train(
            X_train, y_train,
            X_val, y_val,
            save_dir=exp_dir
        )
        
        # Step 5: Save training curves
        logger.info("\n" + "=" * 60)
        logger.info("Step 4: Saving Training Curves")
        logger.info("=" * 60)
        
        loss_curve_path = os.path.join(exp_dir, "loss_curve.png")
        trainer.plot_loss_curves(save_path=loss_curve_path)
        
        # Step 6: Evaluate model
        logger.info("\n" + "=" * 60)
        logger.info("Step 5: Evaluating Model")
        logger.info("=" * 60)
        
        accuracy, metrics, cm = evaluate_model(
            model, X_test, y_test,
            device=str(trainer.device)
        )
        
        # Step 7: Save evaluation results
        logger.info("\n" + "=" * 60)
        logger.info("Step 6: Saving Evaluation Results")
        logger.info("=" * 60)
        
        # Save metrics
        metrics_path = os.path.join(exp_dir, "metrics.json")
        save_metrics(metrics, metrics_path)
        
        # Save confusion matrix
        cm_path = os.path.join(exp_dir, "confusion_matrix.png")
        class_names = data_info["target_names"]
        plot_confusion_matrix(cm, class_names, save_path=cm_path)
        
        # Save final model
        final_model_path = os.path.join(exp_dir, "model_final.pth")
        trainer.save_model(final_model_path)
        
        # Save training history
        history_path = os.path.join(exp_dir, "training_history.yaml")
        with open(history_path, "w") as f:
            yaml.dump({k: [float(x) for x in v] for k, v in history.items()}, f)
        
        logger.info("\n" + "=" * 60)
        logger.info("Pipeline Completed Successfully!")
        logger.info(f"Results saved to: {exp_dir}")
        logger.info(f"Final Test Accuracy: {accuracy:.4f}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()