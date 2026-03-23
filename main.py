import logging
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml

from data_loader import DataLoaderModule
from evaluate import Evaluator
from model import WineClassifier
from trainer import Trainer

logger = logging.getLogger(__name__)


def setup_logging(config: Dict) -> None:
    log_config = config.get("logging", {})
    log_level = log_config.get("level", "INFO")
    log_format = log_config.get(
        "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logging.basicConfig(
        level=getattr(logging, log_level),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to: {seed}")


def load_config(config_path: str) -> Dict:
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        raise


def create_run_directory(config: Dict) -> str:
    runs_dir = config["paths"]["runs_dir"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(runs_dir) / timestamp

    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Run directory created: {run_dir}")

        config_copy_path = run_dir / config["paths"]["config_filename"]
        shutil.copy("config.yaml", config_copy_path)
        logger.info(f"Config copied to {config_copy_path}")

        return str(run_dir)
    except Exception as e:
        logger.error(f"Failed to create run directory: {e}")
        raise


def main():
    config_path = "config.yaml"
    config = load_config(config_path)

    setup_logging(config)

    logger.info("=" * 60)
    logger.info("Wine Quality Classification - MLOps Pipeline")
    logger.info("=" * 60)

    seed = config["data"]["random_seed"]
    set_random_seed(seed)

    run_dir = create_run_directory(config)

    logger.info("Step 1: Loading and preprocessing data...")
    data_loader = DataLoaderModule(config)
    train_loader, val_loader, test_loader, input_dim = data_loader.load_and_preprocess(run_dir)

    logger.info("Step 2: Initializing model...")
    model = WineClassifier(config)
    model_info = model.get_model_info()
    logger.info(f"Model architecture: {model_info['architecture']}")
    logger.info(f"Total parameters: {model_info['total_params']:,}")
    logger.info(f"Trainable parameters: {model_info['trainable_params']:,}")

    logger.info("Step 3: Setting up trainer...")
    trainer = Trainer(model, config, run_dir)

    logger.info("Step 4: Starting training...")
    training_metrics = trainer.train(train_loader, val_loader)
    logger.info(f"Training completed in {training_metrics['total_epochs']} epochs")
    logger.info(f"Best validation loss: {training_metrics['best_val_loss']:.4f}")

    logger.info("Step 5: Evaluating on test set...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = ["Class 0 (Cultivar 1)", "Class 1 (Cultivar 2)", "Class 2 (Cultivar 3)"]
    evaluator = Evaluator(model, device, class_names)
    test_metrics = evaluator.evaluate_and_save(test_loader, run_dir, config)

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info(f"All artifacts saved to: {run_dir}")
    logger.info("=" * 60)

    return {
        "run_dir": run_dir,
        "training_metrics": training_metrics,
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    try:
        results = main()
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        raise
