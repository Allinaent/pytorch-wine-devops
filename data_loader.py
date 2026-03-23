"""
Data loading and preprocessing module for Wine Quality Classification.

This module handles:
1. Loading the wine dataset from sklearn
2. Data versioning via hash verification
3. Data splitting into train/val/test
4. Feature scaling
"""

import hashlib
import logging
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import yaml

logger = logging.getLogger(__name__)


def compute_data_hash(X: np.ndarray, y: np.ndarray) -> str:
    """
    Compute a hash of the raw data for versioning and reproducibility.
    
    Args:
        X: Feature matrix
        y: Target vector
    
    Returns:
        Hash string representing the data signature
    """
    data_concat = np.concatenate([X, y.reshape(-1, 1)], axis=1)
    return hashlib.md5(data_concat.tobytes()).hexdigest()


def load_and_split_data(
    config_path: str = "config.yaml",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, str],
]:
    """
    Load wine dataset, compute hash, split into train/val/test, and scale features.
    
    Args:
        config_path: Path to the configuration file
    
    Returns:
        Tuple containing:
        X_train, X_val, X_test, y_train, y_val, y_test, and data_info dict
    """
    try:
        # Load configuration
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        
        data_config = config["data"]
        
        # Load the wine dataset
        logger.info("Loading wine dataset from sklearn...")
        wine_data = load_wine()
        X = wine_data.data
        y = wine_data.target
        
        # Compute and log data hash for reproducibility
        data_hash = compute_data_hash(X, y)
        logger.info(f"Raw data hash (for reproducibility): {data_hash}")
        
        # Store data information
        data_info = {
            "hash": data_hash,
            "feature_names": wine_data.feature_names,
            "target_names": wine_data.target_names.tolist(),
            "num_samples": X.shape[0],
            "num_features": X.shape[1],
            "num_classes": len(np.unique(y)),
        }
        
        logger.info(f"Dataset loaded: {data_info['num_samples']} samples, {data_info['num_features']} features, {data_info['num_classes']} classes")
        
        # Split data into train, validation, and test sets
        logger.info(f"Splitting data with train: {data_config['train_size']}, val: {data_config['val_size']}, test: {data_config['test_size']}")
        
        # First split: train + validation and test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=data_config["test_size"],
            random_state=data_config["random_state"],
            stratify=y
        )
        
        # Second split: train and validation
        val_relative = data_config["val_size"] / (data_config["train_size"] + data_config["val_size"])
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_relative,
            random_state=data_config["random_state"],
            stratify=y_train_val
        )
        
        logger.info(f"Train set: {X_train.shape[0]} samples")
        logger.info(f"Validation set: {X_val.shape[0]} samples")
        logger.info(f"Test set: {X_test.shape[0]} samples")
        
        # Feature scaling
        logger.info("Applying standard scaling...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        logger.info("Data preprocessing completed successfully!")
        
        return (
            X_train_scaled, X_val_scaled, X_test_scaled,
            y_train, y_val, y_test,
            data_info
        )
        
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {config_path}")
        raise
    except Exception as e:
        logger.error(f"Error during data loading and preprocessing: {str(e)}")
        raise