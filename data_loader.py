import hashlib
import json
import logging
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class DataLoaderModule:
    def __init__(self, config: Dict):
        self.config = config
        self.data_config = config["data"]
        self.random_seed = self.data_config["random_seed"]
        self.train_ratio = self.data_config["train_ratio"]
        self.val_ratio = self.data_config["val_ratio"]
        self.test_ratio = self.data_config["test_ratio"]
        self.scaler = StandardScaler()
        self.data_hash = None

    def _compute_data_hash(self, data: np.ndarray) -> str:
        data_bytes = data.tobytes()
        hash_obj = hashlib.sha256(data_bytes)
        return hash_obj.hexdigest()

    def _save_data_hash(self, save_path: str) -> None:
        hash_info = {
            "data_hash": self.data_hash,
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
            "random_seed": self.random_seed,
        }
        try:
            with open(save_path, "w") as f:
                json.dump(hash_info, f, indent=2)
            logger.info(f"Data hash saved to {save_path}")
        except Exception as e:
            logger.error(f"Failed to save data hash: {e}")
            raise

    def load_and_preprocess(self, run_dir: str) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
        try:
            logger.info("Loading wine dataset from sklearn...")
            wine_data = load_wine()
            X, y = wine_data.data, wine_data.target
            feature_names = wine_data.feature_names

            self.data_hash = self._compute_data_hash(X)
            logger.info(f"Data hash (SHA256): {self.data_hash}")

            hash_path = f"{run_dir}/data_hash.json"
            self._save_data_hash(hash_path)

            logger.info(f"Dataset shape: {X.shape}, Number of classes: {y.shape}")
            logger.info(f"Feature names: {feature_names}")

            X_train_val, X_test, y_train_val, y_test = train_test_split(
                X, y, test_size=self.test_ratio, random_state=self.random_seed, stratify=y
            )

            val_ratio_adjusted = self.val_ratio / (self.train_ratio + self.val_ratio)
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val,
                y_train_val,
                test_size=val_ratio_adjusted,
                random_state=self.random_seed,
                stratify=y_train_val,
            )

            logger.info(f"Train set size: {len(X_train)}")
            logger.info(f"Validation set size: {len(X_val)}")
            logger.info(f"Test set size: {len(X_test)}")

            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)

            X_train_tensor = torch.FloatTensor(X_train_scaled)
            y_train_tensor = torch.LongTensor(y_train)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            y_val_tensor = torch.LongTensor(y_val)
            X_test_tensor = torch.FloatTensor(X_test_scaled)
            y_test_tensor = torch.LongTensor(y_test)

            batch_size = self.config["training"]["batch_size"]

            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            input_dim = X.shape[1]

            logger.info("Data preprocessing completed successfully")
            return train_loader, val_loader, test_loader, input_dim

        except Exception as e:
            logger.error(f"Error during data loading and preprocessing: {e}")
            raise

    def get_scaler(self) -> StandardScaler:
        return self.scaler

    def get_data_hash(self) -> str:
        return self.data_hash
