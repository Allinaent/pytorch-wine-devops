import logging
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class WineClassifier(nn.Module):
    def __init__(self, config: Dict):
        super(WineClassifier, self).__init__()

        model_config = config["model"]
        self.input_dim = model_config["input_dim"]
        self.hidden_dim_1 = model_config["hidden_dim_1"]
        self.hidden_dim_2 = model_config["hidden_dim_2"]
        self.output_dim = model_config["output_dim"]
        self.dropout_rate = model_config.get("dropout_rate", 0.0)
        activation_name = model_config.get("activation", "relu").lower()

        self.activation = self._get_activation(activation_name)

        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim_1)
        self.bn1 = nn.BatchNorm1d(self.hidden_dim_1)
        self.fc2 = nn.Linear(self.hidden_dim_1, self.hidden_dim_2)
        self.bn2 = nn.BatchNorm1d(self.hidden_dim_2)
        self.fc3 = nn.Linear(self.hidden_dim_2, self.output_dim)
        self.dropout = nn.Dropout(self.dropout_rate)

        self._initialize_weights()
        logger.info(f"WineClassifier initialized: {self.input_dim} -> {self.hidden_dim_1} -> {self.hidden_dim_2} -> {self.output_dim}")
        logger.info(f"Activation: {activation_name}, Dropout: {self.dropout_rate}")

    def _get_activation(self, name: str) -> nn.Module:
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.01),
            "elu": nn.ELU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        if name not in activations:
            logger.warning(f"Unknown activation '{name}', using ReLU instead")
            return nn.ReLU()
        return activations[name]

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc3(x)
        return x

    def get_model_info(self) -> Dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "architecture": f"{self.input_dim} -> {self.hidden_dim_1} -> {self.hidden_dim_2} -> {self.output_dim}",
        }
