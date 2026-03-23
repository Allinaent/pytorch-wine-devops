"""
Neural network model definition for Wine Quality Classification.

This module defines a 3-layer neural network with:
- Input layer: 13 features
- Hidden layer 1: 32 units
- Hidden layer 2: 16 units
- Output layer: 3 classes
"""

import logging
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

import yaml

logger = logging.getLogger(__name__)


class WineClassifier(nn.Module):
    """
    A 3-layer neural network classifier for wine quality prediction.
    
    Architecture:
        Input -> Linear -> Activation -> Dropout ->
        Linear -> Activation -> Dropout ->
        Linear -> Output
    """
    
    def __init__(
        self,
        input_dim: int = 13,
        hidden_dim1: int = 32,
        hidden_dim2: int = 16,
        output_dim: int = 3,
        activation: str = "relu",
        dropout_rate: float = 0.2,
    ):
        """
        Initialize the WineClassifier model.
        
        Args:
            input_dim: Number of input features
            hidden_dim1: Number of units in first hidden layer
            hidden_dim2: Number of units in second hidden layer
            output_dim: Number of output classes
            activation: Activation function ('relu', 'leaky_relu', 'elu')
            dropout_rate: Dropout probability for regularization
        """
        super(WineClassifier, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.output_dim = output_dim
        self.activation_name = activation
        self.dropout_rate = dropout_rate
        
        # Define activation function
        if activation.lower() == "relu":
            self.activation = nn.ReLU()
        elif activation.lower() == "leaky_relu":
            self.activation = nn.LeakyReLU()
        elif activation.lower() == "elu":
            self.activation = nn.ELU()
        else:
            logger.warning(f"Unknown activation {activation}, using ReLU")
            self.activation = nn.ReLU()
        
        # Define layers
        self.layer1 = nn.Linear(input_dim, hidden_dim1)
        self.layer2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.layer3 = nn.Linear(hidden_dim2, output_dim)
        
        # Regularization
        self.dropout = nn.Dropout(dropout_rate)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Model initialized with architecture: {input_dim} -> {hidden_dim1} -> {hidden_dim2} -> {output_dim}")
        logger.info(f"Activation: {activation}, Dropout rate: {dropout_rate}")
    
    def _init_weights(self):
        """Initialize weights using He initialization for ReLU-like activations."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity=self.activation_name.lower())
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            Output logits of shape (batch_size, output_dim)
        """
        # Layer 1
        x = self.layer1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.layer2(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Layer 3 (output)
        x = self.layer3(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions (return class labels).
        
        Args:
            x: Input tensor
        
        Returns:
            Predicted class labels
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions (return probabilities).
        
        Args:
            x: Input tensor
        
        Returns:
            Class probabilities
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)


def create_model_from_config(config_path: str = "config.yaml") -> WineClassifier:
    """
    Create a model instance from a configuration file.
    
    Args:
        config_path: Path to the YAML configuration file
    
    Returns:
        Initialized WineClassifier model
    """
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        
        model_config = config["model"]
        
        model = WineClassifier(
            input_dim=model_config.get("input_dim", 13),
            hidden_dim1=model_config.get("hidden_dim1", 32),
            hidden_dim2=model_config.get("hidden_dim2", 16),
            output_dim=model_config.get("output_dim", 3),
            activation=model_config.get("activation", "relu"),
            dropout_rate=model_config.get("dropout_rate", 0.2),
        )
        
        return model
    
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {config_path}")
        raise
    except Exception as e:
        logger.error(f"Error creating model from config: {str(e)}")
        raise