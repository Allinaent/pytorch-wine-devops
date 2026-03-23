"""
模型定义模块
三层神经网络：13 -> 32 -> 16 -> 3
支持可配置的激活函数和 Dropout 正则化
"""

import logging
from typing import Dict, Any

import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class WineClassifier(nn.Module):
    """
    葡萄酒品质分类神经网络模型
    
    架构: 输入层(13) -> 隐藏层1(32) -> 隐藏层2(16) -> 输出层(3)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化模型
        
        Args:
            config: 模型配置字典，包含:
                - input_dim: 输入特征维度
                - hidden_dim1: 第一个隐藏层维度
                - hidden_dim2: 第二个隐藏层维度
                - output_dim: 输出类别数
                - activation: 激活函数类型
                - dropout_rate: Dropout 比率
        """
        super(WineClassifier, self).__init__()
        
        # 从配置中读取参数
        model_config = config.get('model', {})
        self.input_dim = model_config.get('input_dim', 13)
        self.hidden_dim1 = model_config.get('hidden_dim1', 32)
        self.hidden_dim2 = model_config.get('hidden_dim2', 16)
        self.output_dim = model_config.get('output_dim', 3)
        self.activation_name = model_config.get('activation', 'relu')
        self.dropout_rate = model_config.get('dropout_rate', 0.2)
        
        # 定义网络层
        self.layer1 = nn.Linear(self.input_dim, self.hidden_dim1)
        self.layer2 = nn.Linear(self.hidden_dim1, self.hidden_dim2)
        self.layer3 = nn.Linear(self.hidden_dim2, self.output_dim)
        
        # 定义激活函数
        self.activation = self._get_activation(self.activation_name)
        
        # 定义 Dropout 层（正则化）
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # 定义 Batch Normalization 层（加速训练，提高稳定性）
        self.bn1 = nn.BatchNorm1d(self.hidden_dim1)
        self.bn2 = nn.BatchNorm1d(self.hidden_dim2)
        
        # 初始化权重
        self._initialize_weights()
        
        logger.info(f"模型初始化完成:")
        logger.info(f"  架构: {self.input_dim} -> {self.hidden_dim1} -> {self.hidden_dim2} -> {self.output_dim}")
        logger.info(f"  激活函数: {self.activation_name}")
        logger.info(f"  Dropout: {self.dropout_rate}")
    
    def _get_activation(self, activation_name: str) -> nn.Module:
        """
        根据名称获取激活函数
        
        Args:
            activation_name: 激活函数名称
            
        Returns:
            激活函数模块
        """
        activations = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid()
        }
        
        if activation_name not in activations:
            logger.warning(f"未知的激活函数: {activation_name}, 使用默认的 ReLU")
            return nn.ReLU()
        
        return activations[activation_name]
    
    def _initialize_weights(self):
        """
        权重初始化
        使用 He 初始化（适用于 ReLU 激活函数）
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # He 初始化
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征，形状为 (batch_size, input_dim)
            
        Returns:
            输出 logits，形状为 (batch_size, output_dim)
        """
        # 第一层: 线性变换 -> BatchNorm -> 激活 -> Dropout
        x = self.layer1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # 第二层: 线性变换 -> BatchNorm -> 激活 -> Dropout
        x = self.layer2(x)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # 输出层: 线性变换（不应用激活函数，由损失函数处理）
        x = self.layer3(x)
        
        return x
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        获取模型摘要信息
        
        Returns:
            包含模型信息的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        summary = {
            "input_dim": self.input_dim,
            "hidden_dim1": self.hidden_dim1,
            "hidden_dim2": self.hidden_dim2,
            "output_dim": self.output_dim,
            "activation": self.activation_name,
            "dropout_rate": self.dropout_rate,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params
        }
        
        return summary


def create_model(config: Dict[str, Any], device: torch.device) -> WineClassifier:
    """
    创建模型并移动到指定设备
    
    Args:
        config: 配置字典
        device: 计算设备 (CPU 或 GPU)
        
    Returns:
        初始化好的模型
    """
    try:
        model = WineClassifier(config)
        model = model.to(device)
        
        # 打印模型信息
        summary = model.get_model_summary()
        logger.info("=" * 50)
        logger.info("模型信息:")
        for key, value in summary.items():
            logger.info(f"  {key}: {value}")
        logger.info("=" * 50)
        
        return model
        
    except Exception as e:
        logger.error(f"创建模型失败: {str(e)}")
        raise
