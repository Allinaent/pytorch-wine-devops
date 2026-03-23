"""
数据加载与预处理模块
遵循 MLOps 最佳实践：数据版本化、可复现性校验、异常处理
"""

import hashlib
import json
import logging
import os
from typing import Tuple, Dict, Any, Optional

import numpy as np
import torch
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch.utils.data import Dataset, DataLoader


logger = logging.getLogger(__name__)


class WineDataset(Dataset):
    """
    葡萄酒数据集 PyTorch Dataset 封装
    """
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        初始化数据集
        
        Args:
            X: 特征矩阵
            y: 标签向量
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def compute_data_hash(X: np.ndarray, y: np.ndarray) -> str:
    """
    计算数据的 SHA256 哈希值，用于数据版本控制和可复现性校验
    
    Args:
        X: 特征矩阵
        y: 标签向量
        
    Returns:
        数据的 SHA256 哈希字符串
    """
    # 将数据转换为字节串进行哈希计算
    X_bytes = X.tobytes()
    y_bytes = y.tobytes()
    
    sha256_hash = hashlib.sha256()
    sha256_hash.update(X_bytes)
    sha256_hash.update(y_bytes)
    
    return sha256_hash.hexdigest()


def save_data_snapshot(
    X: np.ndarray, 
    y: np.ndarray, 
    data_hash: str, 
    snapshot_dir: str
) -> str:
    """
    保存数据快照和元数据，用于实验追踪
    
    Args:
        X: 特征矩阵
        y: 标签向量
        data_hash: 数据哈希值
        snapshot_dir: 快照保存目录
        
    Returns:
        快照保存路径
    """
    try:
        os.makedirs(snapshot_dir, exist_ok=True)
        
        snapshot_path = os.path.join(snapshot_dir, f"wine_data_{data_hash[:8]}.npz")
        metadata_path = os.path.join(snapshot_dir, f"wine_data_{data_hash[:8]}_metadata.json")
        
        # 保存原始数据
        np.savez(snapshot_path, X=X, y=y)
        
        # 保存元数据
        metadata = {
            "data_hash": data_hash,
            "num_samples": len(X),
            "num_features": X.shape[1],
            "num_classes": len(np.unique(y)),
            "class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "feature_names": load_wine().feature_names,
            "target_names": load_wine().target_names.tolist()
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"数据快照已保存: {snapshot_path}")
        logger.info(f"元数据已保存: {metadata_path}")
        
        return snapshot_path
        
    except Exception as e:
        logger.error(f"保存数据快照失败: {str(e)}")
        raise


def load_wine_data(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    加载葡萄酒数据集并进行版本化快照
    
    Args:
        config: 配置字典
        
    Returns:
        (X, y, data_hash) 特征矩阵、标签向量、数据哈希值
    """
    try:
        logger.info("开始加载葡萄酒数据集...")
        
        # 加载 sklearn 内置数据集
        wine_data = load_wine()
        X = wine_data.data
        y = wine_data.target
        
        logger.info(f"数据集加载完成: {X.shape[0]} 条样本, {X.shape[1]} 个特征, {len(np.unique(y))} 个类别")
        
        # 计算数据哈希值（版本化）
        data_hash = compute_data_hash(X, y)
        logger.info(f"数据哈希值 (SHA256): {data_hash}")
        
        # 保存数据快照
        snapshot_dir = config.get('data', {}).get('snapshot_dir', 'data_snapshots')
        save_data_snapshot(X, y, data_hash, snapshot_dir)
        
        return X, y, data_hash
        
    except Exception as e:
        logger.error(f"加载数据集失败: {str(e)}")
        raise


def split_data(
    X: np.ndarray, 
    y: np.ndarray, 
    config: Dict[str, Any], 
    seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    划分训练集、验证集、测试集
    
    Args:
        X: 特征矩阵
        y: 标签向量
        config: 配置字典
        seed: 随机种子
        
    Returns:
        (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    try:
        data_config = config.get('data', {})
        train_ratio = data_config.get('train_ratio', 0.7)
        val_ratio = data_config.get('val_ratio', 0.15)
        test_ratio = data_config.get('test_ratio', 0.15)
        
        # 校验比例之和
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "数据划分比例之和必须等于1"
        
        logger.info(f"数据划分比例 - 训练集: {train_ratio}, 验证集: {val_ratio}, 测试集: {test_ratio}")
        
        # 首先划分出训练集和临时集（验证集+测试集）
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=(val_ratio + test_ratio), 
            random_state=seed, 
            stratify=y  # 保持类别分布一致
        )
        
        # 从临时集中划分验证集和测试集
        val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_ratio_adjusted),
            random_state=seed,
            stratify=y_temp
        )
        
        logger.info(f"数据划分完成 - 训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
        
    except Exception as e:
        logger.error(f"数据划分失败: {str(e)}")
        raise


def normalize_data(
    X_train: np.ndarray, 
    X_val: np.ndarray, 
    X_test: np.ndarray, 
    scaler_type: str = "standard"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    数据标准化/归一化
    
    Args:
        X_train: 训练集特征
        X_val: 验证集特征
        X_test: 测试集特征
        scaler_type: 标准化类型 (standard 或 minmax)
        
    Returns:
        (X_train_scaled, X_val_scaled, X_test_scaled, scaler)
    """
    try:
        logger.info(f"使用 {scaler_type} 方法进行数据标准化...")
        
        # 选择标准化器
        if scaler_type == "standard":
            scaler = StandardScaler()
        elif scaler_type == "minmax":
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"不支持的标准化类型: {scaler_type}")
        
        # 使用训练集拟合标准化器，然后转换所有数据集
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        logger.info("数据标准化完成")
        
        return X_train_scaled, X_val_scaled, X_test_scaled, scaler
        
    except Exception as e:
        logger.error(f"数据标准化失败: {str(e)}")
        raise


def create_data_loaders(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any]
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建 PyTorch DataLoader
    
    Args:
        X_train, X_val, X_test: 划分后的特征数据
        y_train, y_val, y_test: 划分后的标签数据
        config: 配置字典
        
    Returns:
        (train_loader, val_loader, test_loader)
    """
    try:
        batch_size = config.get('training', {}).get('batch_size', 16)
        
        # 创建 Dataset
        train_dataset = WineDataset(X_train, y_train)
        val_dataset = WineDataset(X_val, y_val)
        test_dataset = WineDataset(X_test, y_test)
        
        # 创建 DataLoader
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,  # 训练集需要打乱
            num_workers=0,  # 避免多进程问题
            drop_last=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,  # 验证集不需要打乱
            num_workers=0
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,  # 测试集不需要打乱
            num_workers=0
        )
        
        logger.info(f"DataLoader 创建完成 - batch_size: {batch_size}")
        
        return train_loader, val_loader, test_loader
        
    except Exception as e:
        logger.error(f"创建 DataLoader 失败: {str(e)}")
        raise


def prepare_data(config: Dict[str, Any], seed: int) -> Tuple[DataLoader, DataLoader, DataLoader, str, Any]:
    """
    完整的数据准备流程：加载 -> 划分 -> 标准化 -> 创建 DataLoader
    
    Args:
        config: 配置字典
        seed: 随机种子
        
    Returns:
        (train_loader, val_loader, test_loader, data_hash, scaler)
    """
    try:
        logger.info("=" * 50)
        logger.info("开始数据准备流程...")
        logger.info("=" * 50)
        
        # 1. 加载数据并计算哈希
        X, y, data_hash = load_wine_data(config)
        
        # 2. 划分数据集
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, config, seed)
        
        # 3. 数据标准化
        scaler_type = config.get('data', {}).get('scaler_type', 'standard')
        X_train, X_val, X_test, scaler = normalize_data(X_train, X_val, X_test, scaler_type)
        
        # 4. 创建 DataLoader
        train_loader, val_loader, test_loader = create_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test, config
        )
        
        logger.info("=" * 50)
        logger.info("数据准备流程完成")
        logger.info("=" * 50)
        
        return train_loader, val_loader, test_loader, data_hash, scaler
        
    except Exception as e:
        logger.error(f"数据准备流程失败: {str(e)}")
        raise
