"""
评估模块
包含准确率、分类报告、混淆矩阵计算与可视化
"""

import json
import logging
import os
from typing import Dict, Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report,
    confusion_matrix
)
from torch.utils.data import DataLoader

from model import WineClassifier


logger = logging.getLogger(__name__)


class Evaluator:
    """
    模型评估器
    封装完整的评估流程，包括指标计算和可视化
    """
    
    def __init__(
        self,
        model: WineClassifier,
        device: torch.device,
        run_dir: str,
        class_names: List[str] = None
    ):
        """
        初始化评估器
        
        Args:
            model: 待评估的模型
            device: 计算设备
            run_dir: 实验运行目录
            class_names: 类别名称列表
        """
        self.model = model
        self.device = device
        self.run_dir = run_dir
        self.class_names = class_names or ["Class_0", "Class_1", "Class_2"]
        
        logger.info("评估器初始化完成")
    
    def evaluate(
        self,
        test_loader: DataLoader,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        完整评估流程
        
        Args:
            test_loader: 测试数据加载器
            config: 配置字典
            
        Returns:
            评估指标字典
        """
        logger.info("=" * 50)
        logger.info("开始模型评估")
        logger.info("=" * 50)
        
        try:
            # 获取预测结果
            y_true, y_pred, y_probs = self._get_predictions(test_loader)
            
            # 计算评估指标
            metrics = self._compute_metrics(y_true, y_pred)
            
            # 输出分类报告
            evaluation_config = config.get('evaluation', {})
            if evaluation_config.get('classification_report', True):
                self._print_classification_report(y_true, y_pred)
            
            # 绘制并保存混淆矩阵
            if evaluation_config.get('confusion_matrix', True):
                self._plot_confusion_matrix(y_true, y_pred)
            
            # 保存评估结果
            self._save_metrics(metrics)
            
            logger.info("=" * 50)
            logger.info("评估完成")
            logger.info(f"测试集准确率: {metrics['accuracy']:.4f}")
            logger.info(f"测试集 F1 Score: {metrics['f1_macro']:.4f}")
            logger.info("=" * 50)
            
            return metrics
            
        except Exception as e:
            logger.error(f"评估过程中发生错误: {str(e)}")
            raise
    
    def _get_predictions(
        self,
        test_loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取模型预测结果
        
        Args:
            test_loader: 测试数据加载器
            
        Returns:
            (真实标签, 预测标签, 预测概率)
        """
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # 前向传播
                output = self.model(data)
                
                # 获取预测概率（softmax）
                probs = torch.softmax(output, dim=1)
                
                # 获取预测标签
                preds = output.argmax(dim=1)
                
                all_labels.extend(target.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        return (
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )
    
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            
        Returns:
            指标字典
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # 每个类别的指标
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        for i, class_name in enumerate(self.class_names):
            metrics[f'precision_{class_name}'] = precision_per_class[i]
            metrics[f'recall_{class_name}'] = recall_per_class[i]
            metrics[f'f1_{class_name}'] = f1_per_class[i]
        
        return metrics
    
    def _print_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ):
        """输出分类报告"""
        report = classification_report(
            y_true, 
            y_pred, 
            target_names=self.class_names,
            digits=4
        )
        
        logger.info("\n分类报告:\n" + report)
    
    def _plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ):
        """绘制并保存混淆矩阵"""
        try:
            # 计算混淆矩阵
            cm = confusion_matrix(y_true, y_pred)
            
            # 创建图形
            plt.figure(figsize=(8, 6))
            
            # 使用 seaborn 绘制热力图
            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=self.class_names,
                yticklabels=self.class_names,
                cbar_kws={'label': 'Count'}
            )
            
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.title('Confusion Matrix')
            
            # 保存图形
            cm_path = os.path.join(self.run_dir, 'confusion_matrix.png')
            plt.savefig(cm_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"混淆矩阵已保存: {cm_path}")
            
        except Exception as e:
            logger.error(f"绘制混淆矩阵失败: {str(e)}")
    
    def _save_metrics(self, metrics: Dict[str, float]):
        """保存评估指标到 JSON 文件"""
        try:
            metrics_path = os.path.join(self.run_dir, 'metrics.json')
            
            # 将 numpy 类型转换为 Python 原生类型
            metrics_serializable = {
                k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in metrics.items()
            }
            
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(metrics_serializable, f, indent=2, ensure_ascii=False)
            
            logger.info(f"评估指标已保存: {metrics_path}")
            
        except Exception as e:
            logger.error(f"保存评估指标失败: {str(e)}")


def load_model_for_evaluation(
    checkpoint_path: str,
    config: Dict[str, Any],
    device: torch.device
) -> WineClassifier:
    """
    加载训练好的模型进行评估
    
    Args:
        checkpoint_path: 模型检查点路径
        config: 配置字典
        device: 计算设备
        
    Returns:
        加载好的模型
    """
    try:
        logger.info(f"加载模型: {checkpoint_path}")
        
        # 创建模型
        from model import create_model
        model = create_model(config, device)
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info("模型加载成功")
        
        return model
        
    except Exception as e:
        logger.error(f"加载模型失败: {str(e)}")
        raise
