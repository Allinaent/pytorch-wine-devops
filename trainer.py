"""
训练器模块
包含训练循环、验证、早停、学习率调度、损失曲线绘制
"""

import json
import logging
import os
from typing import Dict, Any, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, ExponentialLR, CosineAnnealingLR
from torch.utils.data import DataLoader

from model import WineClassifier


logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    早停机制
    当验证指标不再改善时提前停止训练，防止过拟合
    """
    
    def __init__(
        self, 
        patience: int = 10, 
        min_delta: float = 0.001, 
        mode: str = "min",
        verbose: bool = True
    ):
        """
        初始化早停器
        
        Args:
            patience: 耐心值，验证指标不改善的轮数
            min_delta: 最小改善阈值
            mode: "min" 表示指标越小越好（如损失），"max" 表示越大越好（如准确率）
            verbose: 是否输出日志
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
        
        # 根据模式确定比较函数
        if mode == "min":
            self.is_better = lambda score, best: score < best - min_delta
        elif mode == "max":
            self.is_better = lambda score, best: score > best + min_delta
        else:
            raise ValueError(f"不支持的模式: {mode}")
    
    def __call__(self, score: float, model: nn.Module) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前验证指标
            model: 当前模型
            
        Returns:
            是否应该早停
        """
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
            return False
        
        if self.is_better(score, self.best_score):
            # 模型改善
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
            if self.verbose:
                logger.info(f"验证指标改善到: {score:.6f}")
        else:
            # 模型未改善
            self.counter += 1
            if self.verbose:
                logger.info(f"早停计数: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"早停触发！最佳验证指标: {self.best_score:.6f}")
        
        return self.early_stop
    
    def save_checkpoint(self, model: nn.Module):
        """保存最佳模型状态"""
        self.best_model_state = model.state_dict().copy()


class Trainer:
    """
    模型训练器
    封装完整的训练流程，包括训练、验证、早停、学习率调度等
    """
    
    def __init__(
        self,
        model: WineClassifier,
        config: Dict[str, Any],
        device: torch.device,
        run_dir: str
    ):
        """
        初始化训练器
        
        Args:
            model: 待训练的模型
            config: 配置字典
            device: 计算设备
            run_dir: 当前实验运行目录
        """
        self.model = model
        self.config = config
        self.device = device
        self.run_dir = run_dir
        
        # 训练配置
        training_config = config.get('training', {})
        self.epochs = training_config.get('epochs', 100)
        self.learning_rate = training_config.get('learning_rate', 0.001)
        self.weight_decay = training_config.get('weight_decay', 0.0001)
        self.optimizer_name = training_config.get('optimizer', 'adam')
        self.lr_scheduler_name = training_config.get('lr_scheduler', 'plateau')
        
        # 早停配置
        early_stop_config = config.get('early_stopping', {})
        self.use_early_stopping = early_stop_config.get('enabled', True)
        
        # 初始化优化器、损失函数、学习率调度器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        self.early_stopping = self._create_early_stopping() if self.use_early_stopping else None
        
        # 训练历史记录
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
        
        # 最佳模型信息
        self.best_epoch = 0
        self.best_val_loss = float('inf')
        
        logger.info("训练器初始化完成")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """创建优化器"""
        if self.optimizer_name.lower() == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_name.lower() == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_name.lower() == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        else:
            logger.warning(f"未知的优化器: {self.optimizer_name}, 使用 Adam")
            return optim.Adam(self.model.parameters(), lr=self.learning_rate)
    
    def _create_scheduler(self) -> Optional[Any]:
        """创建学习率调度器"""
        training_config = self.config.get('training', {})
        
        if self.lr_scheduler_name == 'plateau':
            return ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=training_config.get('lr_decay_factor', 0.5),
                patience=training_config.get('lr_patience', 5),
                verbose=True
            )
        elif self.lr_scheduler_name == 'step':
            return StepLR(
                self.optimizer,
                step_size=training_config.get('lr_step_size', 30),
                gamma=training_config.get('lr_decay_factor', 0.5)
            )
        elif self.lr_scheduler_name == 'exponential':
            return ExponentialLR(
                self.optimizer,
                gamma=training_config.get('lr_decay_factor', 0.95)
            )
        elif self.lr_scheduler_name == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.epochs
            )
        else:
            logger.info("未使用学习率调度器")
            return None
    
    def _create_early_stopping(self) -> EarlyStopping:
        """创建早停器"""
        early_stop_config = self.config.get('early_stopping', {})
        return EarlyStopping(
            patience=early_stop_config.get('patience', 10),
            min_delta=early_stop_config.get('min_delta', 0.001),
            mode=early_stop_config.get('mode', 'min'),
            verbose=True
        )
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        训练一个 epoch
        
        Args:
            train_loader: 训练数据加载器
            
        Returns:
            平均训练损失
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 前向传播
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        验证模型
        
        Args:
            val_loader: 验证数据加载器
            
        Returns:
            (平均验证损失, 验证准确率)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # 前向传播
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                
                # 计算准确率
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader
    ) -> Dict[str, List[float]]:
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            
        Returns:
            训练历史记录
        """
        logger.info("=" * 50)
        logger.info("开始训练")
        logger.info("=" * 50)
        
        try:
            for epoch in range(1, self.epochs + 1):
                # 训练
                train_loss = self.train_epoch(train_loader)
                
                # 验证
                val_loss, val_accuracy = self.validate(val_loader)
                
                # 记录当前学习率
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # 保存历史记录
                self.history['train_loss'].append(train_loss)
                self.history['val_loss'].append(val_loss)
                self.history['val_accuracy'].append(val_accuracy)
                self.history['learning_rate'].append(current_lr)
                
                # 更新最佳模型
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    self._save_checkpoint(epoch, val_loss, is_best=True)
                
                # 定期保存检查点
                artifacts_config = self.config.get('artifacts', {})
                checkpoint_freq = artifacts_config.get('checkpoint_freq', 10)
                if epoch % checkpoint_freq == 0:
                    self._save_checkpoint(epoch, val_loss, is_best=False)
                
                # 输出训练日志
                logger.info(
                    f"Epoch [{epoch}/{self.epochs}] "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_loss:.6f} | "
                    f"Val Acc: {val_accuracy:.2f}% | "
                    f"LR: {current_lr:.6f}"
                )
                
                # 学习率调度
                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()
                
                # 早停检查
                if self.early_stopping is not None:
                    if self.early_stopping(val_loss, self.model):
                        logger.info(f"早停触发，在第 {epoch} 轮停止训练")
                        # 恢复最佳模型
                        self.model.load_state_dict(self.early_stopping.best_model_state)
                        break
            
            logger.info("=" * 50)
            logger.info(f"训练完成！最佳验证损失: {self.best_val_loss:.6f} (Epoch {self.best_epoch})")
            logger.info("=" * 50)
            
            # 保存训练历史
            self._save_history()
            
            # 绘制损失曲线
            self._plot_loss_curve()
            
            return self.history
            
        except KeyboardInterrupt:
            logger.warning("训练被用户中断")
            # 保存当前模型状态
            self._save_checkpoint(epoch, train_loss, is_best=False, suffix="_interrupted")
            raise
        except Exception as e:
            logger.error(f"训练过程中发生错误: {str(e)}")
            raise
    
    def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False, suffix: str = ""):
        """保存模型检查点"""
        try:
            artifacts_config = self.config.get('artifacts', {})
            if not artifacts_config.get('save_checkpoints', True):
                return
            
            if is_best:
                filename = "model_best.pth"
            else:
                filename = f"model_epoch_{epoch}{suffix}.pth"
            
            filepath = os.path.join(self.run_dir, filename)
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'loss': loss,
                'config': self.config,
                'history': self.history
            }
            
            torch.save(checkpoint, filepath)
            
            if is_best:
                logger.info(f"最佳模型已保存: {filepath}")
            
        except Exception as e:
            logger.error(f"保存检查点失败: {str(e)}")
    
    def _save_history(self):
        """保存训练历史"""
        try:
            history_path = os.path.join(self.run_dir, 'training_history.json')
            with open(history_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2)
            logger.info(f"训练历史已保存: {history_path}")
        except Exception as e:
            logger.error(f"保存训练历史失败: {str(e)}")
    
    def _plot_loss_curve(self):
        """绘制并保存损失曲线"""
        try:
            artifacts_config = self.config.get('artifacts', {})
            if not artifacts_config.get('save_plots', True):
                return
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # 损失曲线
            axes[0].plot(self.history['train_loss'], label='Train Loss', linewidth=2)
            axes[0].plot(self.history['val_loss'], label='Val Loss', linewidth=2)
            axes[0].axvline(x=self.best_epoch-1, color='r', linestyle='--', label=f'Best Epoch ({self.best_epoch})')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].set_title('Training and Validation Loss')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 准确率曲线
            axes[1].plot(self.history['val_accuracy'], label='Val Accuracy', color='green', linewidth=2)
            axes[1].axvline(x=self.best_epoch-1, color='r', linestyle='--', label=f'Best Epoch ({self.best_epoch})')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Accuracy (%)')
            axes[1].set_title('Validation Accuracy')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            plot_path = os.path.join(self.run_dir, 'loss_curve.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"损失曲线已保存: {plot_path}")
            
        except Exception as e:
            logger.error(f"绘制损失曲线失败: {str(e)}")
