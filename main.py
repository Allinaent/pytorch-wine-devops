"""
葡萄酒品质多分类 - MLOps 训练流程入口
整合数据加载、模型训练、评估的完整流程
"""

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime
from typing import Dict, Any

import torch
import yaml

from data_loader import prepare_data
from evaluate import Evaluator
from model import create_model
from trainer import Trainer


def setup_logging(config: Dict[str, Any], log_file_path: str = None) -> logging.Logger:
    """
    配置日志系统
    
    Args:
        config: 配置字典
        log_file_path: 日志文件路径
        
    Returns:
        配置好的 logger
    """
    log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO').upper())
    log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # 配置根日志器
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # 添加文件处理器
    if log_file_path and log_config.get('log_to_file', True):
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(file_handler)
    
    return logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        if config is None:
            raise ValueError("配置文件为空")
        
        return config
        
    except FileNotFoundError:
        raise FileNotFoundError(f"配置文件未找到: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"配置文件解析错误: {str(e)}")


def create_run_directory(config: Dict[str, Any]) -> str:
    """
    创建实验运行目录
    
    Args:
        config: 配置字典
        
    Returns:
        运行目录路径
    """
    try:
        # 获取 runs 目录
        artifacts_config = config.get('artifacts', {})
        runs_dir = artifacts_config.get('runs_dir', 'runs')
        
        # 创建时间戳目录
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_dir = os.path.join(runs_dir, timestamp)
        
        # 创建目录
        os.makedirs(run_dir, exist_ok=True)
        
        return run_dir
        
    except Exception as e:
        raise RuntimeError(f"创建运行目录失败: {str(e)}")


def save_config_copy(config: Dict[str, Any], run_dir: str):
    """
    保存配置文件副本到运行目录
    
    Args:
        config: 配置字典
        run_dir: 运行目录
    """
    try:
        config_copy_path = os.path.join(run_dir, 'config.yaml')
        with open(config_copy_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logging.getLogger(__name__).info(f"配置副本已保存: {config_copy_path}")
        
    except Exception as e:
        logging.getLogger(__name__).error(f"保存配置副本失败: {str(e)}")


def set_seed(seed: int):
    """
    设置随机种子，确保实验可复现
    
    Args:
        seed: 随机种子
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保确定性行为
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    logging.getLogger(__name__).info(f"随机种子已设置: {seed}")


def get_device() -> torch.device:
    """
    获取计算设备
    
    Returns:
        torch.device (优先使用 GPU)
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logging.getLogger(__name__).info(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        logging.getLogger(__name__).info("使用 Apple Silicon GPU (MPS)")
    else:
        device = torch.device('cpu')
        logging.getLogger(__name__).info("使用 CPU")
    
    return device


def main(config_path: str = "config.yaml"):
    """
    主训练流程
    
    Args:
        config_path: 配置文件路径
    """
    # 1. 加载配置
    try:
        config = load_config(config_path)
    except Exception as e:
        print(f"加载配置失败: {str(e)}")
        sys.exit(1)
    
    # 2. 创建运行目录
    try:
        run_dir = create_run_directory(config)
        print(f"实验运行目录: {run_dir}")
    except Exception as e:
        print(f"创建运行目录失败: {str(e)}")
        sys.exit(1)
    
    # 3. 配置日志
    log_file_path = os.path.join(run_dir, 'training.log')
    logger = setup_logging(config, log_file_path)
    
    logger.info("=" * 60)
    logger.info("葡萄酒品质多分类 - MLOps 训练流程")
    logger.info("=" * 60)
    
    # 4. 保存配置副本
    save_config_copy(config, run_dir)
    
    # 5. 设置随机种子
    seed = config.get('seed', 42)
    set_seed(seed)
    
    # 6. 获取计算设备
    device = get_device()
    
    try:
        # 7. 数据准备
        logger.info("\n" + "=" * 50)
        logger.info("步骤 1: 数据准备")
        logger.info("=" * 50)
        
        train_loader, val_loader, test_loader, data_hash, scaler = prepare_data(config, seed)
        
        # 保存 scaler 供后续使用
        import joblib
        scaler_path = os.path.join(run_dir, 'scaler.pkl')
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler 已保存: {scaler_path}")
        
        # 8. 创建模型
        logger.info("\n" + "=" * 50)
        logger.info("步骤 2: 模型创建")
        logger.info("=" * 50)
        
        model = create_model(config, device)
        
        # 9. 训练模型
        logger.info("\n" + "=" * 50)
        logger.info("步骤 3: 模型训练")
        logger.info("=" * 50)
        
        trainer = Trainer(model, config, device, run_dir)
        history = trainer.train(train_loader, val_loader)
        
        # 10. 评估模型
        logger.info("\n" + "=" * 50)
        logger.info("步骤 4: 模型评估")
        logger.info("=" * 50)
        
        # 加载葡萄酒类别名称
        from sklearn.datasets import load_wine
        wine_data = load_wine()
        class_names = [f"Class_{i}" for i in range(len(wine_data.target_names))]
        
        evaluator = Evaluator(model, device, run_dir, class_names)
        metrics = evaluator.evaluate(test_loader, config)
        
        # 11. 保存实验元数据
        logger.info("\n" + "=" * 50)
        logger.info("步骤 5: 保存实验元数据")
        logger.info("=" * 50)
        
        metadata = {
            'run_id': os.path.basename(run_dir),
            'timestamp': datetime.now().isoformat(),
            'data_hash': data_hash,
            'device': str(device),
            'best_epoch': trainer.best_epoch,
            'best_val_loss': trainer.best_val_loss,
            'final_test_metrics': metrics,
            'config': config
        }
        
        import json
        metadata_path = os.path.join(run_dir, 'metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, default=str, ensure_ascii=False)
        
        logger.info(f"实验元数据已保存: {metadata_path}")
        
        # 12. 完成
        logger.info("\n" + "=" * 60)
        logger.info("训练流程完成！")
        logger.info(f"实验目录: {run_dir}")
        logger.info(f"测试集准确率: {metrics['accuracy']:.4f}")
        logger.info(f"测试集 F1 Score: {metrics['f1_macro']:.4f}")
        logger.info("=" * 60)
        
        return run_dir, metrics
        
    except KeyboardInterrupt:
        logger.warning("训练被用户中断")
        sys.exit(0)
    except Exception as e:
        logger.error(f"训练流程发生错误: {str(e)}", exc_info=True)
        sys.exit(1)


def evaluate_only(checkpoint_path: str, config_path: str = "config.yaml"):
    """
    仅进行评估（使用已训练好的模型）
    
    Args:
        checkpoint_path: 模型检查点路径
        config_path: 配置文件路径
    """
    # 加载配置
    config = load_config(config_path)
    
    # 创建运行目录
    run_dir = create_run_directory(config)
    
    # 配置日志
    log_file_path = os.path.join(run_dir, 'evaluation.log')
    logger = setup_logging(config, log_file_path)
    
    logger.info("=" * 60)
    logger.info("葡萄酒品质分类 - 模型评估")
    logger.info("=" * 60)
    
    # 设置随机种子
    seed = config.get('seed', 42)
    set_seed(seed)
    
    # 获取设备
    device = get_device()
    
    try:
        # 准备数据
        _, _, test_loader, data_hash, _ = prepare_data(config, seed)
        
        # 加载模型
        from evaluate import load_model_for_evaluation
        model = load_model_for_evaluation(checkpoint_path, config, device)
        
        # 评估
        from sklearn.datasets import load_wine
        wine_data = load_wine()
        class_names = [f"Class_{i}" for i in range(len(wine_data.target_names))]
        
        evaluator = Evaluator(model, device, run_dir, class_names)
        metrics = evaluator.evaluate(test_loader, config)
        
        logger.info("=" * 60)
        logger.info("评估完成！")
        logger.info(f"测试集准确率: {metrics['accuracy']:.4f}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"评估失败: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='葡萄酒品质多分类 MLOps 训练流程')
    parser.add_argument(
        '--config', 
        type=str, 
        default='config.yaml',
        help='配置文件路径 (默认: config.yaml)'
    )
    parser.add_argument(
        '--evaluate',
        type=str,
        default=None,
        help='仅进行评估，指定模型检查点路径'
    )
    
    args = parser.parse_args()
    
    if args.evaluate:
        evaluate_only(args.evaluate, args.config)
    else:
        main(args.config)
