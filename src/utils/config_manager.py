import os
import yaml
import argparse
from typing import Dict, Any


class ConfigManager:
    """配置管理器，支持从YAML文件和命令行参数加载配置"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """从YAML文件加载配置"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        else:
            # 返回默认配置
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'project': {
                'name': 'deep-learning',
                'description': '深度学习实验项目'
            },
            'dataset': {
                'name': 'MNIST',
                'data_dir': './',
                'train_split': 55000,
                'val_split': 5000,
                'batch_size': 256,
                'num_workers': 0
            },
            'model': {
                'name': 'ConvNet',
                'num_classes': 10,
                'pretrained': True
            },
            'training': {
                'num_epochs': 10,
                'learning_rate': 0.0001,
                'optimizer': 'Adam',
                'weight_decay': 0.0,
                'seed': 42
            },
            'experiment': {
                'project_name': 'MNIST-example',
                'experiment_name': 'PlainCNN',
                'log_dir': './logs',
                'mode': 'local'
            },
            'device': {
                'auto_detect': True
            }
        }

    def get(self, key: str, default=None):
        """获取配置值，支持嵌套键（用点分隔）"""
        keys = key.split('.')
        value = self.config
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key: str, value: Any):
        """设置配置值，支持嵌套键（用点分隔）"""
        keys = key.split('.')
        config = self.config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value

    def update_from_args(self, args: argparse.Namespace):
        """从命令行参数更新配置"""
        arg_dict = vars(args)

        # 参数名到配置键的映射
        arg_to_config_map = {
            'dataset': 'dataset.name',
            'batch_size': 'dataset.batch_size',
            'train_split': 'dataset.train_split',
            'val_split': 'dataset.val_split',
            'model': 'model.name',
            'num_classes': 'model.num_classes',
            'pretrained': 'model.pretrained',
            'epochs': 'training.num_epochs',
            'lr': 'training.learning_rate',
            'optimizer': 'training.optimizer',
            'seed': 'training.seed',
            'early_stopping': 'training.early_stopping.enabled',
            'patience': 'training.early_stopping.patience',
            'monitor_metric': 'training.early_stopping.monitor_metric',
            'mode': 'training.early_stopping.mode',
            'project_name': 'experiment.project_name',
            'experiment_name': 'experiment.experiment_name',
            'log_dir': 'experiment.log_dir',
            'config': None  # config参数不需要映射到配置
        }

        for arg_name, value in arg_dict.items():
            if value is not None:
                config_key = arg_to_config_map.get(arg_name)
                if config_key is not None:
                    self.set(config_key, value)

    def save(self, path: str = None):
        """保存配置到文件"""
        save_path = path or self.config_path
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

    def __str__(self):
        return yaml.dump(self.config, default_flow_style=False, allow_unicode=True)


def create_parser():
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(description='深度学习训练脚本')

    # 数据集参数
    parser.add_argument('--dataset', type=str, help='数据集名称 (MNIST/FashionMNIST)')
    parser.add_argument('--batch-size', type=int, help='批次大小')
    parser.add_argument('--train-split', type=int, help='训练集大小')
    parser.add_argument('--val-split', type=int, help='验证集大小')

    # 模型参数
    parser.add_argument('--model', type=str, help='模型名称')
    parser.add_argument('--num-classes', type=int, help='分类数量')
    parser.add_argument('--pretrained', action='store_true', help='使用预训练权重')
    parser.add_argument('--no-pretrained', action='store_false', dest='pretrained', help='不使用预训练权重')

    # 训练参数
    parser.add_argument('--epochs', type=int, help='训练轮数')
    parser.add_argument('--lr', type=float, help='学习率')
    parser.add_argument('--optimizer', type=str, help='优化器')
    parser.add_argument('--seed', type=int, help='随机种子')

    # 实验参数
    parser.add_argument('--project-name', type=str, help='实验项目名称')
    parser.add_argument('--experiment-name', type=str, help='实验名称')
    parser.add_argument('--log-dir', type=str, help='日志目录')

    # 早停参数
    parser.add_argument('--early-stopping', action='store_true', help='启用早停')
    parser.add_argument('--no-early-stopping', action='store_false', dest='early_stopping', help='禁用早停')
    parser.add_argument('--patience', type=int, help='早停耐心值（epochs）')
    parser.add_argument('--monitor-metric', type=str, help='监控的指标 (val/accuracy, val/loss)')
    parser.add_argument('--mode', type=str, choices=['max', 'min'], help='监控模式 (max/min)')

    # 其他参数
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')

    return parser