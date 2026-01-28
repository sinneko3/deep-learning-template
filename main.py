#!/usr/bin/env python3
"""
深度学习训练主程序

支持MNIST和FashionMNIST数据集，以及多种模型架构。
使用配置文件和命令行参数进行灵活配置。
"""

import os
import torch
import swanlab
from src.utils.config_manager import ConfigManager, create_parser
from src.utils.device import get_device
from src.utils.reproducibility import set_seed
from src.utils.logging import log_images
from src.utils.model_checkpoint import save_checkpoint
from src.trainers.early_stopping_trainer import EarlyStoppingTrainer
from src.data.dataloaders import create_mnist_dataloaders, create_fashion_mnist_dataloaders


def create_model(config):
    """根据配置创建模型"""
    model_name = config.get('model.name')
    num_classes = config.get('model.num_classes', 10)
    pretrained = config.get('model.pretrained', True)

    if config.get('dataset.name') == 'MNIST':
        if model_name == 'ConvNet':
            from src.models.mnist_cnn import ConvNet
            return ConvNet()
        else:
            raise ValueError(f"MNIST dataset only supports 'ConvNet' model, got {model_name}")
    elif config.get('dataset.name') == 'FashionMNIST':
        from src.models.resnet_factory import create_resnet_model
        return create_resnet_model(model_name, num_classes, pretrained)
    else:
        raise ValueError(f"Unsupported dataset: {config.get('dataset.name')}")


def create_dataloaders(config):
    """根据配置创建数据加载器"""
    dataset_name = config.get('dataset.name')
    data_dir = config.get('dataset.data_dir', './')
    batch_size = config.get('dataset.batch_size', 256)
    train_split = config.get('dataset.train_split', 55000)
    val_split = config.get('dataset.val_split', 5000)

    if dataset_name == 'MNIST':
        return create_mnist_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            train_split=train_split,
            val_split=val_split
        )
    elif dataset_name == 'FashionMNIST':
        return create_fashion_mnist_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            train_split=train_split,
            val_split=val_split
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


def create_optimizer_and_criterion(model, config):
    """创建优化器和损失函数"""
    optimizer_name = config.get('training.optimizer', 'Adam')
    learning_rate = config.get('training.learning_rate', 0.0001)
    weight_decay = config.get('training.weight_decay', 0.0)

    if optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    criterion = torch.nn.CrossEntropyLoss()
    return optimizer, criterion


def main():
    """主函数"""
    # 解析命令行参数
    parser = create_parser()
    args = parser.parse_args()

    # 加载配置
    config = ConfigManager(args.config)
    config.update_from_args(args)

    # 设置随机种子
    seed = config.get('training.seed', 42)
    set_seed(seed)

    # 获取设备
    device = get_device() if config.get('device.auto_detect', True) else 'cpu'
    print(f"Using device: {device}")

    # 初始化SwanLab
    run = swanlab.init(
        project=config.get('experiment.project_name'),
        experiment_name=config.get('experiment.experiment_name'),
        config={
            'dataset': config.get('dataset.name'),
            'model': config.get('model.name'),
            'optim': config.get('training.optimizer'),
            'lr': config.get('training.learning_rate'),
            'batch_size': config.get('dataset.batch_size'),
            'num_epochs': config.get('training.num_epochs'),
            'device': device,
        },
        logdir=config.get('experiment.log_dir', './logs'),
        mode=config.get('experiment.mode', 'local')
    )

    # 创建数据加载器
    print(f"Creating dataloaders for {config.get('dataset.name')}...")
    train_loader, val_loader = create_dataloaders(config)

    # 创建模型
    print(f"Creating model: {config.get('model.name')}...")
    model = create_model(config)
    model.to(torch.device(device))

    # 创建优化器和损失函数
    optimizer, criterion = create_optimizer_and_criterion(model, config)

    # 记录示例图像
    caption_prefix = f"{config.get('dataset.name')}-Preview"
    log_images(train_loader, num_images=16, caption_prefix=caption_prefix)

    # 创建训练器
    early_stopping_config = config.get('training.early_stopping', {})
    trainer = EarlyStoppingTrainer(
        model,
        device,
        optimizer,
        criterion,
        patience=early_stopping_config.get('patience', 3),
        monitor_metric=early_stopping_config.get('monitor_metric', "val/accuracy"),
        mode=early_stopping_config.get('mode', "max")
    )

    # 训练循环
    num_epochs = config.get('training.num_epochs', 10)
    for epoch in range(1, num_epochs + 1):
        swanlab.log({"train/epoch": epoch}, step=epoch)

        # 训练
        train_loss, train_acc = trainer.train_epoch(
            train_loader, epoch, num_epochs, log_interval=20
        )
        swanlab.log({
            "train/loss_epoch": train_loss,
            "train/accuracy_epoch": train_acc
        }, step=epoch)

        # 验证（每个epoch都验证，以便监控早停）
        val_loss, val_acc = trainer.validate(val_loader, epoch)
        print(f"Epoch {epoch}: Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # 检查早停条件
        if trainer.early_stop:
            print("Early stopping triggered!")
            break

    # 加载最佳模型并保存
    trainer.load_best_model()
    checkpoint_path = save_checkpoint(
        model,
        checkpoint_dir="checkpoint",
        filename=f"{config.get('dataset.name')}_{config.get('model.name')}_best.pth"
    )
    print(f"Best model saved to: {checkpoint_path}")

    print("Training completed successfully!")


if __name__ == "__main__":
    main()