import os
from torch import utils
from torchvision.datasets import MNIST, FashionMNIST
from torchvision.transforms import ToTensor, Compose, Resize, Lambda


def create_mnist_dataloaders(
    data_dir=None,
    batch_size=256,
    train_split=55000,
    val_split=5000,
    transform=None
):
    """
    创建MNIST数据集的训练和验证数据加载器

    Args:
        data_dir: 数据目录路径
        batch_size: 批次大小
        train_split: 训练集大小
        val_split: 验证集大小
        transform: 数据变换

    Returns:
        train_loader, val_loader
    """
    if data_dir is None:
        data_dir = os.path.join(os.getcwd(),'dataset')

    if transform is None:
        transform = ToTensor()

    dataset = MNIST(data_dir, train=True, download=True, transform=transform)
    train_dataset, val_dataset = utils.data.random_split(dataset, [train_split, val_split])

    train_loader = utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = utils.data.DataLoader(val_dataset, batch_size=8, shuffle=False)

    return train_loader, val_loader


def create_fashion_mnist_dataloaders(
    data_dir=None,
    batch_size=32,
    train_split=55000,
    val_split=5000,
    transform=None
):
    """
    创建FashionMNIST数据集的训练和验证数据加载器

    Args:
        data_dir: 数据目录路径
        batch_size: 批次大小
        train_split: 训练集大小
        val_split: 验证集大小
        transform: 数据变换

    Returns:
        train_loader, val_loader
    """
    if data_dir is None:
        data_dir = os.path.join(os.getcwd(),'dataset')

    if transform is None:
        # 默认转换：调整大小并转换为3通道以适配ResNet
        transform = Compose([
            ToTensor(),
            Resize((224, 224), antialias=True),
            Lambda(lambda x: x.repeat(3, 1, 1))
        ])

    dataset = FashionMNIST(data_dir, train=True, download=True, transform=transform)
    train_dataset, val_dataset = utils.data.random_split(dataset, [train_split, val_split])

    train_loader = utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)

    return train_loader, val_loader