import torch
from torch import nn
from torchvision.models import resnet18, resnet34, resnet50, resnet101, resnet152


def create_resnet_model(model_name, num_classes=10, pretrained=True):
    """
    创建指定的ResNet模型

    Args:
        model_name: 模型名称 ('Resnet18', 'Resnet34', 'Resnet50', 'Resnet101', 'Resnet152')
        num_classes: 分类数量
        pretrained: 是否使用预训练权重

    Returns:
        配置好的ResNet模型
    """
    model_name = model_name.lower()

    if model_name == "resnet18":
        model = resnet18(pretrained=pretrained)
    elif model_name == "resnet34":
        model = resnet34(pretrained=pretrained)
    elif model_name == "resnet50":
        model = resnet50(pretrained=pretrained)
    elif model_name == "resnet101":
        model = resnet101(pretrained=pretrained)
    elif model_name == "resnet152":
        model = resnet152(pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # 修改最后的全连接层以匹配分类数量
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model