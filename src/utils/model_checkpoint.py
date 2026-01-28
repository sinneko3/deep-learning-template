import os
import torch


def save_checkpoint(model, checkpoint_dir="checkpoint", filename="latest_checkpoint.pth"):
    """
    保存模型检查点

    Args:
        model: 要保存的模型
        checkpoint_dir: 检查点目录
        filename: 文件名
    """
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save(model.state_dict(), checkpoint_path)
    return checkpoint_path


def load_checkpoint(model, checkpoint_path, device="cpu"):
    """
    加载模型检查点

    Args:
        model: 要加载权重的模型
        checkpoint_path: 检查点路径
        device: 设备

    Returns:
        加载了权重的模型
    """
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"Warning: Checkpoint {checkpoint_path} not found!")

    return model