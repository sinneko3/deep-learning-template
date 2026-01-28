# 深度学习实验项目

一个模块化的深度学习训练框架，支持MNIST和FashionMNIST数据集，以及多种模型架构。

## 特性

- **模块化架构**: 清晰的代码结构，易于扩展和维护
- **灵活配置**: 支持YAML配置文件和命令行参数
- **多数据集支持**: MNIST和FashionMNIST
- **多模型支持**: 自定义CNN和ResNet系列(18/34/50/101/152)
- **实验跟踪**: 集成SwanLab进行实验记录和可视化
- **可重复性**: 完整的随机种子设置
- **设备自适应**: 自动检测CUDA/MPS/CPU
- **早停机制**: 自动监控验证指标，连续3个epoch无提升时停止训练并保存最佳模型

## 目录结构

```
deep-learning/
├── config.yaml              # 项目配置文件
├── main.py                  # 主程序入口
├── src/                     # 源代码目录
│   ├── models/             # 模型定义
│   │   ├── mnist_cnn.py    # MNIST自定义CNN
│   │   └── resnet_factory.py # ResNet模型工厂
│   ├── data/               # 数据处理
│   │   └── dataloaders.py  # 数据加载器
│   ├── trainers/           # 训练器
│   │   └── early_stopping_trainer.py # 带早停的训练器
│   └── utils/              # 工具函数
│       ├── config_manager.py # 配置管理
│       ├── device.py        # 设备检测
│       ├── logging.py       # 日志记录
│       ├── model_checkpoint.py # 模型保存/加载
│       └── reproducibility.py # 可重复性设置
├── checkpoint/             # 模型检查点
├── logs/                   # 实验日志
└── pyproject.toml          # 项目依赖
```

## 安装

### 环境要求

- Python 3.12+
- uv (Python包管理器)

### 安装步骤

```bash
# 克隆项目
git clone <your-repo-url>
cd deep-learning

# 创建虚拟环境并安装依赖
uv sync
```

## 使用方法

### 基本使用

```bash
# 使用默认配置训练MNIST
python main.py

# 使用默认配置训练FashionMNIST
python main.py --dataset FashionMNIST --model Resnet50
```

### 命令行参数

```bash
# 查看所有可用参数
python main.py --help

# 常用参数示例
python main.py \
    --dataset FashionMNIST \
    --model Resnet18 \
    --batch-size 64 \
    --epochs 20 \
    --lr 0.001 \
    --experiment-name "my-experiment"
```

### 配置文件

编辑 `config.yaml` 文件来自定义配置：

```yaml
# 数据集配置
dataset:
  name: "MNIST"  # 可选: "MNIST", "FashionMNIST"
  batch_size: 256
  train_split: 55000
  val_split: 5000

# 模型配置
model:
  name: "ConvNet"  # MNIST: "ConvNet"; FashionMNIST: "Resnet18", "Resnet34", etc.
  num_classes: 10
  pretrained: true

# 训练配置
training:
  num_epochs: 10
  learning_rate: 0.0001
  optimizer: "Adam"
  seed: 42
  # 早停配置
  early_stopping:
    enabled: true
    patience: 3
    monitor_metric: "val/accuracy"
    mode: "max"  # "max" for accuracy, "min" for loss

# 实验配置
experiment:
  project_name: "MNIST-example"
  experiment_name: "PlainCNN"
  log_dir: "./logs"
  mode: "local"
```

## 数据集支持

### MNIST

- **模型**: 仅支持 `ConvNet` (自定义CNN)
- **输入**: 28x28 单通道图像
- **类别**: 10个数字类别 (0-9)

### FashionMNIST

- **模型**: 支持所有ResNet变体 (`Resnet18`, `Resnet34`, `Resnet50`, `Resnet101`, `Resnet152`)
- **输入**: 224x224 三通道图像 (自动转换)
- **类别**: 10个服装类别

## 实验跟踪

项目使用 [SwanLab](https://swanlab.cn/) 进行实验跟踪，支持：

- 实时损失和准确率监控
- 图像预览
- 超参数记录
- 本地模式运行（无需网络连接）

实验日志保存在 `./logs` 目录中。

## 示例命令

### MNIST训练

```bash
# 使用默认配置（包含早停）
python main.py

# 自定义配置
python main.py \
    --dataset MNIST \
    --model ConvNet \
    --batch-size 128 \
    --epochs 15 \
    --lr 0.001 \
    --experiment-name "mnist-custom"

# 禁用早停
python main.py --no-early-stopping
```

### FashionMNIST训练

```bash
# 使用ResNet18
python main.py \
    --dataset FashionMNIST \
    --model Resnet18 \
    --batch-size 32 \
    --epochs 10

# 使用ResNet50，自定义早停参数
python main.py \
    --dataset FashionMNIST \
    --model Resnet50 \
    --batch-size 16 \
    --epochs 20 \
    --lr 0.0001 \
    --patience 5 \
    --monitor-metric "val/loss" \
    --mode "min"
```

## 输出

- **最佳模型检查点**: 保存在 `./checkpoint/` 目录，文件名包含 `_best.pth`
- **实验日志**: 保存在 `./logs/` 目录
- **控制台输出**: 训练进度、验证结果和早停信息

## 扩展

### 添加新数据集

1. 在 `src/data/dataloaders.py` 中添加新的数据加载器函数
2. 在 `main.py` 的 `create_dataloaders` 函数中添加支持
3. 更新配置文件中的数据集选项

### 添加新模型

1. 在 `src/models/` 目录中创建新的模型文件
2. 在 `main.py` 的 `create_model` 函数中添加支持
3. 更新配置文件中的模型选项

### 添加新优化器

1. 在 `main.py` 的 `create_optimizer_and_criterion` 函数中添加支持
2. 更新配置文件中的优化器选项

## 故障排除

### 依赖问题

如果遇到依赖冲突，请确保使用 `uv sync` 而不是 `pip install`。

### CUDA/MPS问题

如果GPU不可用，程序会自动回退到CPU。可以通过 `--device cpu` 强制使用CPU。

### 内存不足

减少 `batch_size` 参数值以降低内存使用。

## 许可证

[MIT License](LICENSE)

## 贡献

欢迎提交Issue和Pull Request！