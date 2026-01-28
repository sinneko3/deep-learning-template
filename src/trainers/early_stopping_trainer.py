import torch
import swanlab
from typing import Dict, Any


class EarlyStoppingTrainer:
    """
    带有早停机制和最佳模型保存的训练器
    如果指标（如准确率）连续3个epoch没有提升，则触发早停
    """

    def __init__(
        self,
        model,
        device,
        optimizer,
        criterion,
        patience: int = 3,
        monitor_metric: str = "val/accuracy",
        mode: str = "max"  # "max" for accuracy, "min" for loss
    ):
        self.model = model
        self.device = device
        self.optimizer = optimizer
        self.criterion = criterion
        self.patience = patience
        self.monitor_metric = monitor_metric
        self.mode = mode

        # 早停相关状态
        self.best_score = None
        self.epochs_without_improvement = 0
        self.early_stop = False

        # 最佳模型状态字典
        self.best_model_state = None

    def _is_better(self, current_score: float) -> bool:
        """判断当前分数是否更好"""
        if self.best_score is None:
            return True

        if self.mode == "max":
            return current_score > self.best_score
        else:  # mode == "min"
            return current_score < self.best_score

    def _save_best_model(self):
        """保存最佳模型状态"""
        self.best_model_state = self.model.state_dict()
        print(f"Best model saved! {self.monitor_metric}: {self.best_score:.4f}")

    def train_epoch(self, train_loader, epoch, num_epochs, log_interval=20):
        """
        训练一个epoch
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for iter, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if iter % log_interval == 0:
                print(f'Epoch [{epoch}/{num_epochs}], Iteration [{iter + 1}/{len(train_loader)}], Loss: {loss.item():.4f}')
                swanlab.log({"train/loss": loss.item()})

        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        return avg_loss, accuracy

    def validate(self, val_loader, epoch):
        """
        验证模型并检查早停条件
        """
        self.model.eval()
        correct = 0
        total = 0
        total_loss = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        avg_loss = total_loss / len(val_loader)

        # 根据监控指标选择分数
        if self.monitor_metric == "val/accuracy":
            current_score = accuracy
        elif self.monitor_metric == "val/loss":
            current_score = avg_loss
        else:
            # 默认使用准确率
            current_score = accuracy

        # 检查是否需要更新最佳模型
        if self._is_better(current_score):
            self.best_score = current_score
            self.epochs_without_improvement = 0
            self._save_best_model()
        else:
            self.epochs_without_improvement += 1
            if self.epochs_without_improvement >= self.patience:
                self.early_stop = True
                print(f"Early stopping triggered after {self.patience} epochs without improvement!")

        # 记录指标
        swanlab.log({
            "val/accuracy": accuracy,
            "val/loss": avg_loss
        }, step=epoch)

        return avg_loss, accuracy

    def load_best_model(self):
        """加载最佳模型状态"""
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("Loaded best model!")
        else:
            print("No best model saved yet!")