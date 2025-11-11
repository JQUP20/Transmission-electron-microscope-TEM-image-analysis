"""
训练CNN分类器
用于识别TEM图像中的不同相、缺陷类型等
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import json
from PIL import Image
from typing import Dict, List, Tuple

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_classifier import get_classifier


class TEMDataset(Dataset):
    """TEM图像数据集"""

    def __init__(self, image_dir: str, labels_file: str, transform=None):
        """
        初始化数据集

        Args:
            image_dir: 图像目录
            labels_file: 标签文件（JSON格式）
            transform: 数据增强
        """
        self.image_dir = image_dir
        self.transform = transform

        # 加载标签
        with open(labels_file, 'r') as f:
            self.data = json.load(f)

        self.image_paths = list(self.data.keys())
        self.labels = [self.data[path] for path in self.image_paths]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_paths[idx])
        image = Image.open(img_path).convert('L')  # 转换为灰度图

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label


def get_data_transforms(img_size: int = 512):
    """
    获取数据增强变换

    Args:
        img_size: 图像尺寸

    Returns:
        训练和验证的数据变换
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return train_transform, val_transform


def train_one_epoch(model: nn.Module, dataloader: DataLoader,
                   criterion: nn.Module, optimizer: optim.Optimizer,
                   device: torch.device) -> Tuple[float, float]:
    """
    训练一个epoch

    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备

    Returns:
        平均损失和准确率
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc


def validate(model: nn.Module, dataloader: DataLoader,
            criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    """
    验证模型

    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        device: 设备

    Returns:
        平均损失和准确率
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

    val_loss = running_loss / len(dataloader)
    val_acc = 100 * correct / total

    return val_loss, val_acc


def train_classifier(config: Dict):
    """
    训练分类器

    Args:
        config: 训练配置
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建数据加载器
    train_transform, val_transform = get_data_transforms(config['img_size'])

    train_dataset = TEMDataset(
        config['train_dir'],
        config['train_labels'],
        transform=train_transform
    )
    val_dataset = TEMDataset(
        config['val_dir'],
        config['val_labels'],
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # 创建模型
    model = get_classifier(
        model_type=config['model_type'],
        num_classes=config['num_classes'],
        input_channels=1
    ).to(device)

    print(f"模型类型: {config['model_type']}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )

    # 训练循环
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")
        print("-" * 50)

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # 更新学习率
        scheduler.step(val_loss)

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, os.path.join(config['save_dir'], 'best_classifier.pth'))
            print(f"保存最佳模型 (Val Acc: {val_acc:.2f}%)")

        # 定期保存检查点
        if (epoch + 1) % config['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, os.path.join(config['save_dir'], f'classifier_epoch_{epoch + 1}.pth'))

    # 保存训练历史
    with open(os.path.join(config['save_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    print("\n训练完成!")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")


def main():
    """主函数"""
    # 训练配置
    config = {
        # 数据
        'train_dir': 'data/train',
        'train_labels': 'data/train/labels.json',
        'val_dir': 'data/val',
        'val_labels': 'data/val/labels.json',
        'img_size': 512,

        # 模型
        'model_type': 'resnet',  # 'cnn', 'resnet', 'attention'
        'num_classes': 5,  # 根据实际分类数量调整

        # 训练参数
        'batch_size': 8,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'num_workers': 4,

        # 保存
        'save_dir': 'outputs/models/classifier',
        'save_interval': 10
    }

    # 创建保存目录
    os.makedirs(config['save_dir'], exist_ok=True)

    # 开始训练
    train_classifier(config)


if __name__ == '__main__':
    main()
