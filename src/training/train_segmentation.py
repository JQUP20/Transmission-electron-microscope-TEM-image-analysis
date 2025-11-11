"""
训练分割模型
用于识别TEM图像中的晶界、相界面、缺陷区域等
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
from typing import Dict, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unet_segmentation import get_segmentation_model


class TEMSegmentationDataset(Dataset):
    """TEM图像分割数据集"""

    def __init__(self, image_dir: str, mask_dir: str, transform=None):
        """
        初始化数据集

        Args:
            image_dir: 图像目录
            mask_dir: 掩码目录
            transform: 数据增强
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.image_files = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        # 加载图像和掩码
        image = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        if self.transform:
            # 应用相同的变换到图像和掩码
            seed = np.random.randint(2147483647)

            torch.manual_seed(seed)
            image = self.transform(image)

            torch.manual_seed(seed)
            mask = self.transform(mask)

        return image, mask


def get_segmentation_transforms(img_size: int = 512):
    """获取分割数据增强"""
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    return train_transform, val_transform


class DiceLoss(nn.Module):
    """Dice损失函数"""

    def __init__(self, smooth: float = 1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        predictions = torch.sigmoid(predictions)

        # 展平
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        intersection = (predictions * targets).sum()
        dice = (2. * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )

        return 1 - dice


class CombinedLoss(nn.Module):
    """组合损失：BCE + Dice"""

    def __init__(self, bce_weight: float = 0.5):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, predictions, targets):
        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


def calculate_iou(predictions, targets, threshold: float = 0.5):
    """计算IoU（交并比）"""
    predictions = (torch.sigmoid(predictions) > threshold).float()
    targets = targets.float()

    intersection = (predictions * targets).sum()
    union = predictions.sum() + targets.sum() - intersection

    iou = (intersection + 1e-7) / (union + 1e-7)
    return iou.item()


def train_one_epoch(model: nn.Module, dataloader: DataLoader,
                   criterion: nn.Module, optimizer: optim.Optimizer,
                   device: torch.device) -> Tuple[float, float]:
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    running_iou = 0.0

    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)

        # 如果输出是多类别，选择第一个通道
        if outputs.shape[1] > 1:
            outputs = outputs[:, 0:1, :, :]

        loss = criterion(outputs, masks)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        iou = calculate_iou(outputs, masks)
        running_iou += iou

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'iou': f'{iou:.4f}'
        })

    epoch_loss = running_loss / len(dataloader)
    epoch_iou = running_iou / len(dataloader)

    return epoch_loss, epoch_iou


def validate(model: nn.Module, dataloader: DataLoader,
            criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    """验证模型"""
    model.eval()
    running_loss = 0.0
    running_iou = 0.0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)

            if outputs.shape[1] > 1:
                outputs = outputs[:, 0:1, :, :]

            loss = criterion(outputs, masks)

            running_loss += loss.item()
            iou = calculate_iou(outputs, masks)
            running_iou += iou

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'iou': f'{iou:.4f}'
            })

    val_loss = running_loss / len(dataloader)
    val_iou = running_iou / len(dataloader)

    return val_loss, val_iou


def train_segmentation(config: Dict):
    """训练分割模型"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建数据加载器
    train_transform, val_transform = get_segmentation_transforms(config['img_size'])

    train_dataset = TEMSegmentationDataset(
        config['train_image_dir'],
        config['train_mask_dir'],
        transform=train_transform
    )
    val_dataset = TEMSegmentationDataset(
        config['val_image_dir'],
        config['val_mask_dir'],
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
    model = get_segmentation_model(
        model_type=config['model_type'],
        n_channels=1,
        n_classes=config['n_classes']
    ).to(device)

    print(f"模型类型: {config['model_type']}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数和优化器
    criterion = CombinedLoss(bce_weight=0.5)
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
    best_val_iou = 0.0
    history = {
        'train_loss': [],
        'train_iou': [],
        'val_loss': [],
        'val_iou': []
    }

    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")
        print("-" * 50)

        # 训练
        train_loss, train_iou = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # 验证
        val_loss, val_iou = validate(model, val_loader, criterion, device)

        # 更新学习率
        scheduler.step(val_loss)

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)

        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        # 保存最佳模型
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'config': config
            }, os.path.join(config['save_dir'], 'best_segmentation.pth'))
            print(f"保存最佳模型 (Val IoU: {val_iou:.4f})")

        # 定期保存检查点
        if (epoch + 1) % config['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'config': config
            }, os.path.join(config['save_dir'], f'segmentation_epoch_{epoch + 1}.pth'))

    # 保存训练历史
    with open(os.path.join(config['save_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    print("\n训练完成!")
    print(f"最佳验证IoU: {best_val_iou:.4f}")


def main():
    """主函数"""
    config = {
        # 数据
        'train_image_dir': 'data/train/images',
        'train_mask_dir': 'data/train/masks',
        'val_image_dir': 'data/val/images',
        'val_mask_dir': 'data/val/masks',
        'img_size': 512,

        # 模型
        'model_type': 'attention_unet',  # 'unet', 'attention_unet', 'deeplabv3plus'
        'n_classes': 2,  # 二分类：背景和前景

        # 训练参数
        'batch_size': 4,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'num_workers': 4,

        # 保存
        'save_dir': 'outputs/models/segmentation',
        'save_interval': 10
    }

    # 创建保存目录
    os.makedirs(config['save_dir'], exist_ok=True)

    # 开始训练
    train_segmentation(config)


if __name__ == '__main__':
    main()
