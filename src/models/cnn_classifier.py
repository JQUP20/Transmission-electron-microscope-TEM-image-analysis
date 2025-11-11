"""
CNN模型用于TEM图像分类
识别不同的晶体相、缺陷类型等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TEMClassifierCNN(nn.Module):
    """
    TEM图像分类器
    用于识别不同的晶体相、缺陷类型等
    """

    def __init__(self, num_classes: int = 5, input_channels: int = 1,
                 dropout_rate: float = 0.5):
        """
        初始化分类器

        Args:
            num_classes: 分类数量
            input_channels: 输入通道数 (1为灰度图)
            dropout_rate: Dropout比率
        """
        super(TEMClassifierCNN, self).__init__()

        self.num_classes = num_classes

        # 卷积层 1
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # 卷积层 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # 卷积层 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 卷积层 4
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        # 卷积层 5
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)

        # 池化层
        self.pool = nn.MaxPool2d(2, 2)

        # 全连接层
        # 假设输入图像为512x512，经过5次池化后为16x16
        self.fc1 = nn.Linear(512 * 16 * 16, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, num_classes)

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [batch_size, channels, height, width]

        Returns:
            分类logits [batch_size, num_classes]
        """
        # 卷积块 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 卷积块 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # 卷积块 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # 卷积块 4
        x = self.pool(F.relu(self.bn4(self.conv4(x))))

        # 卷积块 5
        x = self.pool(F.relu(self.bn5(self.conv5(x))))

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class TEMResNetClassifier(nn.Module):
    """
    基于ResNet的TEM图像分类器
    更深的网络结构，适用于复杂的微观结构识别
    """

    def __init__(self, num_classes: int = 5, input_channels: int = 1,
                 num_blocks: list = [2, 2, 2, 2]):
        """
        初始化ResNet分类器

        Args:
            num_classes: 分类数量
            input_channels: 输入通道数
            num_blocks: 每个阶段的残差块数量
        """
        super(TEMResNetClassifier, self).__init__()

        self.in_channels = 64

        # 初始卷积层
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7,
                              stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 残差层
        self.layer1 = self._make_layer(64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(512, num_blocks[3], stride=2)

        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int):
        """构建残差层"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [batch_size, channels, height, width]

        Returns:
            分类logits [batch_size, num_classes]
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


class AttentionBlock(nn.Module):
    """注意力模块"""

    def __init__(self, in_channels: int):
        super(AttentionBlock, self).__init__()

        self.query = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, height, width = x.size()

        # 查询、键、值
        query = self.query(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        key = self.key(x).view(batch_size, -1, height * width)
        value = self.value(x).view(batch_size, -1, height * width)

        # 注意力图
        attention = torch.bmm(query, key)
        attention = F.softmax(attention, dim=-1)

        # 应用注意力
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)

        # 残差连接
        out = self.gamma * out + x

        return out


class TEMAttentionClassifier(nn.Module):
    """
    带注意力机制的TEM图像分类器
    可以关注图像中的关键区域（如缺陷、相界面等）
    """

    def __init__(self, num_classes: int = 5, input_channels: int = 1):
        super(TEMAttentionClassifier, self).__init__()

        # 特征提取层
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # 注意力模块
        self.attention = AttentionBlock(256)

        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类器
        self.fc = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # 特征提取
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # 注意力机制
        x = self.attention(x)

        x = self.pool(F.relu(self.bn4(self.conv4(x))))

        # 全局平均池化
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)

        # 分类
        x = self.dropout(x)
        x = self.fc(x)

        return x


def get_classifier(model_type: str = 'cnn', num_classes: int = 5,
                   input_channels: int = 1) -> nn.Module:
    """
    获取分类器模型

    Args:
        model_type: 模型类型 ('cnn', 'resnet', 'attention')
        num_classes: 分类数量
        input_channels: 输入通道数

    Returns:
        分类器模型
    """
    if model_type == 'cnn':
        return TEMClassifierCNN(num_classes, input_channels)
    elif model_type == 'resnet':
        return TEMResNetClassifier(num_classes, input_channels)
    elif model_type == 'attention':
        return TEMAttentionClassifier(num_classes, input_channels)
    else:
        raise ValueError(f"未知的模型类型: {model_type}")
