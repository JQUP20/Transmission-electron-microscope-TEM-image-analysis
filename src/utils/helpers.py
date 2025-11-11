"""
辅助函数
包含数据集创建、可视化等工具
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import cv2


def create_label_file(image_dir: str, output_path: str,
                     default_label: int = 0) -> None:
    """
    创建标签文件模板

    Args:
        image_dir: 图像目录
        output_path: 输出JSON文件路径
        default_label: 默认标签
    """
    labels = {}
    for img_file in os.listdir(image_dir):
        if img_file.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            labels[img_file] = default_label

    with open(output_path, 'w') as f:
        json.dump(labels, f, indent=4)

    print(f"标签文件已创建: {output_path}")
    print(f"包含 {len(labels)} 张图像")


def visualize_training_history(history_path: str, save_path: str = None):
    """
    可视化训练历史

    Args:
        history_path: 训练历史JSON文件路径
        save_path: 保存路径
    """
    with open(history_path, 'r') as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('训练和验证损失')
    axes[0].legend()
    axes[0].grid(True)

    # 准确率/IoU曲线
    if 'train_acc' in history:
        axes[1].plot(history['train_acc'], label='Train Acc')
        axes[1].plot(history['val_acc'], label='Val Acc')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('训练和验证准确率')
    elif 'train_iou' in history:
        axes[1].plot(history['train_iou'], label='Train IoU')
        axes[1].plot(history['val_iou'], label='Val IoU')
        axes[1].set_ylabel('IoU')
        axes[1].set_title('训练和验证IoU')

    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史可视化已保存至: {save_path}")
    else:
        plt.show()

    plt.close()


def create_segmentation_mask(image_path: str, annotations: List[Dict],
                            output_path: str) -> None:
    """
    根据标注创建分割掩码

    Args:
        image_path: 原始图像路径
        annotations: 标注列表，每个包含 {'type': 'polygon/circle', 'points': [...]}
        output_path: 输出掩码路径
    """
    # 读取图像获取尺寸
    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    # 创建空掩码
    mask = np.zeros((h, w), dtype=np.uint8)

    # 绘制标注
    for ann in annotations:
        if ann['type'] == 'polygon':
            points = np.array(ann['points'], dtype=np.int32)
            cv2.fillPoly(mask, [points], 255)
        elif ann['type'] == 'circle':
            center = tuple(ann['center'])
            radius = ann['radius']
            cv2.circle(mask, center, radius, 255, -1)

    # 保存掩码
    cv2.imwrite(output_path, mask)
    print(f"掩码已保存至: {output_path}")


def split_dataset(data_dir: str, train_ratio: float = 0.7,
                 val_ratio: float = 0.15, test_ratio: float = 0.15,
                 seed: int = 42) -> Dict[str, List[str]]:
    """
    划分数据集

    Args:
        data_dir: 数据目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子

    Returns:
        划分结果字典
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "比例之和必须为1"

    # 获取所有图像文件
    image_files = []
    for f in os.listdir(data_dir):
        if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            image_files.append(f)

    # 随机打乱
    np.random.seed(seed)
    np.random.shuffle(image_files)

    # 计算划分点
    n = len(image_files)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    # 划分
    split = {
        'train': image_files[:train_end],
        'val': image_files[train_end:val_end],
        'test': image_files[val_end:]
    }

    print(f"数据集划分完成:")
    print(f"  训练集: {len(split['train'])} 张")
    print(f"  验证集: {len(split['val'])} 张")
    print(f"  测试集: {len(split['test'])} 张")

    return split


def save_split_info(split: Dict[str, List[str]], output_path: str):
    """
    保存数据集划分信息

    Args:
        split: 划分结果
        output_path: 输出JSON文件路径
    """
    with open(output_path, 'w') as f:
        json.dump(split, f, indent=4)
    print(f"划分信息已保存至: {output_path}")


def analyze_tem_image(image_path: str, save_path: str = None):
    """
    分析TEM图像的统计特性

    Args:
        image_path: 图像路径
        save_path: 保存路径
    """
    # 读取图像
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 统计信息
    mean = np.mean(image)
    std = np.std(image)
    min_val = np.min(image)
    max_val = np.max(image)

    # 创建可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 原始图像
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')

    # 直方图
    axes[0, 1].hist(image.ravel(), bins=256, range=(0, 256), color='blue', alpha=0.7)
    axes[0, 1].set_xlabel('像素值')
    axes[0, 1].set_ylabel('频数')
    axes[0, 1].set_title('灰度直方图')
    axes[0, 1].grid(True, alpha=0.3)

    # 统计信息文本
    stats_text = f"""
    统计信息:
    - 均值: {mean:.2f}
    - 标准差: {std:.2f}
    - 最小值: {min_val}
    - 最大值: {max_val}
    - 图像尺寸: {image.shape[1]} x {image.shape[0]}
    """
    axes[1, 0].text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center')
    axes[1, 0].axis('off')

    # 梯度图（边缘检测）
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.sqrt(sobelx**2 + sobely**2)

    axes[1, 1].imshow(gradient, cmap='hot')
    axes[1, 1].set_title('梯度幅值')
    axes[1, 1].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"分析结果已保存至: {save_path}")
    else:
        plt.show()

    plt.close()

    return {
        'mean': mean,
        'std': std,
        'min': min_val,
        'max': max_val,
        'shape': image.shape
    }


def batch_analyze_images(image_dir: str, output_dir: str):
    """
    批量分析图像

    Args:
        image_dir: 图像目录
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    stats_list = []
    for img_file in os.listdir(image_dir):
        if img_file.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            img_path = os.path.join(image_dir, img_file)
            save_path = os.path.join(output_dir, f'{os.path.splitext(img_file)[0]}_analysis.png')

            print(f"分析图像: {img_file}")
            stats = analyze_tem_image(img_path, save_path)
            stats['filename'] = img_file
            stats_list.append(stats)

    # 保存所有统计信息
    stats_file = os.path.join(output_dir, 'all_stats.json')
    with open(stats_file, 'w') as f:
        json.dump(stats_list, f, indent=4)

    print(f"\n批量分析完成，统计信息已保存至: {stats_file}")


def compare_predictions(original_image: np.ndarray,
                       ground_truth: np.ndarray,
                       prediction: np.ndarray,
                       save_path: str = None):
    """
    比较预测结果和真实标签

    Args:
        original_image: 原始图像
        ground_truth: 真实标签
        prediction: 预测结果
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(original_image, cmap='gray')
    axes[0].set_title('原始图像')
    axes[0].axis('off')

    axes[1].imshow(ground_truth, cmap='gray')
    axes[1].set_title('真实标签')
    axes[1].axis('off')

    axes[2].imshow(prediction, cmap='gray')
    axes[2].set_title('预测结果')
    axes[2].axis('off')

    # 差异图
    difference = np.abs(ground_truth.astype(float) - prediction.astype(float))
    axes[3].imshow(difference, cmap='hot')
    axes[3].set_title('差异图')
    axes[3].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"比较结果已保存至: {save_path}")
    else:
        plt.show()

    plt.close()
