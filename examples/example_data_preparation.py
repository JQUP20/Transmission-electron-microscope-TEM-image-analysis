"""
数据准备示例
演示如何准备和组织TEM图像数据集
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    create_label_file,
    split_dataset,
    save_split_info,
    analyze_tem_image,
    batch_analyze_images,
    visualize_training_history
)


def example_create_label_file():
    """创建标签文件示例"""
    print("=" * 50)
    print("示例1: 创建标签文件")
    print("=" * 50)

    # 假设我们有一些TEM图像在 data/raw 目录
    image_dir = 'data/raw'
    output_path = 'data/raw/labels.json'

    if not os.path.exists(image_dir):
        os.makedirs(image_dir, exist_ok=True)
        print(f"已创建目录: {image_dir}")
        print("请在此目录下放置TEM图像")
        return

    # 创建标签文件模板
    create_label_file(image_dir, output_path, default_label=0)

    print("\n标签文件已创建!")
    print(f"请编辑 {output_path} 为每张图像分配正确的标签")
    print("\n标签格式示例:")
    print('{')
    print('    "image1.png": 0,  # 相A')
    print('    "image2.png": 1,  # 相B')
    print('    "image3.png": 2,  # 缺陷')
    print('    ...')
    print('}')


def example_split_dataset():
    """数据集划分示例"""
    print("\n" + "=" * 50)
    print("示例2: 划分数据集")
    print("=" * 50)

    data_dir = 'data/raw'

    if not os.path.exists(data_dir):
        print(f"警告: 数据目录不存在: {data_dir}")
        return

    # 划分数据集
    split = split_dataset(
        data_dir,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )

    # 保存划分信息
    save_split_info(split, 'data/split_info.json')

    # 根据划分创建目录结构
    print("\n正在创建目录结构...")

    import shutil
    from pathlib import Path

    for split_name, files in split.items():
        split_dir = f'data/{split_name}'
        os.makedirs(split_dir, exist_ok=True)

        print(f"\n复制 {split_name} 文件...")
        for file in files:
            src = os.path.join(data_dir, file)
            dst = os.path.join(split_dir, file)

            if os.path.exists(src):
                shutil.copy2(src, dst)

    print("\n数据集划分完成!")
    print("目录结构:")
    print("  data/train/  - 训练集")
    print("  data/val/    - 验证集")
    print("  data/test/   - 测试集")


def example_analyze_image():
    """图像分析示例"""
    print("\n" + "=" * 50)
    print("示例3: TEM图像分析")
    print("=" * 50)

    # 分析单张图像
    image_path = 'data/raw/sample_tem_image.tif'

    if not os.path.exists(image_path):
        print(f"警告: 图像文件不存在: {image_path}")
        print("请在 data/raw/ 目录下放置TEM图像")
        return

    output_dir = 'outputs/visualizations'
    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir, 'image_analysis.png')

    print(f"分析图像: {image_path}")
    stats = analyze_tem_image(image_path, save_path=save_path)

    print("\n图像统计信息:")
    print(f"  均值: {stats['mean']:.2f}")
    print(f"  标准差: {stats['std']:.2f}")
    print(f"  最小值: {stats['min']}")
    print(f"  最大值: {stats['max']}")
    print(f"  尺寸: {stats['shape']}")


def example_batch_analyze():
    """批量图像分析示例"""
    print("\n" + "=" * 50)
    print("示例4: 批量TEM图像分析")
    print("=" * 50)

    image_dir = 'data/raw'
    output_dir = 'outputs/visualizations/batch_analysis'

    if not os.path.exists(image_dir):
        print(f"警告: 图像目录不存在: {image_dir}")
        return

    print(f"批量分析目录: {image_dir}")
    batch_analyze_images(image_dir, output_dir)

    print(f"\n批量分析完成!")
    print(f"结果保存在: {output_dir}")


def example_visualize_training():
    """训练历史可视化示例"""
    print("\n" + "=" * 50)
    print("示例5: 训练历史可视化")
    print("=" * 50)

    # 分类器训练历史
    classifier_history = 'outputs/models/classifier/training_history.json'
    if os.path.exists(classifier_history):
        print("可视化分类器训练历史...")
        visualize_training_history(
            classifier_history,
            save_path='outputs/visualizations/classifier_training_curves.png'
        )
    else:
        print(f"警告: 找不到训练历史文件: {classifier_history}")

    # 分割模型训练历史
    segmentation_history = 'outputs/models/segmentation/training_history.json'
    if os.path.exists(segmentation_history):
        print("可视化分割模型训练历史...")
        visualize_training_history(
            segmentation_history,
            save_path='outputs/visualizations/segmentation_training_curves.png'
        )
    else:
        print(f"警告: 找不到训练历史文件: {segmentation_history}")


def example_prepare_segmentation_data():
    """准备分割数据示例"""
    print("\n" + "=" * 50)
    print("示例6: 准备分割数据")
    print("=" * 50)

    print("\n分割任务需要图像和对应的掩码：")
    print("  1. 图像：原始TEM图像")
    print("  2. 掩码：标注的区域（二值图像）")

    print("\n目录结构示例：")
    print("  data/train/images/  - 训练图像")
    print("  data/train/masks/   - 训练掩码")
    print("  data/val/images/    - 验证图像")
    print("  data/val/masks/     - 验证掩码")

    # 创建目录结构
    dirs = [
        'data/train/images',
        'data/train/masks',
        'data/val/images',
        'data/val/masks',
        'data/test/images',
        'data/test/masks'
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)

    print("\n目录结构已创建!")

    print("\n掩码制作建议：")
    print("  1. 使用图像标注工具（如LabelMe, CVAT等）")
    print("  2. 标注感兴趣的区域（晶界、相界面、缺陷等）")
    print("  3. 导出为二值图像（0为背景，255为前景）")
    print("  4. 确保掩码和图像文件名相同")


def example_data_augmentation_preview():
    """数据增强预览"""
    print("\n" + "=" * 50)
    print("示例7: 数据增强预览")
    print("=" * 50)

    import cv2
    import matplotlib.pyplot as plt
    from torchvision import transforms
    from PIL import Image

    image_path = 'data/raw/sample_tem_image.tif'

    if not os.path.exists(image_path):
        print(f"警告: 图像文件不存在: {image_path}")
        return

    # 加载图像
    image = Image.open(image_path).convert('L')

    # 定义数据增强
    augmentations = {
        '原始': transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ]),
        '水平翻转': transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor()
        ]),
        '垂直翻转': transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor()
        ]),
        '旋转': transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.RandomRotation(30),
            transforms.ToTensor()
        ]),
        '亮度调整': transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ColorJitter(brightness=0.3),
            transforms.ToTensor()
        ]),
        '对比度调整': transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ColorJitter(contrast=0.3),
            transforms.ToTensor()
        ])
    }

    # 应用增强并可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for idx, (name, transform) in enumerate(augmentations.items()):
        augmented = transform(image)
        augmented = augmented.numpy()[0]

        axes[idx].imshow(augmented, cmap='gray')
        axes[idx].set_title(name)
        axes[idx].axis('off')

    plt.tight_layout()

    output_dir = 'outputs/visualizations'
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'augmentation_preview.png')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"数据增强预览已保存至: {save_path}")
    plt.close()


def main():
    """主函数"""
    print("\nTEM图像数据准备示例")
    print("=" * 50)

    # 运行各个示例
    example_create_label_file()
    example_split_dataset()
    example_analyze_image()
    example_batch_analyze()
    example_visualize_training()
    example_prepare_segmentation_data()
    example_data_augmentation_preview()

    print("\n所有数据准备示例运行完成!")


if __name__ == '__main__':
    main()
