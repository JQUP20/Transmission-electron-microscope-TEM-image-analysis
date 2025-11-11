"""
TEM图像预处理示例
演示如何使用预处理模块处理TEM图像
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import matplotlib.pyplot as plt
from src.preprocessing import TEMImagePreprocessor, load_tem_image, save_tem_image


def example_basic_preprocessing():
    """基础预处理示例"""
    print("=" * 50)
    print("示例1: 基础预处理")
    print("=" * 50)

    # 创建预处理器
    preprocessor = TEMImagePreprocessor(target_size=(512, 512))

    # 假设有一张TEM图像
    # 这里使用示例图像路径，请替换为实际路径
    image_path = 'data/raw/sample_tem_image.tif'

    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"警告: 图像文件不存在: {image_path}")
        print("请将TEM图像放在 data/raw/ 目录下")
        return

    # 加载图像
    image = load_tem_image(image_path)
    print(f"原始图像尺寸: {image.shape}")

    # 应用预处理管道
    processed = preprocessor.preprocess_pipeline(
        image,
        denoise_method='bilateral',  # 双边滤波去噪
        enhance_contrast=True,       # 对比度增强
        apply_clahe=True,           # 自适应直方图均衡化
        apply_sharpening=False      # 不应用锐化
    )

    print(f"处理后图像尺寸: {processed.shape}")

    # 保存结果
    output_dir = 'outputs/results/preprocessing'
    os.makedirs(output_dir, exist_ok=True)
    save_tem_image(processed, os.path.join(output_dir, 'preprocessed_basic.png'))

    # 可视化对比
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('原始图像')
    axes[0].axis('off')

    axes[1].imshow(processed, cmap='gray')
    axes[1].set_title('预处理后')
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_basic.png'), dpi=150)
    print(f"结果已保存至: {output_dir}")
    plt.close()


def example_different_denoise_methods():
    """不同去噪方法比较"""
    print("\n" + "=" * 50)
    print("示例2: 不同去噪方法比较")
    print("=" * 50)

    preprocessor = TEMImagePreprocessor(target_size=(512, 512))
    image_path = 'data/raw/sample_tem_image.tif'

    if not os.path.exists(image_path):
        print(f"警告: 图像文件不存在: {image_path}")
        return

    image = load_tem_image(image_path)

    # 应用不同的去噪方法
    denoised_bilateral = preprocessor.denoise_bilateral(image)
    denoised_nlm = preprocessor.denoise_nlm(image)
    denoised_tv = preprocessor.denoise_tv(image)

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(denoised_bilateral, cmap='gray')
    axes[0, 1].set_title('双边滤波')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(denoised_nlm, cmap='gray')
    axes[1, 0].set_title('非局部均值')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(denoised_tv, cmap='gray')
    axes[1, 1].set_title('全变分去噪')
    axes[1, 1].axis('off')

    plt.tight_layout()

    output_dir = 'outputs/results/preprocessing'
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'denoise_comparison.png'), dpi=150)
    print(f"去噪方法比较已保存至: {output_dir}")
    plt.close()


def example_enhancement_methods():
    """不同增强方法比较"""
    print("\n" + "=" * 50)
    print("示例3: 不同增强方法比较")
    print("=" * 50)

    preprocessor = TEMImagePreprocessor(target_size=(512, 512))
    image_path = 'data/raw/sample_tem_image.tif'

    if not os.path.exists(image_path):
        print(f"警告: 图像文件不存在: {image_path}")
        return

    image = load_tem_image(image_path)
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 应用不同的增强方法
    hist_eq = preprocessor.histogram_equalization(image)
    clahe = preprocessor.adaptive_histogram_equalization(image)
    contrast = preprocessor.enhance_contrast(image, alpha=1.5)
    gamma = preprocessor.gamma_correction(image, gamma=0.7)

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(hist_eq, cmap='gray')
    axes[0, 1].set_title('直方图均衡化')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(clahe, cmap='gray')
    axes[0, 2].set_title('自适应直方图均衡化')
    axes[0, 2].axis('off')

    axes[1, 0].imshow(contrast, cmap='gray')
    axes[1, 0].set_title('对比度增强')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(gamma, cmap='gray')
    axes[1, 1].set_title('伽马校正 (γ=0.7)')
    axes[1, 1].axis('off')

    # 锐化
    sharpened = preprocessor.unsharp_masking(image, amount=1.0)
    axes[1, 2].imshow(sharpened, cmap='gray')
    axes[1, 2].set_title('锐化增强')
    axes[1, 2].axis('off')

    plt.tight_layout()

    output_dir = 'outputs/results/preprocessing'
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'enhancement_comparison.png'), dpi=150)
    print(f"增强方法比较已保存至: {output_dir}")
    plt.close()


def example_batch_preprocessing():
    """批量预处理示例"""
    print("\n" + "=" * 50)
    print("示例4: 批量预处理")
    print("=" * 50)

    preprocessor = TEMImagePreprocessor(target_size=(512, 512))

    # 输入和输出目录
    input_dir = 'data/raw'
    output_dir = 'data/processed'
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有TEM图像
    image_files = [f for f in os.listdir(input_dir)
                  if f.endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]

    if len(image_files) == 0:
        print(f"警告: 在 {input_dir} 中没有找到图像文件")
        return

    print(f"找到 {len(image_files)} 张图像")

    # 批量处理
    for i, img_file in enumerate(image_files, 1):
        print(f"处理 ({i}/{len(image_files)}): {img_file}")

        # 加载图像
        img_path = os.path.join(input_dir, img_file)
        image = load_tem_image(img_path)

        # 预处理
        processed = preprocessor.preprocess_pipeline(
            image,
            denoise_method='bilateral',
            enhance_contrast=True,
            apply_clahe=True
        )

        # 保存
        output_path = os.path.join(output_dir, f'processed_{img_file}')
        save_tem_image(processed, output_path)

    print(f"\n批量预处理完成! 结果保存在: {output_dir}")


def main():
    """主函数"""
    print("\nTEM图像预处理示例")
    print("=" * 50)

    # 运行各个示例
    example_basic_preprocessing()
    example_different_denoise_methods()
    example_enhancement_methods()
    example_batch_preprocessing()

    print("\n所有示例运行完成!")


if __name__ == '__main__':
    main()
