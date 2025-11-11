"""
模型推理示例
演示如何使用训练好的模型进行预测
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    TEMClassifierInference,
    TEMSegmentationInference,
    TEMGANInference,
    visualize_classification_results
)


def example_classification_inference():
    """分类模型推理示例"""
    print("=" * 50)
    print("示例1: TEM图像分类推理")
    print("=" * 50)

    # 模型路径
    model_path = 'outputs/models/classifier/best_classifier.pth'

    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"警告: 模型文件不存在: {model_path}")
        print("请先训练分类模型")
        return

    # 创建推理器
    classifier = TEMClassifierInference(model_path, device='cuda')

    # 测试图像路径
    test_image = 'data/test/sample_test_image.png'

    if not os.path.exists(test_image):
        print(f"警告: 测试图像不存在: {test_image}")
        print("请在 data/test/ 目录下放置测试图像")
        return

    # 定义类别名称（根据实际情况修改）
    class_names = [
        '奥氏体相',
        '马氏体相',
        '位错',
        '晶界',
        '其他'
    ]

    # 进行预测
    result = classifier.predict(test_image, class_names=class_names)

    # 打印结果
    print(f"\n预测结果:")
    print(f"  类别: {result['class_name']}")
    print(f"  置信度: {result['confidence']:.2%}")
    print(f"\n所有类别的概率:")
    for i, (name, prob) in enumerate(zip(class_names, result['probabilities'])):
        print(f"  {name}: {prob:.2%}")

    # 可视化结果
    output_dir = 'outputs/results/classification'
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'classification_result.png')

    visualize_classification_results(
        test_image,
        result,
        class_names=class_names,
        save_path=save_path
    )

    print(f"\n可视化结果已保存至: {save_path}")


def example_batch_classification():
    """批量分类示例"""
    print("\n" + "=" * 50)
    print("示例2: 批量TEM图像分类")
    print("=" * 50)

    model_path = 'outputs/models/classifier/best_classifier.pth'

    if not os.path.exists(model_path):
        print(f"警告: 模型文件不存在: {model_path}")
        return

    # 创建推理器
    classifier = TEMClassifierInference(model_path, device='cuda')

    # 测试图像目录
    test_dir = 'data/test'

    if not os.path.exists(test_dir):
        print(f"警告: 测试目录不存在: {test_dir}")
        return

    # 获取所有测试图像
    test_images = [os.path.join(test_dir, f) for f in os.listdir(test_dir)
                  if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

    if len(test_images) == 0:
        print(f"警告: 在 {test_dir} 中没有找到测试图像")
        return

    print(f"找到 {len(test_images)} 张测试图像")

    class_names = ['相A', '相B', '缺陷', '晶界', '其他']

    # 批量预测
    results = classifier.predict_batch(test_images, class_names=class_names)

    # 统计结果
    class_counts = {name: 0 for name in class_names}

    print("\n预测结果:")
    for img_path, result in zip(test_images, results):
        img_name = os.path.basename(img_path)
        class_name = result['class_name']
        confidence = result['confidence']

        print(f"  {img_name}: {class_name} ({confidence:.2%})")
        class_counts[class_name] += 1

    print("\n类别统计:")
    for name, count in class_counts.items():
        print(f"  {name}: {count} 张 ({count/len(test_images)*100:.1f}%)")


def example_segmentation_inference():
    """分割模型推理示例"""
    print("\n" + "=" * 50)
    print("示例3: TEM图像分割推理")
    print("=" * 50)

    model_path = 'outputs/models/segmentation/best_segmentation.pth'

    if not os.path.exists(model_path):
        print(f"警告: 模型文件不存在: {model_path}")
        print("请先训练分割模型")
        return

    # 创建推理器
    segmenter = TEMSegmentationInference(model_path, device='cuda')

    # 测试图像
    test_image = 'data/test/sample_test_image.png'

    if not os.path.exists(test_image):
        print(f"警告: 测试图像不存在: {test_image}")
        return

    # 进行分割并可视化
    output_dir = 'outputs/results/segmentation'
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'segmentation_result.png')

    segmenter.predict_and_visualize(
        test_image,
        save_path=save_path,
        threshold=0.5
    )

    print(f"分割结果已保存至: {save_path}")


def example_gan_inference():
    """GAN模型推理示例"""
    print("\n" + "=" * 50)
    print("示例4: GAN图像生成")
    print("=" * 50)

    # DCGAN示例
    dcgan_model_path = 'outputs/models/gan/dcgan_final.pth'

    if os.path.exists(dcgan_model_path):
        print("\n--- DCGAN图像生成 ---")

        # 创建推理器
        gan = TEMGANInference(dcgan_model_path, model_type='dcgan', device='cuda')

        # 生成随机TEM图像
        output_dir = 'outputs/results/gan'
        os.makedirs(output_dir, exist_ok=True)

        print("生成10张随机TEM图像...")
        generated_images = gan.generate_random(
            num_samples=10,
            save_dir=output_dir
        )

        print(f"生成的图像已保存至: {output_dir}")
    else:
        print(f"警告: DCGAN模型不存在: {dcgan_model_path}")

    # Pix2Pix示例
    pix2pix_model_path = 'outputs/models/pix2pix/pix2pix_final.pth'

    if os.path.exists(pix2pix_model_path):
        print("\n--- Pix2Pix图像转换 ---")

        # 创建推理器
        pix2pix = TEMGANInference(pix2pix_model_path, model_type='pix2pix', device='cuda')

        # 测试图像
        source_image = 'data/test/source_image.png'

        if os.path.exists(source_image):
            output_path = 'outputs/results/pix2pix/transformed_image.png'
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            print(f"转换图像: {source_image}")
            transformed = pix2pix.transform_image(source_image, save_path=output_path)

            print(f"转换结果已保存至: {output_path}")
        else:
            print(f"警告: 源图像不存在: {source_image}")
    else:
        print(f"警告: Pix2Pix模型不存在: {pix2pix_model_path}")


def main():
    """主函数"""
    print("\nTEM图像深度学习推理示例")
    print("=" * 50)

    # 运行各个示例
    example_classification_inference()
    example_batch_classification()
    example_segmentation_inference()
    example_gan_inference()

    print("\n所有推理示例运行完成!")


if __name__ == '__main__':
    main()
