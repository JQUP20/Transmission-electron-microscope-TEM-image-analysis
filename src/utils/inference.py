"""
推理脚本
用于使用训练好的模型进行预测
"""

import os
import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_classifier import get_classifier
from models.unet_segmentation import get_segmentation_model
from models.gan_simulator import Generator, Pix2PixGenerator


class TEMClassifierInference:
    """TEM图像分类推理器"""

    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化分类推理器

        Args:
            model_path: 模型权重路径
            device: 设备 ('cuda' 或 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint['config']

        self.model = get_classifier(
            model_type=config['model_type'],
            num_classes=config['num_classes'],
            input_channels=1
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        self.num_classes = config['num_classes']
        self.img_size = config['img_size']

        # 数据变换
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        print(f"分类模型加载成功，类别数: {self.num_classes}")

    def predict(self, image_path: str, class_names: List[str] = None) -> Dict:
        """
        预测图像类别

        Args:
            image_path: 图像路径
            class_names: 类别名称列表

        Returns:
            预测结果字典
        """
        # 加载图像
        image = Image.open(image_path).convert('L')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()

        # 构建结果
        result = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities.cpu().numpy()[0].tolist()
        }

        if class_names:
            result['class_name'] = class_names[predicted_class]

        return result

    def predict_batch(self, image_paths: List[str],
                     class_names: List[str] = None) -> List[Dict]:
        """批量预测"""
        results = []
        for img_path in image_paths:
            result = self.predict(img_path, class_names)
            results.append(result)
        return results


class TEMSegmentationInference:
    """TEM图像分割推理器"""

    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化分割推理器

        Args:
            model_path: 模型权重路径
            device: 设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint['config']

        self.model = get_segmentation_model(
            model_type=config['model_type'],
            n_channels=1,
            n_classes=config['n_classes']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        self.img_size = config['img_size']

        # 数据变换
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
        ])

        print(f"分割模型加载成功")

    def predict(self, image_path: str, threshold: float = 0.5) -> np.ndarray:
        """
        预测分割掩码

        Args:
            image_path: 图像路径
            threshold: 二值化阈值

        Returns:
            分割掩码 (0-255)
        """
        # 加载图像
        image = Image.open(image_path).convert('L')
        original_size = image.size

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            outputs = self.model(image_tensor)

            # 如果是多类别，选择第一个通道
            if outputs.shape[1] > 1:
                outputs = outputs[:, 0:1, :, :]

            # Sigmoid并二值化
            mask = torch.sigmoid(outputs)
            mask = (mask > threshold).float()

        # 转换为numpy并调整大小
        mask = mask.cpu().numpy()[0, 0]
        mask = (mask * 255).astype(np.uint8)

        # 调整回原始尺寸
        mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)

        return mask

    def predict_and_visualize(self, image_path: str, save_path: str = None,
                            threshold: float = 0.5):
        """
        预测并可视化结果

        Args:
            image_path: 图像路径
            save_path: 保存路径
            threshold: 阈值
        """
        # 加载原始图像
        original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        # 预测
        mask = self.predict(image_path, threshold)

        # 创建可视化
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title('原始图像')
        axes[0].axis('off')

        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('分割掩码')
        axes[1].axis('off')

        # 叠加显示
        overlay = original_image.copy()
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        overlay[mask > 0] = [0, 255, 0]  # 绿色覆盖
        axes[2].imshow(overlay)
        axes[2].set_title('叠加显示')
        axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"可视化结果已保存至: {save_path}")
        else:
            plt.show()

        plt.close()


class TEMGANInference:
    """TEM图像生成推理器"""

    def __init__(self, model_path: str, model_type: str = 'dcgan',
                 device: str = 'cuda'):
        """
        初始化GAN推理器

        Args:
            model_path: 模型权重路径
            model_type: 模型类型 ('dcgan' 或 'pix2pix')
            device: 设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint['config']

        if model_type == 'dcgan':
            self.generator = Generator(
                latent_dim=config['latent_dim'],
                img_channels=1,
                img_size=config['img_size']
            )
            self.generator.load_state_dict(checkpoint['generator_state_dict'])
            self.latent_dim = config['latent_dim']

        elif model_type == 'pix2pix':
            self.generator = Pix2PixGenerator(in_channels=1, out_channels=1)
            self.generator.load_state_dict(checkpoint['generator_state_dict'])
            self.img_size = config['img_size']

            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])

        self.generator.to(self.device)
        self.generator.eval()

        print(f"{model_type.upper()} 生成器加载成功")

    def generate_random(self, num_samples: int = 1,
                       save_dir: str = None) -> List[np.ndarray]:
        """
        生成随机TEM图像（DCGAN）

        Args:
            num_samples: 生成数量
            save_dir: 保存目录

        Returns:
            生成的图像列表
        """
        if self.model_type != 'dcgan':
            raise ValueError("随机生成仅支持DCGAN模型")

        generated_images = []

        with torch.no_grad():
            for i in range(num_samples):
                # 采样随机噪声
                z = torch.randn(1, self.latent_dim).to(self.device)

                # 生成图像
                fake_image = self.generator(z)

                # 转换为numpy
                fake_image = fake_image.cpu().numpy()[0, 0]
                fake_image = ((fake_image + 1) / 2 * 255).astype(np.uint8)

                generated_images.append(fake_image)

                # 保存
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, f'generated_{i + 1}.png')
                    cv2.imwrite(save_path, fake_image)

        return generated_images

    def transform_image(self, source_image_path: str,
                       save_path: str = None) -> np.ndarray:
        """
        转换图像（Pix2Pix）

        Args:
            source_image_path: 源图像路径
            save_path: 保存路径

        Returns:
            转换后的图像
        """
        if self.model_type != 'pix2pix':
            raise ValueError("图像转换仅支持Pix2Pix模型")

        # 加载源图像
        source_image = Image.open(source_image_path).convert('L')
        source_tensor = self.transform(source_image).unsqueeze(0).to(self.device)

        # 生成目标图像
        with torch.no_grad():
            generated = self.generator(source_tensor)

        # 转换为numpy
        generated = generated.cpu().numpy()[0, 0]
        generated = ((generated + 1) / 2 * 255).astype(np.uint8)

        # 保存
        if save_path:
            cv2.imwrite(save_path, generated)
            print(f"转换结果已保存至: {save_path}")

        return generated


def visualize_classification_results(image_path: str, result: Dict,
                                    class_names: List[str] = None,
                                    save_path: str = None):
    """
    可视化分类结果

    Args:
        image_path: 图像路径
        result: 预测结果
        class_names: 类别名称
        save_path: 保存路径
    """
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 显示图像
    ax1.imshow(image, cmap='gray')
    ax1.set_title('TEM图像')
    ax1.axis('off')

    # 显示概率分布
    probabilities = result['probabilities']
    x_labels = class_names if class_names else [f'Class {i}' for i in range(len(probabilities))]

    ax2.bar(range(len(probabilities)), probabilities)
    ax2.set_xlabel('类别')
    ax2.set_ylabel('概率')
    ax2.set_title(f'预测结果: {result.get("class_name", result["predicted_class"])}\n'
                  f'置信度: {result["confidence"]:.2%}')
    ax2.set_xticks(range(len(probabilities)))
    ax2.set_xticklabels(x_labels, rotation=45)
    ax2.set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化结果已保存至: {save_path}")
    else:
        plt.show()

    plt.close()
