"""
训练GAN模型
用于模拟TEM图像，预测不同条件下的微观结构变化
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
import numpy as np
from tqdm import tqdm
import json
from PIL import Image
from typing import Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gan_simulator import DCGAN, ConditionalGAN, Pix2Pix


class TEMGANDataset(Dataset):
    """TEM图像GAN数据集"""

    def __init__(self, image_dir: str, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_files = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('L')

        if self.transform:
            image = self.transform(image)

        return image


class Pix2PixDataset(Dataset):
    """Pix2Pix数据集（配对图像）"""

    def __init__(self, source_dir: str, target_dir: str, transform=None):
        self.source_dir = source_dir
        self.target_dir = target_dir
        self.transform = transform
        self.image_files = sorted(os.listdir(source_dir))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        source_path = os.path.join(self.source_dir, self.image_files[idx])
        target_path = os.path.join(self.target_dir, self.image_files[idx])

        source_img = Image.open(source_path).convert('L')
        target_img = Image.open(target_path).convert('L')

        if self.transform:
            seed = np.random.randint(2147483647)
            torch.manual_seed(seed)
            source_img = self.transform(source_img)
            torch.manual_seed(seed)
            target_img = self.transform(target_img)

        return source_img, target_img


def get_gan_transforms(img_size: int = 512):
    """获取GAN数据变换"""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    return transform


def train_dcgan(config: Dict):
    """训练DCGAN"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据加载
    transform = get_gan_transforms(config['img_size'])
    dataset = TEMGANDataset(config['data_dir'], transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # 创建模型
    gan = DCGAN(
        latent_dim=config['latent_dim'],
        img_channels=1,
        img_size=config['img_size']
    ).to(device)

    generator = gan.generator
    discriminator = gan.discriminator

    print(f"Generator参数量: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator参数量: {sum(p.numel() for p in discriminator.parameters()):,}")

    # 损失函数和优化器
    criterion = nn.BCELoss()
    optimizer_G = optim.Adam(
        generator.parameters(),
        lr=config['lr_g'],
        betas=(0.5, 0.999)
    )
    optimizer_D = optim.Adam(
        discriminator.parameters(),
        lr=config['lr_d'],
        betas=(0.5, 0.999)
    )

    # 固定噪声用于生成样本
    fixed_noise = torch.randn(16, config['latent_dim']).to(device)

    # 训练循环
    history = {'g_loss': [], 'd_loss': []}

    for epoch in range(config['num_epochs']):
        pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1}/{config["num_epochs"]}')

        for i, real_images in enumerate(pbar):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)

            # 真实和假标签
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # ==================== 训练判别器 ====================
            optimizer_D.zero_grad()

            # 真实图像
            real_outputs = discriminator(real_images)
            d_loss_real = criterion(real_outputs, real_labels)

            # 生成假图像
            z = torch.randn(batch_size, config['latent_dim']).to(device)
            fake_images = generator(z)
            fake_outputs = discriminator(fake_images.detach())
            d_loss_fake = criterion(fake_outputs, fake_labels)

            # 判别器总损失
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()

            # ==================== 训练生成器 ====================
            optimizer_G.zero_grad()

            # 生成图像并欺骗判别器
            z = torch.randn(batch_size, config['latent_dim']).to(device)
            fake_images = generator(z)
            fake_outputs = discriminator(fake_images)

            g_loss = criterion(fake_outputs, real_labels)
            g_loss.backward()
            optimizer_G.step()

            # 更新进度条
            pbar.set_postfix({
                'D_loss': f'{d_loss.item():.4f}',
                'G_loss': f'{g_loss.item():.4f}'
            })

        # 记录历史
        history['g_loss'].append(g_loss.item())
        history['d_loss'].append(d_loss.item())

        # 生成样本
        if (epoch + 1) % config['sample_interval'] == 0:
            generator.eval()
            with torch.no_grad():
                fake_samples = generator(fixed_noise)
                save_image(
                    fake_samples,
                    os.path.join(config['sample_dir'], f'epoch_{epoch + 1}.png'),
                    nrow=4,
                    normalize=True
                )
            generator.train()

        # 保存模型
        if (epoch + 1) % config['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'optimizer_G_state_dict': optimizer_G.state_dict(),
                'optimizer_D_state_dict': optimizer_D.state_dict(),
                'config': config
            }, os.path.join(config['save_dir'], f'dcgan_epoch_{epoch + 1}.pth'))

    # 保存最终模型
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'config': config
    }, os.path.join(config['save_dir'], 'dcgan_final.pth'))

    # 保存训练历史
    with open(os.path.join(config['save_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    print("\n训练完成!")


def train_pix2pix(config: Dict):
    """训练Pix2Pix"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据加载
    transform = get_gan_transforms(config['img_size'])
    dataset = Pix2PixDataset(
        config['source_dir'],
        config['target_dir'],
        transform=transform
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # 创建模型
    pix2pix = Pix2Pix(in_channels=1, out_channels=1).to(device)
    generator = pix2pix.generator
    discriminator = pix2pix.discriminator

    # 损失函数和优化器
    criterion_GAN = nn.BCELoss()
    criterion_L1 = nn.L1Loss()

    optimizer_G = optim.Adam(
        generator.parameters(),
        lr=config['lr_g'],
        betas=(0.5, 0.999)
    )
    optimizer_D = optim.Adam(
        discriminator.parameters(),
        lr=config['lr_d'],
        betas=(0.5, 0.999)
    )

    # 训练循环
    history = {'g_loss': [], 'd_loss': [], 'l1_loss': []}

    for epoch in range(config['num_epochs']):
        pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1}/{config["num_epochs"]}')

        for i, (source_images, target_images) in enumerate(pbar):
            batch_size = source_images.size(0)
            source_images = source_images.to(device)
            target_images = target_images.to(device)

            real_labels = torch.ones(batch_size, 1, 30, 30).to(device)  # PatchGAN输出
            fake_labels = torch.zeros(batch_size, 1, 30, 30).to(device)

            # ==================== 训练判别器 ====================
            optimizer_D.zero_grad()

            # 真实图像
            real_outputs = discriminator(source_images, target_images)
            d_loss_real = criterion_GAN(real_outputs, real_labels)

            # 生成假图像
            fake_images = generator(source_images)
            fake_outputs = discriminator(source_images, fake_images.detach())
            d_loss_fake = criterion_GAN(fake_outputs, fake_labels)

            d_loss = (d_loss_real + d_loss_fake) * 0.5
            d_loss.backward()
            optimizer_D.step()

            # ==================== 训练生成器 ====================
            optimizer_G.zero_grad()

            fake_images = generator(source_images)
            fake_outputs = discriminator(source_images, fake_images)

            g_loss_GAN = criterion_GAN(fake_outputs, real_labels)
            g_loss_L1 = criterion_L1(fake_images, target_images)

            g_loss = g_loss_GAN + config['lambda_l1'] * g_loss_L1
            g_loss.backward()
            optimizer_G.step()

            pbar.set_postfix({
                'D_loss': f'{d_loss.item():.4f}',
                'G_loss': f'{g_loss.item():.4f}',
                'L1_loss': f'{g_loss_L1.item():.4f}'
            })

        # 记录历史
        history['g_loss'].append(g_loss.item())
        history['d_loss'].append(d_loss.item())
        history['l1_loss'].append(g_loss_L1.item())

        # 保存样本
        if (epoch + 1) % config['sample_interval'] == 0:
            generator.eval()
            with torch.no_grad():
                fake_samples = generator(source_images[:8])
                comparison = torch.cat([
                    source_images[:8],
                    fake_samples,
                    target_images[:8]
                ], dim=0)
                save_image(
                    comparison,
                    os.path.join(config['sample_dir'], f'epoch_{epoch + 1}.png'),
                    nrow=8,
                    normalize=True
                )
            generator.train()

        # 保存模型
        if (epoch + 1) % config['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'config': config
            }, os.path.join(config['save_dir'], f'pix2pix_epoch_{epoch + 1}.pth'))

    # 保存最终模型
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'config': config
    }, os.path.join(config['save_dir'], 'pix2pix_final.pth'))

    with open(os.path.join(config['save_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    print("\n训练完成!")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='训练GAN模型')
    parser.add_argument('--model', type=str, default='dcgan',
                       choices=['dcgan', 'pix2pix'],
                       help='模型类型')
    args = parser.parse_args()

    if args.model == 'dcgan':
        config = {
            'data_dir': 'data/train',
            'img_size': 512,
            'latent_dim': 100,
            'batch_size': 8,
            'num_epochs': 200,
            'lr_g': 0.0002,
            'lr_d': 0.0002,
            'num_workers': 4,
            'save_dir': 'outputs/models/gan',
            'sample_dir': 'outputs/results/gan_samples',
            'save_interval': 20,
            'sample_interval': 5
        }
        os.makedirs(config['save_dir'], exist_ok=True)
        os.makedirs(config['sample_dir'], exist_ok=True)
        train_dcgan(config)

    elif args.model == 'pix2pix':
        config = {
            'source_dir': 'data/train/source',
            'target_dir': 'data/train/target',
            'img_size': 512,
            'batch_size': 4,
            'num_epochs': 200,
            'lr_g': 0.0002,
            'lr_d': 0.0002,
            'lambda_l1': 100,
            'num_workers': 4,
            'save_dir': 'outputs/models/pix2pix',
            'sample_dir': 'outputs/results/pix2pix_samples',
            'save_interval': 20,
            'sample_interval': 5
        }
        os.makedirs(config['save_dir'], exist_ok=True)
        os.makedirs(config['sample_dir'], exist_ok=True)
        train_pix2pix(config)


if __name__ == '__main__':
    main()
