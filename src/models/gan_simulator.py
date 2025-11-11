"""
GAN模型用于TEM图像模拟
预测不同条件下的微观结构变化
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    生成器网络
    从随机噪声或条件输入生成TEM图像
    """

    def __init__(self, latent_dim: int = 100, img_channels: int = 1,
                 img_size: int = 512, condition_dim: int = 0):
        """
        初始化生成器

        Args:
            latent_dim: 潜在空间维度
            img_channels: 图像通道数
            img_size: 图像尺寸
            condition_dim: 条件向量维度（0表示无条件GAN）
        """
        super(Generator, self).__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.img_channels = img_channels
        self.img_size = img_size

        # 计算初始特征图尺寸
        self.init_size = img_size // 32  # 512 -> 16

        # 输入维度
        input_dim = latent_dim + condition_dim

        # 线性层：从潜在空间到特征图
        self.fc = nn.Linear(input_dim, 512 * self.init_size * self.init_size)

        # 上采样卷积层
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(512),

            # 16x16 -> 32x32
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 -> 64x64
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 64x64 -> 128x128
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 128x128 -> 256x256
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # 256x256 -> 512x512
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            # 输出层
            nn.Conv2d(32, img_channels, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, z, conditions=None):
        """
        前向传播

        Args:
            z: 潜在向量 [batch_size, latent_dim]
            conditions: 条件向量 [batch_size, condition_dim] (可选)

        Returns:
            生成的图像 [batch_size, img_channels, img_size, img_size]
        """
        # 拼接条件向量
        if conditions is not None:
            z = torch.cat([z, conditions], dim=1)

        # 线性变换
        x = self.fc(z)
        x = x.view(x.size(0), 512, self.init_size, self.init_size)

        # 上采样生成图像
        img = self.conv_blocks(x)

        return img


class Discriminator(nn.Module):
    """
    判别器网络
    判断图像是真实TEM图像还是生成的图像
    """

    def __init__(self, img_channels: int = 1, img_size: int = 512,
                 condition_dim: int = 0):
        """
        初始化判别器

        Args:
            img_channels: 图像通道数
            img_size: 图像尺寸
            condition_dim: 条件向量维度
        """
        super(Discriminator, self).__init__()

        self.img_channels = img_channels
        self.condition_dim = condition_dim

        # 卷积层
        self.conv_blocks = nn.Sequential(
            # 512x512 -> 256x256
            nn.Conv2d(img_channels, 32, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # 256x256 -> 128x128
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # 128x128 -> 64x64
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 64x64 -> 32x32
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 -> 16x16
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 计算展平后的维度
        self.feature_size = 512 * (img_size // 32) * (img_size // 32)

        # 全连接层
        fc_input_dim = self.feature_size + condition_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_input_dim, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 1),
            nn.Sigmoid()
        )

    def forward(self, img, conditions=None):
        """
        前向传播

        Args:
            img: 输入图像 [batch_size, img_channels, img_size, img_size]
            conditions: 条件向量 [batch_size, condition_dim] (可选)

        Returns:
            判别结果 [batch_size, 1]
        """
        # 卷积特征提取
        x = self.conv_blocks(img)
        x = x.view(x.size(0), -1)

        # 拼接条件向量
        if conditions is not None:
            x = torch.cat([x, conditions], dim=1)

        # 判别
        validity = self.fc(x)

        return validity


class DCGAN(nn.Module):
    """
    深度卷积生成对抗网络（DCGAN）
    用于TEM图像生成和模拟
    """

    def __init__(self, latent_dim: int = 100, img_channels: int = 1,
                 img_size: int = 512):
        super(DCGAN, self).__init__()

        self.generator = Generator(latent_dim, img_channels, img_size)
        self.discriminator = Discriminator(img_channels, img_size)

    def forward(self, z):
        return self.generator(z)


class ConditionalGAN(nn.Module):
    """
    条件生成对抗网络（cGAN）
    可以根据条件（如材料参数、处理条件等）生成特定的TEM图像
    """

    def __init__(self, latent_dim: int = 100, img_channels: int = 1,
                 img_size: int = 512, condition_dim: int = 10):
        """
        初始化条件GAN

        Args:
            latent_dim: 潜在空间维度
            img_channels: 图像通道数
            img_size: 图像尺寸
            condition_dim: 条件向量维度（如温度、压力等参数）
        """
        super(ConditionalGAN, self).__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim

        self.generator = Generator(latent_dim, img_channels, img_size, condition_dim)
        self.discriminator = Discriminator(img_channels, img_size, condition_dim)

    def forward(self, z, conditions):
        return self.generator(z, conditions)


class Pix2PixGenerator(nn.Module):
    """
    Pix2Pix生成器 (U-Net结构)
    用于图像到图像的转换（如从低质量TEM图像生成高质量图像）
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super(Pix2PixGenerator, self).__init__()

        # 编码器
        self.down1 = self._down_block(in_channels, 64, normalize=False)
        self.down2 = self._down_block(64, 128)
        self.down3 = self._down_block(128, 256)
        self.down4 = self._down_block(256, 512)
        self.down5 = self._down_block(512, 512)
        self.down6 = self._down_block(512, 512)
        self.down7 = self._down_block(512, 512)
        self.down8 = self._down_block(512, 512, normalize=False)

        # 解码器
        self.up1 = self._up_block(512, 512, dropout=True)
        self.up2 = self._up_block(1024, 512, dropout=True)
        self.up3 = self._up_block(1024, 512, dropout=True)
        self.up4 = self._up_block(1024, 512)
        self.up5 = self._up_block(1024, 256)
        self.up6 = self._up_block(512, 128)
        self.up7 = self._up_block(256, 64)

        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, out_channels, 3, padding=1),
            nn.Tanh()
        )

    def _down_block(self, in_channels, out_channels, normalize=True):
        layers = [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        return nn.Sequential(*layers)

    def _up_block(self, in_channels, out_channels, dropout=False):
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 编码
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # 解码（带跳跃连接）
        u1 = self.up1(d8)
        u2 = self.up2(torch.cat([u1, d7], 1))
        u3 = self.up3(torch.cat([u2, d6], 1))
        u4 = self.up4(torch.cat([u3, d5], 1))
        u5 = self.up5(torch.cat([u4, d4], 1))
        u6 = self.up6(torch.cat([u5, d3], 1))
        u7 = self.up7(torch.cat([u6, d2], 1))

        return self.final(torch.cat([u7, d1], 1))


class Pix2PixDiscriminator(nn.Module):
    """
    Pix2Pix判别器 (PatchGAN)
    判断图像块是否真实
    """

    def __init__(self, in_channels: int = 2):
        super(Pix2PixDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, 4, padding=1),
            nn.Sigmoid()
        )

    def forward(self, img_A, img_B):
        # 拼接输入和目标图像
        img_input = torch.cat([img_A, img_B], 1)
        return self.model(img_input)


class Pix2Pix(nn.Module):
    """
    Pix2Pix网络
    用于TEM图像的条件生成（如超分辨率、降噪、风格转换等）
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super(Pix2Pix, self).__init__()

        self.generator = Pix2PixGenerator(in_channels, out_channels)
        self.discriminator = Pix2PixDiscriminator(in_channels + out_channels)

    def forward(self, x):
        return self.generator(x)


def get_gan_model(model_type: str = 'dcgan', **kwargs):
    """
    获取GAN模型

    Args:
        model_type: 模型类型 ('dcgan', 'cgan', 'pix2pix')
        **kwargs: 模型参数

    Returns:
        GAN模型
    """
    if model_type == 'dcgan':
        return DCGAN(**kwargs)
    elif model_type == 'cgan':
        return ConditionalGAN(**kwargs)
    elif model_type == 'pix2pix':
        return Pix2Pix(**kwargs)
    else:
        raise ValueError(f"未知的模型类型: {model_type}")
