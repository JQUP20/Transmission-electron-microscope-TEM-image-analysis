"""深度学习模型模块"""

from .cnn_classifier import (
    TEMClassifierCNN,
    TEMResNetClassifier,
    TEMAttentionClassifier,
    get_classifier
)

from .unet_segmentation import (
    UNet,
    AttentionUNet,
    DeepLabV3Plus,
    get_segmentation_model
)

from .gan_simulator import (
    DCGAN,
    ConditionalGAN,
    Pix2Pix,
    Generator,
    Discriminator,
    get_gan_model
)

__all__ = [
    'TEMClassifierCNN',
    'TEMResNetClassifier',
    'TEMAttentionClassifier',
    'get_classifier',
    'UNet',
    'AttentionUNet',
    'DeepLabV3Plus',
    'get_segmentation_model',
    'DCGAN',
    'ConditionalGAN',
    'Pix2Pix',
    'Generator',
    'Discriminator',
    'get_gan_model'
]
