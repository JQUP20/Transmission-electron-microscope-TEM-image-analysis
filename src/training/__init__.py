"""训练模块"""

from .train_classifier import train_classifier
from .train_segmentation import train_segmentation
from .train_gan import train_dcgan, train_pix2pix

__all__ = [
    'train_classifier',
    'train_segmentation',
    'train_dcgan',
    'train_pix2pix'
]
