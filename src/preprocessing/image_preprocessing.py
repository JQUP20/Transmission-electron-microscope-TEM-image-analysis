"""
TEM图像预处理模块
包含去噪、图像增强、直方图均衡化、对比度提升等功能
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from skimage import exposure, restoration
from scipy import ndimage


class TEMImagePreprocessor:
    """TEM图像预处理器"""

    def __init__(self, target_size: Tuple[int, int] = (512, 512)):
        """
        初始化预处理器

        Args:
            target_size: 目标图像尺寸 (height, width)
        """
        self.target_size = target_size

    def denoise_bilateral(self, image: np.ndarray, d: int = 9,
                         sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """
        双边滤波去噪，保留边缘信息

        Args:
            image: 输入图像
            d: 滤波直径
            sigma_color: 颜色空间标准差
            sigma_space: 坐标空间标准差

        Returns:
            去噪后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        denoised = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        return denoised

    def denoise_nlm(self, image: np.ndarray, h: float = 10,
                    template_window_size: int = 7,
                    search_window_size: int = 21) -> np.ndarray:
        """
        非局部均值去噪 (Non-Local Means)

        Args:
            image: 输入图像
            h: 滤波强度
            template_window_size: 模板窗口大小
            search_window_size: 搜索窗口大小

        Returns:
            去噪后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        denoised = cv2.fastNlMeansDenoising(
            image, None, h, template_window_size, search_window_size
        )
        return denoised

    def denoise_tv(self, image: np.ndarray, weight: float = 0.1) -> np.ndarray:
        """
        全变分去噪 (Total Variation Denoising)
        适用于保留边缘的同时去除噪声

        Args:
            image: 输入图像
            weight: 去噪权重

        Returns:
            去噪后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 归一化到0-1
        image_norm = image.astype(np.float32) / 255.0
        denoised = restoration.denoise_tv_chambolle(image_norm, weight=weight)
        denoised = (denoised * 255).astype(np.uint8)
        return denoised

    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        直方图均衡化，增强图像对比度

        Args:
            image: 输入图像

        Returns:
            均衡化后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        equalized = cv2.equalizeHist(image)
        return equalized

    def adaptive_histogram_equalization(self, image: np.ndarray,
                                       clip_limit: float = 2.0,
                                       tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        自适应直方图均衡化 (CLAHE)

        Args:
            image: 输入图像
            clip_limit: 对比度限制
            tile_grid_size: 网格大小

        Returns:
            均衡化后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        equalized = clahe.apply(image)
        return equalized

    def enhance_contrast(self, image: np.ndarray,
                        alpha: float = 1.5, beta: int = 0) -> np.ndarray:
        """
        对比度增强

        Args:
            image: 输入图像
            alpha: 对比度增益 (1.0-3.0)
            beta: 亮度增益 (0-100)

        Returns:
            增强后的图像
        """
        enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return enhanced

    def gamma_correction(self, image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """
        伽马校正

        Args:
            image: 输入图像
            gamma: 伽马值 (<1 变亮, >1 变暗)

        Returns:
            校正后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 归一化到0-1
        image_norm = image.astype(np.float32) / 255.0
        corrected = exposure.adjust_gamma(image_norm, gamma)
        corrected = (corrected * 255).astype(np.uint8)
        return corrected

    def unsharp_masking(self, image: np.ndarray,
                       kernel_size: Tuple[int, int] = (5, 5),
                       sigma: float = 1.0, amount: float = 1.0,
                       threshold: int = 0) -> np.ndarray:
        """
        锐化增强 (Unsharp Masking)

        Args:
            image: 输入图像
            kernel_size: 高斯核大小
            sigma: 高斯核标准差
            amount: 锐化强度
            threshold: 阈值

        Returns:
            锐化后的图像
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 高斯模糊
        blurred = cv2.GaussianBlur(image, kernel_size, sigma)
        # 锐化
        sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)

        # 应用阈值
        if threshold > 0:
            low_contrast_mask = np.abs(image - blurred) < threshold
            sharpened = np.where(low_contrast_mask, image, sharpened)

        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        归一化图像到0-255范围

        Args:
            image: 输入图像

        Returns:
            归一化后的图像
        """
        normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        return normalized.astype(np.uint8)

    def resize(self, image: np.ndarray,
               size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        调整图像尺寸

        Args:
            image: 输入图像
            size: 目标尺寸，如果为None则使用默认target_size

        Returns:
            调整尺寸后的图像
        """
        if size is None:
            size = self.target_size

        resized = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        return resized

    def preprocess_pipeline(self, image: np.ndarray,
                          denoise_method: str = 'bilateral',
                          enhance_contrast: bool = True,
                          apply_clahe: bool = True,
                          apply_sharpening: bool = False,
                          gamma: Optional[float] = None) -> np.ndarray:
        """
        完整的预处理管道

        Args:
            image: 输入图像
            denoise_method: 去噪方法 ('bilateral', 'nlm', 'tv', 'none')
            enhance_contrast: 是否增强对比度
            apply_clahe: 是否应用自适应直方图均衡化
            apply_sharpening: 是否应用锐化
            gamma: 伽马校正值，None表示不应用

        Returns:
            预处理后的图像
        """
        processed = image.copy()

        # 转换为灰度图
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        # 1. 去噪
        if denoise_method == 'bilateral':
            processed = self.denoise_bilateral(processed)
        elif denoise_method == 'nlm':
            processed = self.denoise_nlm(processed)
        elif denoise_method == 'tv':
            processed = self.denoise_tv(processed)

        # 2. 对比度增强
        if enhance_contrast:
            processed = self.enhance_contrast(processed, alpha=1.3, beta=10)

        # 3. 自适应直方图均衡化
        if apply_clahe:
            processed = self.adaptive_histogram_equalization(processed)

        # 4. 伽马校正
        if gamma is not None:
            processed = self.gamma_correction(processed, gamma)

        # 5. 锐化
        if apply_sharpening:
            processed = self.unsharp_masking(processed, amount=0.5)

        # 6. 归一化
        processed = self.normalize(processed)

        # 7. 调整尺寸
        processed = self.resize(processed)

        return processed

    def batch_preprocess(self, images: list, **kwargs) -> list:
        """
        批量预处理图像

        Args:
            images: 图像列表
            **kwargs: 传递给preprocess_pipeline的参数

        Returns:
            预处理后的图像列表
        """
        processed_images = []
        for img in images:
            processed = self.preprocess_pipeline(img, **kwargs)
            processed_images.append(processed)
        return processed_images


def load_tem_image(image_path: str) -> np.ndarray:
    """
    加载TEM图像

    Args:
        image_path: 图像路径

    Returns:
        图像数组
    """
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    return image


def save_tem_image(image: np.ndarray, save_path: str) -> None:
    """
    保存TEM图像

    Args:
        image: 图像数组
        save_path: 保存路径
    """
    cv2.imwrite(save_path, image)
