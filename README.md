# TEM图像分析与深度学习

透射电镜（TEM）图像分析与深度学习项目，用于材料微观结构的自动识别、分类和分割。

## 项目简介

本项目实现了完整的TEM图像分析流程，包括：

1. **图像预处理**：去噪、图像增强、直方图均衡化、对比度提升等
2. **深度学习分类**：使用CNN识别不同的晶体相、缺陷类型等
3. **图像分割**：使用U-Net等模型识别晶界、相界面、缺陷区域
4. **图像生成**：使用GAN模拟不同条件下的微观结构

## 功能特点

### 1. 图像预处理模块

- **多种去噪方法**：
  - 双边滤波（Bilateral Filter）
  - 非局部均值去噪（Non-Local Means）
  - 全变分去噪（Total Variation）

- **图像增强**：
  - 直方图均衡化
  - 自适应直方图均衡化（CLAHE）
  - 对比度增强
  - 伽马校正
  - 锐化增强

### 2. 深度学习模型

#### 分类模型
- **标准CNN**：基础卷积神经网络
- **ResNet**：残差网络，适用于深层网络
- **Attention CNN**：带注意力机制的分类器

#### 分割模型
- **U-Net**：经典医学图像分割网络
- **Attention U-Net**：带注意力门的U-Net
- **DeepLabV3+**：使用空洞卷积的分割网络

#### 生成模型
- **DCGAN**：深度卷积生成对抗网络
- **Conditional GAN**：条件生成对抗网络
- **Pix2Pix**：图像到图像转换

## 项目结构

```
Transmission-electron-microscope-TEM-image-analysis/
├── src/
│   ├── preprocessing/          # 图像预处理模块
│   │   ├── __init__.py
│   │   └── image_preprocessing.py
│   ├── models/                 # 深度学习模型
│   │   ├── __init__.py
│   │   ├── cnn_classifier.py   # 分类模型
│   │   ├── unet_segmentation.py # 分割模型
│   │   └── gan_simulator.py    # GAN模型
│   ├── training/               # 训练脚本
│   │   ├── __init__.py
│   │   ├── train_classifier.py
│   │   ├── train_segmentation.py
│   │   └── train_gan.py
│   └── utils/                  # 工具函数
│       ├── __init__.py
│       ├── inference.py        # 推理脚本
│       └── helpers.py          # 辅助函数
├── data/                       # 数据目录
│   ├── raw/                    # 原始数据
│   ├── processed/              # 预处理后的数据
│   ├── train/                  # 训练集
│   ├── val/                    # 验证集
│   └── test/                   # 测试集
├── outputs/                    # 输出目录
│   ├── models/                 # 保存的模型
│   ├── results/                # 结果文件
│   └── visualizations/         # 可视化结果
├── examples/                   # 示例脚本
├── requirements.txt            # 依赖包
└── README.md                   # 项目说明
```

## 安装

### 1. 克隆仓库

```bash
git clone <repository-url>
cd Transmission-electron-microscope-TEM-image-analysis
```

### 2. 创建虚拟环境（推荐）

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### GPU支持

如果需要GPU加速，请根据您的CUDA版本安装对应的PyTorch：

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 快速开始

### 1. 图像预处理

```python
from src.preprocessing import TEMImagePreprocessor, load_tem_image, save_tem_image

# 创建预处理器
preprocessor = TEMImagePreprocessor(target_size=(512, 512))

# 加载图像
image = load_tem_image('path/to/tem_image.tif')

# 预处理
processed = preprocessor.preprocess_pipeline(
    image,
    denoise_method='bilateral',
    enhance_contrast=True,
    apply_clahe=True,
    apply_sharpening=False
)

# 保存
save_tem_image(processed, 'path/to/processed_image.png')
```

### 2. 训练分类模型

```python
# 准备数据
# 1. 将图像放在 data/train/ 和 data/val/ 目录
# 2. 创建标签文件 labels.json

# 运行训练
python src/training/train_classifier.py
```

### 3. 训练分割模型

```python
# 准备数据
# 1. 将图像放在 data/train/images/ 和 data/val/images/
# 2. 将掩码放在 data/train/masks/ 和 data/val/masks/

# 运行训练
python src/training/train_segmentation.py
```

### 4. 训练GAN模型

```bash
# 训练DCGAN
python src/training/train_gan.py --model dcgan

# 训练Pix2Pix
python src/training/train_gan.py --model pix2pix
```

### 5. 模型推理

```python
from src.utils import TEMClassifierInference, TEMSegmentationInference

# 分类推理
classifier = TEMClassifierInference('outputs/models/classifier/best_classifier.pth')
result = classifier.predict('path/to/test_image.png',
                           class_names=['相A', '相B', '缺陷', '晶界', '其他'])
print(f"预测类别: {result['class_name']}, 置信度: {result['confidence']:.2%}")

# 分割推理
segmenter = TEMSegmentationInference('outputs/models/segmentation/best_segmentation.pth')
segmenter.predict_and_visualize('path/to/test_image.png',
                               save_path='outputs/results/segmentation_result.png')
```

## 数据格式

### 分类任务

**labels.json格式**：
```json
{
    "image1.png": 0,
    "image2.png": 1,
    "image3.png": 2
}
```

### 分割任务

- 图像和掩码应该具有相同的文件名
- 掩码应该是二值图像（0为背景，255为前景）

### GAN任务

- **DCGAN**：只需要真实TEM图像
- **Pix2Pix**：需要配对的源图像和目标图像

## 配置说明

### 训练配置

在训练脚本中修改配置参数：

```python
config = {
    # 数据
    'train_dir': 'data/train',
    'val_dir': 'data/val',
    'img_size': 512,

    # 模型
    'model_type': 'resnet',  # 'cnn', 'resnet', 'attention'
    'num_classes': 5,

    # 训练参数
    'batch_size': 8,
    'num_epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-5,

    # 保存
    'save_dir': 'outputs/models/classifier',
    'save_interval': 10
}
```

## 性能优化建议

1. **GPU内存不足**：减小batch_size或img_size
2. **训练速度慢**：增加num_workers（数据加载线程数）
3. **过拟合**：增加dropout_rate、weight_decay，或使用数据增强
4. **欠拟合**：增加模型复杂度、训练轮数，或调整学习率

## 工具函数

### 数据集划分

```python
from src.utils import split_dataset, save_split_info

split = split_dataset('data/raw',
                     train_ratio=0.7,
                     val_ratio=0.15,
                     test_ratio=0.15)
save_split_info(split, 'data/split_info.json')
```

### 图像分析

```python
from src.utils import analyze_tem_image, batch_analyze_images

# 单张图像分析
stats = analyze_tem_image('path/to/image.png',
                         save_path='outputs/visualizations/analysis.png')

# 批量分析
batch_analyze_images('data/raw', 'outputs/visualizations/batch_analysis')
```

### 训练历史可视化

```python
from src.utils import visualize_training_history

visualize_training_history('outputs/models/classifier/training_history.json',
                          save_path='outputs/visualizations/training_curves.png')
```

## 常见问题

### Q: 如何选择合适的模型？

**分类任务**：
- 数据量较小：使用标准CNN
- 数据量较大：使用ResNet
- 需要关注特定区域：使用Attention CNN

**分割任务**：
- 标准分割：U-Net
- 复杂边界：Attention U-Net
- 多尺度特征：DeepLabV3+

### Q: 如何提高模型性能？

1. 数据预处理：尝试不同的去噪和增强方法
2. 数据增强：旋转、翻转、缩放等
3. 模型调优：调整学习率、batch size等超参数
4. 迁移学习：使用预训练模型（如果可用）
5. 集成学习：组合多个模型的预测结果

### Q: GPU内存不足怎么办？

1. 减小batch_size
2. 减小img_size
3. 使用梯度累积
4. 使用混合精度训练（FP16）

## 贡献指南

欢迎提交Issue和Pull Request！

## 许可证

MIT License

## 联系方式

如有问题，请通过GitHub Issues联系。

## 引用

如果您在研究中使用了本项目，请引用：

```bibtex
@software{tem_image_analysis,
  title = {TEM Image Analysis with Deep Learning},
  year = {2025},
  url = {<repository-url>}
}
```

## 致谢

感谢所有为本项目做出贡献的开发者和研究者。

---

**注意**：本项目仅供学术研究和教育目的使用。
