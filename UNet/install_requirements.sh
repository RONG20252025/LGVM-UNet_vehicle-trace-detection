#!/bin/bash
# UNET-ZOO-master 依赖安装脚本
# 使用方法: bash install_requirements.sh

echo "=========================================="
echo "开始安装 UNET-ZOO-master 所需依赖..."
echo "=========================================="

# 更新 pip
echo "[1/5] 更新 pip..."
pip install --upgrade pip

# 安装核心依赖
echo "[2/5] 安装 PyTorch 相关依赖..."
pip install torch torchvision

# 安装图像处理库
echo "[3/5] 安装图像处理库..."
pip install scikit-image  # skimage
pip install opencv-python  # cv2
pip install pillow  # PIL.Image

# 安装科学计算库
echo "[4/5] 安装科学计算库..."
pip install numpy
pip install scikit-learn  # sklearn
pip install matplotlib

# 安装其他依赖
echo "[5/5] 安装其他依赖..."
pip install imageio

echo "=========================================="
echo "✅ 所有依赖安装完成！"
echo "=========================================="
echo ""
echo "验证安装..."
python -c "import torch; print('✓ PyTorch version:', torch.__version__)"
python -c "import skimage; print('✓ scikit-image version:', skimage.__version__)"
python -c "import cv2; print('✓ OpenCV version:', cv2.__version__)"
python -c "import PIL; print('✓ Pillow version:', PIL.__version__)"
python -c "import numpy; print('✓ NumPy version:', numpy.__version__)"
python -c "import sklearn; print('✓ scikit-learn version:', sklearn.__version__)"
python -c "import matplotlib; print('✓ Matplotlib version:', matplotlib.__version__)"
python -c "import imageio; print('✓ imageio version:', imageio.__version__)"
echo ""
echo "现在可以运行训练了！"
echo "示例命令: python main.py --arch scnn_space_attention_unet --batch_size 1 --epoch 21 --dataset custom --action train"
