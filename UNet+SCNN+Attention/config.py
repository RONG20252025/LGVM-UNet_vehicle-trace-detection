"""
配置文件 - SCNN+SPACE ATTENTION+Unet 项目
管理所有超参数和配置项
"""

import os

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))
# 统一目录结构：data/train/images + data/val/images + data/test/images
TRAIN_IMAGES_DIR = os.path.join(DATA_DIR, "train", "images")
TRAIN_MASKS_DIR  = os.path.join(DATA_DIR, "train", "masks")
VAL_IMAGES_DIR   = os.path.join(DATA_DIR, "val",   "images")
VAL_MASKS_DIR    = os.path.join(DATA_DIR, "val",   "masks")
TEST_IMAGES_DIR  = os.path.join(DATA_DIR, "test",  "images")
TEST_MASKS_DIR   = os.path.join(DATA_DIR, "test",  "masks")
# 兼容旧引用
IMAGES_DIR = TRAIN_IMAGES_DIR
MASKS_DIR  = TRAIN_MASKS_DIR
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ========== 数据配置 ==========
IMAGE_SIZE = (512, 512)  # 输入图像尺寸 (H, W)
BATCH_SIZE = 16
NUM_WORKERS = 16
TRAIN_SPLIT = 0.8  # 训练集比例
VAL_SPLIT = 0.1    # 验证集比例
TEST_SPLIT = 0.1   # 测试集比例

# ========== 模型配置 ==========
IN_CHANNELS = 3    # RGB 图像
OUT_CHANNELS = 1   # 二分类输出
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========== 训练配置 ==========
NUM_EPOCHS = 200
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9

# 损失函数权重
DICE_LOSS_WEIGHT = 0.5  # Dice Loss 权重
BCE_LOSS_WEIGHT = 0.5   # BCE Loss 权重

# 学习率调度
LR_SCHEDULER = "CosineAnnealingLR"  # 可选: "StepLR", "ReduceLROnPlateau", "CosineAnnealingLR"
LR_PATIENCE = 10  # ReduceLROnPlateau 使用
LR_FACTOR = 0.1   # 学习率衰减因子

# ========== 早停配置 ==========
EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 20  # 验证损失不下降的 epoch 数
EARLY_STOPPING_MIN_DELTA = 0.001

# ========== 模型保存配置 ==========
SAVE_BEST_ONLY = True
SAVE_INTERVAL = 5  # 每隔多少 epoch 保存一次
MAX_CHECKPOINTS = 3  # 保留最近的几个模型

# ========== 日志配置 ==========
LOG_INTERVAL = 10  # 每 N 个 batch 打印一次日志
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR

# ========== 数据增强配置 ==========
USE_AUGMENTATION = True
FLIP_PROB = 0.5       # 水平翻转概率
ROTATE_PROB = 0.3     # 旋转概率
BRIGHTNESS_RANGE = (0.8, 1.2)  # 亮度调整范围
CONTRAST_RANGE = (0.8, 1.2)   # 对比度调整范围

# ========== 评估指标配置 ==========
IOU_THRESHOLD = 0.5   # IoU 阈值
DICE_THRESHOLD = 0.5  # Dice 系数阈值

# ========== 随机种子 (保证可重复性) ==========
SEED = 42

# ========== 其他配置 ==========
PIN_MEMORY = True  # 加速数据加载
DROP_LAST = False  # 是否丢弃最后一个不完整的 batch
