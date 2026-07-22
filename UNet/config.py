"""
UNet-ZOO 配置文件
用于集中管理各种路径和参数
"""

import os

# 数据集配置
DATA_ROOT = os.path.join('.', 'data')  # 数据集根目录

# 数据集路径
DATASETS = {
    'custom': {
        'train': os.path.join(DATA_ROOT, 'train'),
        'val': os.path.join(DATA_ROOT, 'val'),
        'test': os.path.join(DATA_ROOT, 'val'),  # 测试集使用验证集
    },
    'liver': {
        'train': os.path.join('.', 'data', 'liver', 'train'),
        'val': os.path.join('.', 'data', 'liver', 'val'),
        'test': os.path.join('.', 'data', 'liver', 'val'),
    },
    # 可以继续添加其他数据集配置
}

# 训练配置
DEFAULT_CONFIG = {
    'batch_size': 1,
    'epoch': 21,
    'arch': 'scnn_space_attention_unet',
    'dataset': 'custom',
    'action': 'train',
    'lr': 1e-4,  # 学习率
}

# 日志配置
LOG_DIR = 'result/log'
MODEL_SAVE_DIR = 'saved_model'
PREDICT_SAVE_DIR = 'saved_predict'

# 确保目录存在
def ensure_dirs():
    """确保所有必要的目录存在"""
    dirs_to_create = [
        LOG_DIR,
        MODEL_SAVE_DIR,
        PREDICT_SAVE_DIR,
        DATA_ROOT,
    ]
    for dir_path in dirs_to_create:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"创建目录: {dir_path}")

if __name__ == '__main__':
    print("=" * 50)
    print("当前配置:")
    print("=" * 50)
    print(f"数据根目录: {DATA_ROOT}")
    print(f"日志目录: {LOG_DIR}")
    print(f"模型保存目录: {MODEL_SAVE_DIR}")
    print(f"预测保存目录: {PREDICT_SAVE_DIR}")
    print("\n默认训练配置:")
    for key, value in DEFAULT_CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 50)
