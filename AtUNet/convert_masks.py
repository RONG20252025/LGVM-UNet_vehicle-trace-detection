"""
PNG 掩膜转换脚本
功能：
  1. 将 data/masks/ 中的灰度 PNG 掩膜二值化（>127 -> 1，其余 -> 0）
  2. 将 data/imgs/ 中的 RGB PNG 图像转为灰度
  3. 按 7:1.5:1.5 比例自动划分 train / validation / test
  4. 转换为 NIfTI (.nii.gz) 格式，保存到 data/nii/ 目录

运行方式：
  python convert_masks.py

依赖：
  pip install nibabel Pillow numpy
"""

import os
import numpy as np
import nibabel as nib
from PIL import Image
import random
from tqdm import tqdm

# ===================== 配置区 =====================
ROOT        = os.path.dirname(os.path.abspath(__file__))
IMG_DIR     = os.path.join(ROOT, 'data', 'imgs')
MASK_DIR    = os.path.join(ROOT, 'data', 'masks')
OUTPUT_DIR  = os.path.join(ROOT, 'data', 'nii')

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 1 - TRAIN_RATIO - VAL_RATIO = 0.15

RANDOM_SEED = 42
BINARY_THRESHOLD = 127   # 像素值 > 此值 → 1（前景），否则 → 0（背景）
# ==================================================


def save_nii(array, save_path):
    """将 numpy 数组保存为 NIfTI 文件"""
    nii = nib.Nifti1Image(array, affine=np.eye(4))
    nib.save(nii, save_path)


def process_image(img_path):
    """读取 RGB 图像，转为 float32 灰度数组，shape=(H, W)"""
    img = Image.open(img_path).convert('L')   # 转灰度
    return np.array(img, dtype=np.float32)


def process_mask(mask_path):
    """读取灰度掩膜，二值化为 0/1，shape=(H, W)，dtype=uint8"""
    mask = Image.open(mask_path).convert('L')
    arr = np.array(mask, dtype=np.uint8)
    arr = (arr > BINARY_THRESHOLD).astype(np.uint8)   # 二值化
    return arr


def main():
    # 获取所有文件名（只取 imgs 和 masks 都存在的）
    img_files  = sorted([f for f in os.listdir(IMG_DIR)  if f.endswith('.png')])
    mask_files = sorted([f for f in os.listdir(MASK_DIR) if f.endswith('.png')])
    common = sorted(set(img_files) & set(mask_files))

    print(f'找到匹配的图像/掩膜对：{len(common)} 个')

    # 随机划分
    random.seed(RANDOM_SEED)
    random.shuffle(common)
    n = len(common)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    splits = {
        'train':      common[:n_train],
        'validation': common[n_train:n_train + n_val],
        'test':       common[n_train + n_val:]
    }
    for k, v in splits.items():
        print(f'  {k}: {len(v)} 张')

    # 创建目录并转换
    for split, files in splits.items():
        img_out  = os.path.join(OUTPUT_DIR, split, 'image')
        mask_out = os.path.join(OUTPUT_DIR, split, 'label')
        os.makedirs(img_out,  exist_ok=True)
        os.makedirs(mask_out, exist_ok=True)

        for fname in tqdm(files, desc=f'[{split:>10}]', unit='img'):
            base = os.path.splitext(fname)[0]

            img_arr  = process_image(os.path.join(IMG_DIR,  fname))
            mask_arr = process_mask (os.path.join(MASK_DIR, fname))

            save_nii(img_arr,  os.path.join(img_out,  base + '.nii.gz'))
            save_nii(mask_arr, os.path.join(mask_out, base + '.nii.gz'))

    print(f'\n转换完成！NIfTI 文件保存在：{OUTPUT_DIR}')
    print('目录结构：')
    print('  data/nii/')
    print('  ├── train/image/   *.nii.gz')
    print('  ├── train/label/   *.nii.gz')
    print('  ├── validation/image/')
    print('  ├── validation/label/')
    print('  ├── test/image/')
    print('  └── test/label/')


if __name__ == '__main__':
    main()
