#!/usr/bin/env python3
"""
数据集检查脚本
用于检查数据集目录结构和文件是否正确
"""

import os
import sys
from pathlib import Path

def check_dataset_structure():
    """检查数据集目录结构"""
    print("=" * 60)
    print("数据集结构检查")
    print("=" * 60)

    current_dir = os.getcwd()
    print(f"当前工作目录: {current_dir}\n")

    data_root = os.path.join('.', 'data')

    # 检查 data 目录是否存在
    if not os.path.exists(data_root):
        print(f"❌ 错误: data 目录不存在!")
        print(f"   期望路径: {os.path.abspath(data_root)}")
        return False

    print(f"✓ data 目录存在: {os.path.abspath(data_root)}\n")

    # 检查必需的子目录
    required_dirs = [
        ('data/train', '训练集'),
        ('data/train/images', '训练集图像'),
        ('data/train/masks', '训练集掩码'),
        ('data/val', '验证集'),
        ('data/val/images', '验证集图像'),
        ('data/val/masks', '验证集掩码'),
    ]

    all_exist = True
    for dir_path, desc in required_dirs:
        full_path = os.path.join('.', dir_path)
        if os.path.exists(full_path):
            file_count = len(os.listdir(full_path))
            print(f"✓ {desc} ({dir_path}): {file_count} 个文件")
        else:
            print(f"❌ {desc} ({dir_path}): 不存在")
            all_exist = False

    print("\n" + "=" * 60)

    if all_exist:
        print("✓ 所有必需目录都存在!")
        return True
    else:
        print("❌ 部分目录缺失，请检查数据集结构")
        return False

def check_file_counts():
    """检查图像和掩码文件数量是否匹配"""
    print("\n文件数量检查")
    print("=" * 60)

    datasets = ['train', 'val']
    all_match = True

    for dataset_type in datasets:
        images_dir = os.path.join('.', 'data', dataset_type, 'images')
        masks_dir = os.path.join('.', 'data', dataset_type, 'masks')

        if os.path.exists(images_dir) and os.path.exists(masks_dir):
            image_files = [f for f in os.listdir(images_dir) if not f.startswith('.')]
            mask_files = [f for f in os.listdir(masks_dir) if not f.startswith('.')]

            print(f"\n{dataset_type.upper()} 数据集:")
            print(f"  图像数量: {len(image_files)}")
            print(f"  掩码数量: {len(mask_files)}")

            if len(image_files) == len(mask_files):
                print(f"  ✓ 数量匹配")
            else:
                print(f"  ❌ 数量不匹配!")
                all_match = False

            # 显示前几个文件名
            if image_files:
                print(f"  图像示例: {', '.join(image_files[:3])}")
            if mask_files:
                print(f"  掩码示例: {', '.join(mask_files[:3])}")

    print("\n" + "=" * 60)
    return all_match

def show_expected_structure():
    """显示期望的目录结构"""
    print("\n期望的目录结构:")
    print("=" * 60)
    print("""
UNET-ZOO-master/
├── data/
│   ├── train/
│   │   ├── images/
│   │   │   ├── img001.png
│   │   │   ├── img002.png
│   │   │   └── ...
│   │   └── masks/
│   │       ├── img001_mask.png  (或 mask001.png)
│   │       ├── img002_mask.png
│   │       └── ...
│   └── val/
│       ├── images/
│       │   ├── val001.png
│       │   ├── val002.png
│       │   └── ...
│       └── masks/
│           ├── val001_mask.png
│           ├── val002_mask.png
│           └── ...
├── main.py
├── dataset.py
└── ...
    """)
    print("=" * 60)

def main():
    """主函数"""
    # 检查目录结构
    structure_ok = check_dataset_structure()

    # 检查文件数量
    if structure_ok:
        files_ok = check_file_counts()

        if files_ok:
            print("\n✅ 数据集检查通过！可以开始训练了。")
            print("\n运行训练命令:")
            print("python main.py --arch scnn_space_attention_unet --batch_size 1 --epoch 21 --dataset custom --action train")
            return 0
        else:
            print("\n⚠️  图像和掩码数量不匹配，请检查数据集")
            return 1
    else:
        print("\n❌ 数据集结构不正确")
        show_expected_structure()
        print("\n请按照上述结构准备数据集，然后重新运行此脚本")
        return 1

if __name__ == '__main__':
    sys.exit(main())
