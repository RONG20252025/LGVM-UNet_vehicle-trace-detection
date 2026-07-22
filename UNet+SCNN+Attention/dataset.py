"""
数据集类 - SCNN+SPACE ATTENTION+Unet 项目
处理图像和掩码的加载、预处理和数据增强
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from config import (
    TRAIN_IMAGES_DIR, TRAIN_MASKS_DIR,
    VAL_IMAGES_DIR,   VAL_MASKS_DIR,
    TEST_IMAGES_DIR,  TEST_MASKS_DIR,
    IMAGE_SIZE,
    USE_AUGMENTATION, FLIP_PROB, ROTATE_PROB,
    BRIGHTNESS_RANGE, CONTRAST_RANGE
)
# 兼容可能用到 IMAGES_DIR / MASKS_DIR 的其他地方
IMAGES_DIR = TRAIN_IMAGES_DIR
MASKS_DIR  = TRAIN_MASKS_DIR


class SegmentationDataset(Dataset):
    """
    语义分割数据集类
    加载图像和对应的掩码，支持数据增强
    """
    
    def __init__(self, image_dir, mask_dir, image_size=(512, 512),
                 transform=None, use_augmentation=False, is_train=True):
        """
        Args:
            image_dir: 图像目录路径
            mask_dir: 掩码目录路径
            image_size: 目标图像尺寸 (H, W)
            transform: 额外的图像变换
            use_augmentation: 是否使用数据增强
            is_train: 是否为训练模式（仅在训练时应用数据增强）
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.transform = transform
        self.use_augmentation = use_augmentation and is_train
        self.is_train = is_train
        
        # 获取所有图像文件名
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                   if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        
        # 验证掩码文件是否存在
        self.mask_files = []
        for img_file in self.image_files:
            mask_file = img_file  # 假设掩码文件名与图像文件名相同
            mask_path = os.path.join(mask_dir, mask_file)
            if os.path.exists(mask_path):
                self.mask_files.append(mask_file)
            else:
                print(f"警告: 掩码文件不存在: {mask_path}")
        
        assert len(self.image_files) == len(self.mask_files), \
            "图像数量和掩码数量不匹配"
        
        print(f"加载数据集: {len(self.image_files)} 对图像-掩码")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像和掩码
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
        
        # 使用 PIL 加载图像
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # 灰度图像
        
        # 调整大小
        image = TF.resize(image, self.image_size, interpolation=Image.BILINEAR)
        mask = TF.resize(mask, self.image_size, interpolation=Image.NEAREST)
        
        # 数据增强 (仅在训练时)
        if self.use_augmentation:
            image, mask = self._apply_augmentation(image, mask)
        
        # 应用额外的变换
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        
        # 转换为 Tensor
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        
        # 确保 mask 是二值的 (0 或 1)
        mask = (mask > 0.5).float()
        
        return {
            'image': image,
            'mask': mask,
            'image_name': self.image_files[idx]
        }
    
    def _apply_augmentation(self, image, mask):
        """应用数据增强"""
        # 随机水平翻转
        if torch.rand(1).item() < FLIP_PROB:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        
        # 随机旋转 (90, 180, 270 度)
        if torch.rand(1).item() < ROTATE_PROB:
            angle = torch.randint(0, 4, (1,)).item() * 90
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
        
        # 随机亮度和对比度调整 (仅对图像)
        if torch.rand(1).item() < 0.5:
            brightness_factor = torch.FloatTensor(1).uniform_(*BRIGHTNESS_RANGE).item()
            contrast_factor = torch.FloatTensor(1).uniform_(*CONTRAST_RANGE).item()
            
            image = TF.adjust_brightness(image, brightness_factor)
            image = TF.adjust_contrast(image, contrast_factor)
        
        return image, mask


def get_dataloaders(batch_size=8, num_workers=4, pin_memory=True):
    """
    创建训练、验证和测试数据加载器
    数据目录结构：
        data/train/images/ + data/train/masks/
        data/val/images/   + data/val/masks/
        data/test/images/  + data/test/masks/   (若不存在则复用 val)
    """
    train_dataset = SegmentationDataset(
        image_dir=TRAIN_IMAGES_DIR,
        mask_dir=TRAIN_MASKS_DIR,
        image_size=IMAGE_SIZE,
        use_augmentation=USE_AUGMENTATION,
        is_train=True
    )
    val_dataset = SegmentationDataset(
        image_dir=VAL_IMAGES_DIR,
        mask_dir=VAL_MASKS_DIR,
        image_size=IMAGE_SIZE,
        use_augmentation=False,
        is_train=False
    )
    # test 目录不存在时复用 val
    _test_img = TEST_IMAGES_DIR if os.path.isdir(TEST_IMAGES_DIR) else VAL_IMAGES_DIR
    _test_msk = TEST_MASKS_DIR  if os.path.isdir(TEST_MASKS_DIR)  else VAL_MASKS_DIR
    test_dataset = SegmentationDataset(
        image_dir=_test_img,
        mask_dir=_test_msk,
        image_size=IMAGE_SIZE,
        use_augmentation=False,
        is_train=False
    )

    print(f"\n数据集大小:")
    print(f"  训练集: {len(train_dataset)}")
    print(f"  验证集: {len(val_dataset)}")
    print(f"  测试集: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False
    )

    return train_loader, val_loader, test_loader


def get_inference_dataloader(image_dir, batch_size=1, num_workers=4):
    """
    创建推理数据加载器 (不需要掩码)
    
    Args:
        image_dir: 图像目录路径
        batch_size: 批大小
        num_workers: 数据加载的工作进程数
    
    Returns:
        inference_loader, image_names
    """
    image_files = sorted([f for f in os.listdir(image_dir) 
                         if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    class InferenceDataset(Dataset):
        def __init__(self, image_dir, image_files, image_size=(512, 512)):
            self.image_dir = image_dir
            self.image_files = image_files
            self.image_size = image_size
        
        def __len__(self):
            return len(self.image_files)
        
        def __getitem__(self, idx):
            image_path = os.path.join(self.image_dir, self.image_files[idx])
            image = Image.open(image_path).convert('RGB')
            image = TF.resize(image, self.image_size, interpolation=Image.BILINEAR)
            image = TF.to_tensor(image)
            
            return {
                'image': image,
                'image_name': self.image_files[idx]
            }
    
    dataset = InferenceDataset(image_dir, image_files, IMAGE_SIZE)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return loader, image_files


if __name__ == "__main__":
    # 测试数据加载器
    print("测试数据加载器...")
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=2,
        num_workers=0
    )
    
    # 测试训练数据加载
    print("\n测试训练数据加载:")
    for batch in train_loader:
        print(f"  图像形状: {batch['image'].shape}")
        print(f"  掩码形状: {batch['mask'].shape}")
        print(f"  图像名称: {batch['image_name'][0]}")
        print(f"  掩码数值范围: [{batch['mask'].min():.2f}, {batch['mask'].max():.2f}]")
        break
    
    # 测试验证数据加载
    print("\n测试验证数据加载:")
    for batch in val_loader:
        print(f"  图像形状: {batch['image'].shape}")
        print(f"  掩码形状: {batch['mask'].shape}")
        break
    
    print("\n数据加载器测试完成!")
