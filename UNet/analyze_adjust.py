"""
深入分析 adjust 类图像的问题
"""
import cv2
import numpy as np
import os

data_dir = r"D:\Users\12404\Documents\UNET-ZOO-master\data\val"

def detailed_analysis(img_path, mask_path, name):
    """详细分析单张图像"""
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None or mask is None:
        return
    
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    print(f"\n{'='*50}")
    print(f"图像: {name}")
    print('='*50)
    
    # 基本统计
    print(f"图像尺寸: {img.shape}")
    print(f"灰度范围: [{img_gray.min()}, {img_gray.max()}]")
    print(f"灰度均值: {img_gray.mean():.1f}")
    print(f"灰度标准差: {img_gray.std():.1f}")
    
    # 检查是否有极端亮度
    white_pixels = np.sum(img_gray > 250) / img_gray.size * 100
    black_pixels = np.sum(img_gray < 5) / img_gray.size * 100
    print(f"接近白色像素(>250): {white_pixels:.1f}%")
    print(f"接近黑色像素(<5): {black_pixels:.1f}%")
    
    # 目标区域分析
    target_mask = mask > 127
    target_ratio = np.sum(target_mask) / mask.size * 100
    print(f"\n目标区域占比: {target_ratio:.2f}%")
    
    if np.sum(target_mask) > 0:
        target_pixels = img_gray[target_mask]
        print(f"目标区域灰度: 均值={target_pixels.mean():.1f}, 标准差={target_pixels.std():.1f}")
    
    bg_mask = mask <= 127
    if np.sum(bg_mask) > 0:
        bg_pixels = img_gray[bg_mask]
        print(f"背景区域灰度: 均值={bg_pixels.mean():.1f}, 标准差={bg_pixels.std():.1f}")
    
    # 对比度分析
    if np.sum(target_mask) > 0 and np.sum(bg_mask) > 0:
        contrast = abs(target_pixels.mean() - bg_pixels.mean())
        print(f"目标-背景对比度: {contrast:.1f}")
        
        # 检查目标是否比背景更亮还是更暗
        if target_pixels.mean() > bg_pixels.mean():
            print("目标比背景更亮")
        else:
            print("目标比背景更暗")
    
    # 检查颜色分布
    b, g, r = cv2.split(img)
    print(f"\nRGB通道均值: R={r.mean():.1f}, G={g.mean():.1f}, B={b.mean():.1f}")
    
    # 检查是否为灰度图
    if np.allclose(r, g) and np.allclose(g, b):
        print("图像是灰度图")
    else:
        print("图像是彩色图（有颜色信息）")

# 分析各类样本
categories = {
    'original': '00017-1495781901.png',
    'adjust': 'adjust_004.png',
    'gaussian': 'gaussian_042.png',
    'noisy': 'noisy_038.png',
    'rotated': 'rotated_009.png',
}

print("\n" + "#"*60)
print("对比分析：不同类型图像的特征差异")
print("#"*60)

for cat_name, fname in categories.items():
    img_path = os.path.join(data_dir, 'images', fname)
    mask_path = os.path.join(data_dir, 'masks', fname)
    detailed_analysis(img_path, mask_path, f"{cat_name}: {fname}")

# 额外分析多张 adjust 图像
print("\n" + "#"*60)
print("adjust 类多张图像对比")
print("#"*60)

adjust_files = [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('adjust')][:10]
for fname in adjust_files:
    img_path = os.path.join(data_dir, 'images', fname)
    mask_path = os.path.join(data_dir, 'masks', fname)
    detailed_analysis(img_path, mask_path, fname)

print("\n分析完成！")
