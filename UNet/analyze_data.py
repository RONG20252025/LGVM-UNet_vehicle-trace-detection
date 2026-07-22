"""
分析不同类型图像的特征差异
"""
import cv2
import numpy as np
import os

data_dir = r"D:\Users\12404\Documents\UNET-ZOO-master\data\val"

# 定义各类样本
categories = {
    'original': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('0')],
    'adjust': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('adjust')],
    'gaussian': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('gaussian')],
    'mirrored': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('mirrored')],
    'noisy': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('noisy')],
    'resized': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('resized')],
    'rotated': [f for f in os.listdir(os.path.join(data_dir, 'images')) if f.startswith('rotated')],
}

def analyze_image(img_path, mask_path):
    """分析单张图像的特征"""
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None or mask is None:
        return None
    
    # 图像统计
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    results = {
        'img_shape': img.shape,
        'mask_shape': mask.shape,
        'img_mean': np.mean(img_gray),
        'img_std': np.std(img_gray),
        'img_min': np.min(img_gray),
        'img_max': np.max(img_gray),
        'mask_white_ratio': np.sum(mask > 127) / mask.size,  # 白色像素比例（目标区域）
        'mask_unique': len(np.unique(mask)),
    }
    
    # 检查 mask 是否为二值图
    unique_vals = np.unique(mask)
    results['mask_binary'] = len(unique_vals) <= 2
    
    # 计算目标区域的图像特征
    target_pixels = img_gray[mask > 127]
    bg_pixels = img_gray[mask <= 127]
    
    if len(target_pixels) > 0:
        results['target_mean'] = np.mean(target_pixels)
        results['target_std'] = np.std(target_pixels)
    else:
        results['target_mean'] = 0
        results['target_std'] = 0
    
    if len(bg_pixels) > 0:
        results['bg_mean'] = np.mean(bg_pixels)
        results['bg_std'] = np.std(bg_pixels)
    else:
        results['bg_mean'] = 0
        results['bg_std'] = 0
    
    # 目标与背景对比度
    if results['target_mean'] > 0 and results['bg_mean'] > 0:
        results['contrast'] = abs(results['target_mean'] - results['bg_mean'])
    else:
        results['contrast'] = 0
    
    return results

def analyze_category(cat_name, file_list):
    """分析某一类样本"""
    print(f"\n{'='*60}")
    print(f"类别: {cat_name} (共 {len(file_list)} 张)")
    print('='*60)
    
    all_results = []
    
    for fname in file_list[:5]:  # 只分析前5张
        img_path = os.path.join(data_dir, 'images', fname)
        mask_path = os.path.join(data_dir, 'masks', fname)
        
        result = analyze_image(img_path, mask_path)
        if result:
            all_results.append(result)
    
    if not all_results:
        print("  无法读取图像")
        return
    
    # 汇总统计
    print(f"\n图像尺寸: {all_results[0]['img_shape'][:2]}")
    print(f"掩膜尺寸: {all_results[0]['mask_shape']}")
    print(f"\n图像灰度统计:")
    print(f"  平均灰度: {np.mean([r['img_mean'] for r in all_results]):.1f}")
    print(f"  灰度标准差: {np.mean([r['img_std'] for r in all_results]):.1f}")
    print(f"  灰度范围: [{np.mean([r['img_min'] for r in all_results]):.0f}, {np.mean([r['img_max'] for r in all_results]):.0f}]")
    
    print(f"\n目标区域特征:")
    print(f"  目标占比: {np.mean([r['mask_white_ratio'] for r in all_results])*100:.1f}%")
    print(f"  目标平均灰度: {np.mean([r['target_mean'] for r in all_results]):.1f}")
    print(f"  背景平均灰度: {np.mean([r['bg_mean'] for r in all_results]):.1f}")
    print(f"  对比度(目标-背景): {np.mean([r['contrast'] for r in all_results]):.1f}")
    
    print(f"\n掩膜特征:")
    print(f"  是否二值: {all_results[0]['mask_binary']}")
    print(f"  唯一值数量: {np.mean([r['mask_unique'] for r in all_results]):.0f}")

# 分析各类样本
for cat_name, file_list in categories.items():
    if file_list:
        analyze_category(cat_name, file_list)

print("\n" + "="*60)
print("分析完成！")
print("="*60)
