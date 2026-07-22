"""
推理脚本 - SCNN+SPACE ATTENTION+Unet 项目
加载训练好的模型，对新图像进行预测和可视化
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

# 导入配置
from config import DEVICE, IMAGE_SIZE, MODEL_SAVE_DIR, RESULTS_DIR

# 导入模型
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open('SCNN+SPACE ATTENTION+Unet.py', encoding='utf-8').read())

from dataset import get_inference_dataloader


def load_model(checkpoint_path, device):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 模型检查点路径
        device: 设备 (cuda/cpu)
    
    Returns:
        model: 加载了权重的模型
    """
    print(f'加载模型: {checkpoint_path}')
    
    # 创建模型
    model = ChannelNet(in_ch=3, out_ch=1).to(device)
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f'✓ 模型加载成功!')
    print(f'  训练轮数: {checkpoint["epoch"]}')
    print(f'  验证损失: {checkpoint["val_loss"]:.4f}')
    if 'metrics' in checkpoint:
        print(f'  验证 IoU: {checkpoint["metrics"]["iou"]:.4f}')
    
    return model


def preprocess_image(image_path, image_size=(512, 512)):
    """
    预处理单张图像
    
    Args:
        image_path: 图像路径
        image_size: 目标尺寸 (H, W)
    
    Returns:
        image_tensor: 预处理后的图像张量
        original_image: 原始图像
    """
    # 加载图像
    original_image = Image.open(image_path).convert('RGB')
    
    # 调整大小
    image = original_image.resize((image_size[1], image_size[0]), Image.BILINEAR)
    
    # 转换为张量
    image_tensor = torch.from_numpy(np.array(image)).float() / 255.0
    image_tensor = image_tensor.permute(2, 0, 1)  # HWC -> CHW
    
    return image_tensor.unsqueeze(0), original_image  # 添加 batch 维度


def predict_single_image(model, image_tensor, device, threshold=0.5):
    """
    对单张图像进行预测
    
    Args:
        model: 训练好的模型
        image_tensor: 图像张量 (1, C, H, W)
        device: 设备
        threshold: 二值化阈值
    
    Returns:
        prediction: 预测结果 (H, W)
        attention_map: 注意力图 (可选)
    """
    with torch.no_grad():
        # 移动到设备
        image_tensor = image_tensor.to(device)
        
        # 前向传播
        output = model(image_tensor)
        
        # 转换回 CPU
        prediction = output.squeeze(0).squeeze(0).cpu().numpy()  # (H, W)
        
        # 二值化
        binary_prediction = (prediction > threshold).astype(np.uint8) * 255
        
        return binary_prediction, prediction


def visualize_prediction(original_image, prediction, attention_map=None,
                        save_path=None, show=False):
    """
    可视化预测结果
    
    Args:
        original_image: 原始图像 (PIL Image)
        prediction: 预测掩码 (H, W)
        attention_map: 注意力图 (可选)
        save_path: 保存路径
        show: 是否显示图像
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始图像
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # 预测掩码
    axes[1].imshow(prediction, cmap='gray')
    axes[1].set_title('Predicted Mask')
    axes[1].axis('off')
    
    # 叠加显示
    overlay = original_image.copy()
    overlay_array = np.array(overlay)
    prediction_colored = np.zeros_like(overlay_array)
    prediction_colored[prediction > 128] = [255, 0, 0]  # 红色
    alpha = 0.5
    overlay_array = overlay_array * (1 - alpha) + prediction_colored * alpha
    axes[2].imshow(overlay_array.astype(np.uint8))
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'✓ 可视化结果已保存: {save_path}')
    
    if show:
        plt.show()
    else:
        plt.close()


def predict_batch(model, image_dir, output_dir, device, threshold=0.5,
                   save_masks=True, save_overlay=True, save_visualization=False):
    """
    批量预测
    
    Args:
        model: 训练好的模型
        image_dir: 图像目录
        output_dir: 输出目录
        device: 设备
        threshold: 二值化阈值
        save_masks: 是否保存预测掩码
        save_overlay: 是否保存叠加图像
        save_visualization: 是否保存可视化结果
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    if save_masks:
        masks_dir = os.path.join(output_dir, 'masks')
        os.makedirs(masks_dir, exist_ok=True)
    if save_overlay:
        overlay_dir = os.path.join(output_dir, 'overlay')
        os.makedirs(overlay_dir, exist_ok=True)
    if save_visualization:
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
    
    # 创建数据加载器
    loader, image_names = get_inference_dataloader(
        image_dir, batch_size=1, num_workers=0
    )
    
    print(f'\n开始批量预测...')
    print(f'  输入目录: {image_dir}')
    print(f'  输出目录: {output_dir}')
    print(f'  图像数量: {len(image_names)}')
    print('-' * 60)
    
    # 批量预测
    for batch in tqdm(loader, desc='Predicting'):
        images = batch['image'].to(device)
        image_names_batch = batch['image_name']
        
        with torch.no_grad():
            outputs = model(images)
        
        # 处理每张图像
        for i in range(outputs.shape[0]):
            output = outputs[i].squeeze(0).cpu().numpy()  # (H, W)
            binary_output = (output > threshold).astype(np.uint8) * 255
            
            image_name = image_names_batch[i]
            name_without_ext = os.path.splitext(image_name)[0]
            
            # 保存预测掩码
            if save_masks:
                mask_path = os.path.join(masks_dir, f'{name_without_ext}_mask.png')
                cv2.imwrite(mask_path, binary_output)
            
            # 保存叠加图像
            if save_overlay:
                # 读取原始图像
                image_path = os.path.join(image_dir, image_name)
                original_image = cv2.imread(image_path)
                original_image = cv2.resize(original_image, 
                                            (IMAGE_SIZE[1], IMAGE_SIZE[0]))
                
                # 创建彩色掩码
                mask_colored = np.zeros_like(original_image)
                mask_colored[binary_output > 128] = [0, 0, 255]  # 蓝色 (BGR)
                
                # 叠加
                alpha = 0.5
                overlay = cv2.addWeighted(original_image, 1-alpha, 
                                         mask_colored, alpha, 0)
                
                overlay_path = os.path.join(overlay_dir, f'{name_without_ext}_overlay.png')
                cv2.imwrite(overlay_path, overlay)
            
            # 保存可视化
            if save_visualization:
                # 创建可视化
                original_pil = Image.open(os.path.join(image_dir, image_name))
                vis_path = os.path.join(vis_dir, f'{name_without_ext}_vis.png')
                visualize_prediction(original_pil, binary_output, 
                                    save_path=vis_path, show=False)
    
    print('\n' + '=' * 60)
    print('批量预测完成!')
    print(f'  结果保存在: {output_dir}')
    print('=' * 60)


def main():
    parser = argparse.ArgumentParser(description='SCNN+SPACE ATTENTION+Unet 推理脚本')
    parser.add_argument('--mode', type=str, default='single',
                       choices=['single', 'batch'],
                       help='推理模式: single (单张图像) 或 batch (批量预测)')
    parser.add_argument('--checkpoint', type=str, 
                       default=os.path.join(MODEL_SAVE_DIR, 'best.pth'),
                       help='模型检查点路径')
    parser.add_argument('--image', type=str, 
                       help='单张图像路径 (mode=single 时使用)')
    parser.add_argument('--image_dir', type=str, 
                       help='图像目录路径 (mode=batch 时使用)')
    parser.add_argument('--output_dir', type=str, default=RESULTS_DIR,
                       help='输出目录')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='二值化阈值')
    parser.add_argument('--save_visualization', action='store_true',
                       help='是否保存可视化结果')
    parser.add_argument('--show', action='store_true',
                       help='是否显示结果')
    
    args = parser.parse_args()
    
    # 设置设备
    print(f'使用设备: {DEVICE}')
    
    # 加载模型
    if not os.path.exists(args.checkpoint):
        print(f'错误: 模型检查点不存在: {args.checkpoint}')
        return
    
    model = load_model(args.checkpoint, DEVICE)
    
    # 根据模式执行推理
    if args.mode == 'single':
        if not args.image:
            print('错误: 单张图像模式需要指定 --image 参数')
            return
        
        if not os.path.exists(args.image):
            print(f'错误: 图像文件不存在: {args.image}')
            return
        
        print(f'\n单张图像推理: {args.image}')
        print('-' * 60)
        
        # 预处理
        image_tensor, original_image = preprocess_image(
            args.image, IMAGE_SIZE
        )
        
        # 预测
        prediction, probability = predict_single_image(
            model, image_tensor, DEVICE, args.threshold
        )
        
        # 可视化
        output_path = os.path.join(args.output_dir, 
                                   f'prediction_{os.path.basename(args.image)}')
        visualize_prediction(original_image, prediction, 
                            save_path=output_path if args.save_visualization else None,
                            show=args.show)
        
        print('\n推理完成!')
        print(f'  预测前景像素比例: {prediction.sum() / (prediction.shape[0] * prediction.shape[1]) * 100:.2f}%')
        
    elif args.mode == 'batch':
        if not args.image_dir:
            print('错误: 批量预测模式需要指定 --image_dir 参数')
            return
        
        if not os.path.exists(args.image_dir):
            print(f'错误: 图像目录不存在: {args.image_dir}')
            return
        
        predict_batch(
            model=model,
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            device=DEVICE,
            threshold=args.threshold,
            save_masks=True,
            save_overlay=True,
            save_visualization=args.save_visualization
        )


if __name__ == "__main__":
    main()
