"""
测试不同损失函数的性能对比
用于验证IOU Loss是否确实能提升性能
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from main import getModel, getDataset, getArgs, getLog
from losses import BCELoss, DiceLoss, IoULoss, BCEDiceLoss, FocalLoss
from torch import optim
from metrics import get_iou, get_hd, get_dice, get_precision_recall_f1
import logging


def train_one_epoch(model, criterion, optimizer, train_dataloader, device, threshold=None):
    """训练一个epoch"""
    model.train()
    epoch_loss = 0

    for x, y, _, mask in train_dataloader:
        inputs = x.to(device)
        labels = y.to(device)

        optimizer.zero_grad()

        # 前向传播
        output = model(inputs)
        loss = criterion(output, labels)

        # 反向传播和优化
        if threshold is not None and loss > threshold:
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        elif threshold is None:
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

    return epoch_loss


def validate(model, val_dataloader, device):
    """验证模型"""
    model.eval()
    miou_total = 0
    dice_total = 0
    hd_total = 0
    precision_total = 0
    recall_total = 0
    f1_total = 0
    num = len(val_dataloader)

    with torch.no_grad():
        for x, _, pic, mask in val_dataloader:
            x = x.to(device)
            y = model(x)
            img_y = torch.squeeze(y).cpu().numpy()

            hd_total += get_hd(mask[0], img_y)
            miou_total += get_iou(mask[0], img_y)
            dice_total += get_dice(mask[0], img_y)
            precision, recall, f1 = get_precision_recall_f1(mask[0], img_y)
            precision_total += precision
            recall_total += recall
            f1_total += f1

    aver_iou = miou_total / num
    aver_dice = dice_total / num
    aver_hd = hd_total / num
    aver_precision = precision_total / num
    aver_recall = recall_total / num
    aver_f1 = f1_total / num

    return {
        'miou': aver_iou,
        'dice': aver_dice,
        'hd': aver_hd,
        'precision': aver_precision,
        'recall': aver_recall,
        'f1': aver_f1
    }


def compare_loss_functions(args, loss_types=['bce', 'bce_dice', 'dice', 'iou'],
                       num_epochs=10, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    对比不同损失函数的性能

    Args:
        args: 命令行参数
        loss_types: 要对比的损失函数列表
        num_epochs: 训练轮数
        device: 训练设备
    """
    print("=" * 80)
    print("损失函数性能对比实验")
    print("=" * 80)

    # 获取数据
    train_dataloaders, val_dataloaders, _ = getDataset(args)
    print(f"\n训练集批次: {len(train_dataloaders)}")
    print(f"验证集批次: {len(val_dataloaders)}")

    # 存储结果
    results = {}

    for loss_type in loss_types:
        print(f"\n{'='*80}")
        print(f"测试损失函数: {loss_type}")
        print(f"{'='*80}")

        # 创建新模型
        model = getModel(args)
        optimizer = optim.Adam(model.parameters())

        # 选择损失函数
        if loss_type == 'bce':
            criterion = BCELoss()
        elif loss_type == 'dice':
            criterion = DiceLoss()
        elif loss_type == 'iou':
            criterion = IoULoss()
        elif loss_type == 'bce_dice':
            criterion = BCEDiceLoss()
        elif loss_type == 'focal':
            from losses import FocalLoss
            criterion = FocalLoss()
        else:
            criterion = BCEDiceLoss()

        # 训练记录
        loss_history = []
        miou_history = []
        dice_history = []

        # 训练
        for epoch in range(num_epochs):
            # 训练
            epoch_loss = train_one_epoch(model, criterion, optimizer, train_dataloaders, device, args.threshold)
            loss_history.append(epoch_loss)

            # 验证
            metrics = validate(model, val_dataloaders, device)
            miou_history.append(metrics['miou'])
            dice_history.append(metrics['dice'])

            if (epoch + 1) % 2 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, "
                      f"mIoU: {metrics['miou']:.4f}, Dice: {metrics['dice']:.4f}")

        # 保存结果
        results[loss_type] = {
            'loss_history': loss_history,
            'miou_history': miou_history,
            'dice_history': dice_history,
            'final_miou': miou_history[-1],
            'final_dice': dice_history[-1],
            'final_hd': metrics['hd']
        }

        print(f"\n{loss_type} 最终结果:")
        print(f"  mIoU: {miou_history[-1]:.4f}")
        print(f"  Dice: {dice_history[-1]:.4f}")
        print(f"  HD: {metrics['hd']:.4f}")

    return results


def plot_comparison_results(results):
    """绘制对比结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    colors = ['b', 'g', 'r', 'c', 'm', 'y']

    # 1. Loss曲线
    ax1 = axes[0, 0]
    for idx, (loss_type, data) in enumerate(results.items()):
        color = colors[idx % len(colors)]
        ax1.plot(data['loss_history'], label=loss_type, color=color, linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. mIoU曲线
    ax2 = axes[0, 1]
    for idx, (loss_type, data) in enumerate(results.items()):
        color = colors[idx % len(colors)]
        ax2.plot(data['miou_history'], label=loss_type, color=color, linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('mIoU')
    ax2.set_title('Validation mIoU Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Dice曲线
    ax3 = axes[1, 0]
    for idx, (loss_type, data) in enumerate(results.items()):
        color = colors[idx % len(colors)]
        ax3.plot(data['dice_history'], label=loss_type, color=color, linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Dice Coefficient')
    ax3.set_title('Validation Dice Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 最终性能对比柱状图
    ax4 = axes[1, 1]
    loss_types = list(results.keys())
    final_mious = [results[lt]['final_miou'] for lt in loss_types]
    final_dices = [results[lt]['final_dice'] for lt in loss_types]

    x = np.arange(len(loss_types))
    width = 0.35

    ax4.bar(x - width/2, final_mious, width, label='mIoU', alpha=0.8)
    ax4.bar(x + width/2, final_dices, width, label='Dice', alpha=0.8)
    ax4.set_xlabel('Loss Type')
    ax4.set_ylabel('Score')
    ax4.set_title('Final Performance Comparison')
    ax4.set_xticks(x)
    ax4.set_xticklabels(loss_types)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('./loss_comparison.png', dpi=300, bbox_inches='tight')
    print("\n对比图已保存到: ./loss_comparison.png")


def main():
    """主函数"""
    # 获取参数
    args = getArgs()

    # 修改一些参数用于快速测试
    args.epoch = 10  # 减少epoch数量以便快速测试
    args.batch_size = 8  # 可以调整batch size

    # 对比的损失函数
    loss_types = ['bce', 'bce_dice', 'dice', 'iou']

    print("="*80)
    print("损失函数对比实验")
    print("="*80)
    print(f"模型: {args.arch}")
    print(f"数据集: {args.dataset}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epoch}")
    print(f"对比的损失函数: {loss_types}")
    print("="*80)

    # 获取设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    # 运行对比实验
    results = compare_loss_functions(args, loss_types, args.epoch, str(device))

    # 绘制结果
    plot_comparison_results(results)

    # 打印总结
    print("\n" + "="*80)
    print("实验总结")
    print("="*80)
    print(f"{'Loss Type':<15}{'Final mIoU':<15}{'Final Dice':<15}{'HD':<10}")
    print("-"*80)
    for loss_type, data in results.items():
        print(f"{loss_type:<15}{data['final_miou']:<15.4f}{data['final_dice']:<15.4f}{data['final_hd']:<10.4f}")

    # 找出最佳损失函数
    best_miou = max(results.items(), key=lambda x: x[1]['final_miou'])
    best_dice = max(results.items(), key=lambda x: x[1]['final_dice'])

    print("\n" + "="*80)
    print("推荐")
    print("="*80)
    print(f"最佳mIoU: {best_miou[0]} (mIoU={best_miou[1]['final_miou']:.4f})")
    print(f"最佳Dice: {best_dice[0]} (Dice={best_dice[1]['final_dice']:.4f})")

    print("\n✓ 实验完成!")


if __name__ == "__main__":
    main()
