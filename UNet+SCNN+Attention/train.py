"""
训练脚本 - SCNN+SPACE ATTENTION+Unet 项目
完整的训练流程，包括数据加载、训练循环、损失函数、模型保存和验证
"""

import os
import sys
import time
import json
import shutil
import numpy as np
from datetime import datetime
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# 导入模型和数据集
from config import (
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MOMENTUM,
    DEVICE, DICE_LOSS_WEIGHT, BCE_LOSS_WEIGHT,
    LR_SCHEDULER, LR_PATIENCE, LR_FACTOR,
    EARLY_STOPPING, EARLY_STOPPING_PATIENCE, EARLY_STOPPING_MIN_DELTA,
    SAVE_BEST_ONLY, SAVE_INTERVAL, MAX_CHECKPOINTS,
    LOG_INTERVAL, LOG_LEVEL, MODEL_SAVE_DIR, LOG_DIR,
    PIN_MEMORY, BATCH_SIZE, NUM_WORKERS, SEED,
    USE_AUGMENTATION
)
from dataset import get_dataloaders

# 导入模型 (从 SCNN+SPACE ATTENTION+Unet.py 中导入)
# 这里我们需要动态导入模型
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open('SCNN+SPACE ATTENTION+Unet.py', encoding='utf-8').read())


# ========== 损失函数 ==========
class DiceLoss(nn.Module):
    """
    Dice Loss 用于语义分割
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    """
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """
    组合损失函数: Dice Loss + BCE Loss
    """
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCELoss()
    
    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        return self.dice_weight * dice + self.bce_weight * bce


# ========== 评估指标 ==========
def calculate_metrics(pred, target, threshold=0.5):
    """
    计算分割指标: IoU, Dice, Precision, Recall, F1
    """
    pred = (pred > threshold).float()
    target = target.float()
    
    # 计算 TP, FP, TN, FN
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    tn = ((1 - pred) * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    
    # IoU (Jaccard Index)
    iou = tp / (tp + fp + fn + 1e-8)
    
    # Dice Coefficient
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    
    # Precision
    precision = tp / (tp + fp + 1e-8)
    
    # Recall
    recall = tp / (tp + fn + 1e-8)
    
    # F1 Score
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    return {
        'iou': iou.item(),
        'dice': dice.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item()
    }


def calculate_metrics_batch(preds, targets, threshold=0.5):
    """
    计算批次的平均指标
    """
    metrics_list = []
    for pred, target in zip(preds, targets):
        metrics = calculate_metrics(pred, target, threshold)
        metrics_list.append(metrics)
    
    # 计算平均值
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in metrics_list])
    
    return avg_metrics


# ========== 早停机制 ==========
class EarlyStopping:
    """
    早停机制，当验证损失不再下降时停止训练
    """
    def __init__(self, patience=10, min_delta=0.001, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'  早停计数: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


# ========== 训练函数 ==========
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    训练一个 epoch
    """
    model.train()
    running_loss = 0.0
    running_metrics = []
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        
        # 计算指标
        with torch.no_grad():
            metrics = calculate_metrics_batch(outputs, masks)
            running_metrics.append(metrics)
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{metrics["dice"]:.4f}',
            'iou': f'{metrics["iou"]:.4f}'
        })
        
        # 打印日志
        if batch_idx % LOG_INTERVAL == 0:
            avg_loss = running_loss / (batch_idx + 1)
            avg_metrics = {k: np.mean([m[k] for m in running_metrics]) 
                          for k in running_metrics[0].keys()}
            print(f'  Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {avg_loss:.4f}, '
                  f'Dice: {avg_metrics["dice"]:.4f}, '
                  f'IoU: {avg_metrics["iou"]:.4f}')
    
    # 计算平均损失和指标
    avg_loss = running_loss / len(train_loader)
    avg_metrics = {k: np.mean([m[k] for m in running_metrics]) 
                  for k in running_metrics[0].keys()}
    
    return avg_loss, avg_metrics


def validate(model, val_loader, criterion, device):
    """
    验证模型
    """
    model.eval()
    running_loss = 0.0
    running_metrics = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item()
            metrics = calculate_metrics_batch(outputs, masks)
            running_metrics.append(metrics)
    
    avg_loss = running_loss / len(val_loader)
    avg_metrics = {k: np.mean([m[k] for m in running_metrics]) 
                  for k in running_metrics[0].keys()}
    
    return avg_loss, avg_metrics


def save_checkpoint(model, optimizer, epoch, val_loss, metrics, 
                   checkpoint_dir, is_best=False):
    """
    保存模型检查点
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 创建检查点
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'metrics': metrics,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # 保存最新模型
    latest_path = os.path.join(checkpoint_dir, 'latest.pth')
    torch.save(checkpoint, latest_path)
    
    # 如果是最佳模型，保存为 best.pth
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best.pth')
        shutil.copy2(latest_path, best_path)
        print(f'  ✓ 保存最佳模型 (IoU: {metrics["iou"]:.4f})')
    
    # 定期保存检查点
    if epoch % SAVE_INTERVAL == 0:
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f'  ✓ 保存检查点: {checkpoint_path}')
    
    # 清理旧检查点
    checkpoints = sorted([f for f in os.listdir(checkpoint_dir) 
                         if f.startswith('checkpoint_epoch_')])
    if len(checkpoints) > MAX_CHECKPOINTS:
        for old_checkpoint in checkpoints[:-MAX_CHECKPOINTS]:
            os.remove(os.path.join(checkpoint_dir, old_checkpoint))


def save_training_history(history, log_dir):
    """
    保存训练历史到 JSON 文件
    """
    history_path = os.path.join(log_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f'✓ 训练历史已保存到: {history_path}')


def plot_training_curves(history, log_dir):
    """
    绘制训练曲线
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # IoU 曲线
    axes[0, 1].plot(history['train_iou'], label='Train IoU')
    axes[0, 1].plot(history['val_iou'], label='Val IoU')
    axes[0, 1].set_title('IoU Curves')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Dice 曲线
    axes[1, 0].plot(history['train_dice'], label='Train Dice')
    axes[1, 0].plot(history['val_dice'], label='Val Dice')
    axes[1, 0].set_title('Dice Coefficient Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Dice')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Precision 和 Recall 曲线
    axes[1, 1].plot(history['train_precision'], label='Train Precision')
    axes[1, 1].plot(history['val_precision'], label='Val Precision')
    axes[1, 1].plot(history['train_recall'], label='Train Recall')
    axes[1, 1].plot(history['val_recall'], label='Val Recall')
    axes[1, 1].set_title('Precision & Recall Curves')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(log_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✓ 训练曲线已保存到: {plot_path}')


# ========== 主训练函数 ==========
def main():
    """
    主训练函数
    """
    # 创建必要的目录
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 设置随机种子
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    
    # 打印配置信息
    print("=" * 60)
    print("SCNN+SPACE ATTENTION+Unet 训练配置")
    print("=" * 60)
    print(f"设备: {DEVICE}")
    print(f"批大小: {BATCH_SIZE}")
    print(f"学习率: {LEARNING_RATE}")
    print(f"训练轮数: {NUM_EPOCHS}")
    print(f"数据增强: {USE_AUGMENTATION}")
    print(f"损失函数: Dice (权重={DICE_LOSS_WEIGHT}) + BCE (权重={BCE_LOSS_WEIGHT})")
    print(f"学习率调度: {LR_SCHEDULER}")
    print(f"早停机制: {'启用' if EARLY_STOPPING else '禁用'}")
    print("=" * 60)
    
    # 加载数据
    print("\n加载数据集...")
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    # 创建模型
    print("\n创建模型...")
    model = ChannelNet(in_ch=3, out_ch=1).to(DEVICE)
    
    # 统计模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数总数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 创建损失函数
    criterion = CombinedLoss(
        dice_weight=DICE_LOSS_WEIGHT,
        bce_weight=BCE_LOSS_WEIGHT
    )
    
    # 创建优化器
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    # 创建学习率调度器
    if LR_SCHEDULER == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=LR_FACTOR
        )
    elif LR_SCHEDULER == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=LR_FACTOR, patience=LR_PATIENCE, verbose=True
        )
    elif LR_SCHEDULER == "CosineAnnealingLR":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=NUM_EPOCHS
        )
    else:
        scheduler = None
    
    # 创建早停机制
    if EARLY_STOPPING:
        early_stopping = EarlyStopping(
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=EARLY_STOPPING_MIN_DELTA,
            verbose=True
        )
    else:
        early_stopping = None
    
    # 创建 TensorBoard 写入器
    writer = SummaryWriter(log_dir=LOG_DIR)
    
    # 初始化训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_iou': [],
        'val_iou': [],
        'train_dice': [],
        'val_dice': [],
        'train_precision': [],
        'val_precision': [],
        'train_recall': [],
        'val_recall': [],
        'train_f1': [],
        'val_f1': []
    }
    
    # 初始化最佳指标
    best_val_loss = float('inf')
    best_iou = 0.0
    
    # 开始训练
    print("\n开始训练...")
    print("=" * 60)
    start_time = time.time()
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f'\nEpoch {epoch}/{NUM_EPOCHS}')
        print('-' * 60)
        
        # 训练
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, epoch
        )
        
        # 验证
        val_loss, val_metrics = validate(
            model, val_loader, criterion, DEVICE
        )
        
        # 更新学习率
        if scheduler:
            if LR_SCHEDULER == "ReduceLROnPlateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # 记录训练历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_iou'].append(train_metrics['iou'])
        history['val_iou'].append(val_metrics['iou'])
        history['train_dice'].append(train_metrics['dice'])
        history['val_dice'].append(val_metrics['dice'])
        history['train_precision'].append(train_metrics['precision'])
        history['val_precision'].append(val_metrics['precision'])
        history['train_recall'].append(train_metrics['recall'])
        history['val_recall'].append(val_metrics['recall'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])
        
        # 打印验证结果
        print(f'  验证损失: {val_loss:.4f}')
        print(f'  验证 IoU: {val_metrics["iou"]:.4f}')
        print(f'  验证 Dice: {val_metrics["dice"]:.4f}')
        print(f'  验证 Precision: {val_metrics["precision"]:.4f}')
        print(f'  验证 Recall: {val_metrics["recall"]:.4f}')
        print(f'  验证 F1: {val_metrics["f1"]:.4f}')
        
        # TensorBoard 记录
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('IoU/train', train_metrics['iou'], epoch)
        writer.add_scalar('IoU/val', val_metrics['iou'], epoch)
        writer.add_scalar('Dice/train', train_metrics['dice'], epoch)
        writer.add_scalar('Dice/val', val_metrics['dice'], epoch)
        writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
        
        # 保存模型
        is_best = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            is_best = True
        if val_metrics['iou'] > best_iou:
            best_iou = val_metrics['iou']
        
        save_checkpoint(
            model, optimizer, epoch, val_loss, val_metrics,
            MODEL_SAVE_DIR, is_best=SAVE_BEST_ONLY and is_best
        )
        
        # 早停检查
        if early_stopping:
            if early_stopping(val_loss):
                print(f'\n早停触发，停止训练!')
                break
    
    # 训练结束
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"总训练时间: {total_time/3600:.2f} 小时")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    print(f"最佳 IoU: {best_iou:.4f}")
    print("=" * 60)

    # ---- 保存 last pth ----
    last_pth_path = os.path.join(MODEL_SAVE_DIR, 'last.pth')
    torch.save({
        'epoch': NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': best_val_loss,
    }, last_pth_path)
    print(f'✓ 最终模型已保存到: {last_pth_path}')

    # ---- 推理速度测量 ----
    print('\n[Speed] 测量推理速度 ...')
    try:
        import torch as _torch
        model.eval()
        dummy = _torch.randn(1, 3, 512, 512).to(DEVICE)
        with _torch.no_grad():
            for _ in range(10):
                _ = model(dummy)
        if DEVICE != 'cpu' and _torch.cuda.is_available():
            _torch.cuda.synchronize()
        _t0 = time.time()
        with _torch.no_grad():
            for _ in range(50):
                _ = model(dummy)
        if DEVICE != 'cpu' and _torch.cuda.is_available():
            _torch.cuda.synchronize()
        speed_s = (time.time() - _t0) / 50
        print(f'  推理速度: {speed_s*1000:.2f} ms/image  ({speed_s:.4f} s/image)')
        speed_path = os.path.join(LOG_DIR, 'inference_speed.txt')
        with open(speed_path, 'w', encoding='utf-8') as sf:
            sf.write('Model: SCNN+SPACE ATTENTION+Unet\n')
            sf.write(f'推理速度: {speed_s:.6f} s/image  ({speed_s*1000:.2f} ms/image)\n')
            sf.write(f'输入尺寸: (3, 512, 512)\n')
            sf.write(f'最佳 IoU: {best_iou:.6f}\n')
        print(f'  速度结果已保存到: {speed_path}')
    except Exception as _e:
        print(f'  [Warning] 速度测量失败: {_e}')

    
    # 保存训练历史和绘制曲线
    save_training_history(history, LOG_DIR)
    plot_training_curves(history, LOG_DIR)
    
    # 关闭 TensorBoard 写入器
    writer.close()
    
    # 在测试集上评估
    print("\n在测试集上评估最佳模型...")
    best_model_path = os.path.join(MODEL_SAVE_DIR, 'best.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f'✓ 加载最佳模型 (Epoch {checkpoint["epoch"]})')
        
        test_loss, test_metrics = validate(model, test_loader, criterion, DEVICE)
        print(f'\n测试集结果:')
        print(f'  测试损失: {test_loss:.4f}')
        print(f'  测试 IoU: {test_metrics["iou"]:.4f}')
        print(f'  测试 Dice: {test_metrics["dice"]:.4f}')
        print(f'  测试 Precision: {test_metrics["precision"]:.4f}')
        print(f'  测试 Recall: {test_metrics["recall"]:.4f}')
        print(f'  测试 F1: {test_metrics["f1"]:.4f}')
        
        # 保存测试结果
        test_results = {
            'test_loss': test_loss,
            'test_metrics': test_metrics,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        test_results_path = os.path.join(LOG_DIR, 'test_results.json')
        with open(test_results_path, 'w') as f:
            json.dump(test_results, f, indent=2)
        print(f'✓ 测试结果已保存到: {test_results_path}')
    else:
        print(f'警告: 最佳模型文件不存在: {best_model_path}')
    
    print(f'\n所有训练文件已保存到:')
    print(f'  - 模型检查点: {MODEL_SAVE_DIR}')
    print(f'  - 训练日志: {LOG_DIR}')
    print(f'\n使用以下命令查看 TensorBoard:')
    print(f'  tensorboard --logdir={LOG_DIR}')


if __name__ == "__main__":
    main()
