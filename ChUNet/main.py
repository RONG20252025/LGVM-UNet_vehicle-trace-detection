'''
Channel-UNet  —  NEU-DET 钢材缺陷分割训练脚本
作者改编自 zhujunwen (Guangdong University of Technology)
新增功能:
  * NEU-DET 数据集支持 (BBox XML → 二值 Mask)
  * 24 小时时间驱动训练 (--train_hours 参数)
  * 每轮输出 IoU / Dice / Precision / Recall / F1 / mAP
  * 混合精度训练 (AMP) 节省 VRAM
  * 最优模型自动保存 + 定期 Checkpoint
  * 实时进度条 + 彩色终端输出
'''

import argparse
import logging
import os
import time
import sys
import math
import io

import torch
import matplotlib
matplotlib.use('Agg')   # 非交互式后端，避免训练时弹窗
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from torch.utils.data import DataLoader
from torch import autograd, optim
from torch.amp import GradScaler, autocast

import numpy as np

# ── 模型导入 ──────────────────────────────────────────────────────────
from UNet import Unet, resnet34_unet
from attention_unet import AttU_Net
from channel_unet import myChannelUnet
from r2unet import R2U_Net
from segnet import SegNet
from unetpp import NestedUNet
from fcn import get_fcn8s
from dataset import *
from torchvision.transforms import transforms
from plot import loss_plot, metrics_plot
from torchvision.models import vgg16

# ── 强制 UTF-8 输出（解决 Windows GBK 控制台无法显示 emoji 的问题） ──────
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ── ANSI 颜色 (Windows 需要启用 VT 模式) ─────────────────────────────
try:
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    _COLOR = True
except Exception:
    _COLOR = False

def _c(code, text):
    if _COLOR:
        return f"\033[{code}m{text}\033[0m"
    return text

GREEN  = lambda t: _c('92', t)
YELLOW = lambda t: _c('93', t)
CYAN   = lambda t: _c('96', t)
RED    = lambda t: _c('91', t)
BOLD   = lambda t: _c('1',  t)


# ════════════════════════════════════════════════════════════════════════
# 参数解析
# ════════════════════════════════════════════════════════════════════════
def getArgs():
    parse = argparse.ArgumentParser(description='Channel-UNet 钢材缺陷分割训练')
    parse.add_argument('--deepsupervision', default=0)
    parse.add_argument('--action',      type=str,   default='train&test',
                       help='train / test / train&test')
    parse.add_argument('--epoch',       type=int,   default=500,
                       help='最大训练轮数（配合 train_hours 使用）')
    parse.add_argument('--train_hours', type=float, default=2.0,
                       help='最长训练时间（小时），超时后保存并退出')
    parse.add_argument('--arch', '-a',  default='myChannelUnet',
                       help='UNet/resnet34_unet/unet++/myChannelUnet/Attention_UNet/segnet/r2unet/fcn8s')
    parse.add_argument('--batch_size',  type=int,   default=2,
                       help='批大小，RTX 3050 4GB 建议 2~4')
    parse.add_argument('--dataset',     default='neudet',
                       help='数据集: neudet / liver / seg / ...')
    parse.add_argument('--img_size',    type=int,   default=128,
                       help='输入图像统一尺寸')
    parse.add_argument('--lr',          type=float, default=1e-4,
                       help='初始学习率')
    # NEU-DET 数据集路径
    parse.add_argument('--neu_images',
                       default=r'D:\Users\12404\Documents\钢材检测系统\flask-system-status - 副本\IMAGES',
                       help='NEU-DET IMAGES 文件夹路径')
    parse.add_argument('--neu_annotations',
                       default=r'D:\Users\12404\Documents\钢材检测系统\flask-system-status - 副本\ANNOTATIONS',
                       help='NEU-DET ANNOTATIONS 文件夹路径')
    parse.add_argument('--log_dir',     default='result/log')
    parse.add_argument('--threshold',   type=float, default=None)
    parse.add_argument('--amp',         action='store_true', default=True,
                       help='启用混合精度训练 (AMP)，节省 VRAM')
    # checkpoint 间隔（每隔多少轮强制保存一次）
    parse.add_argument('--ckpt_interval', type=int, default=5)
    args = parse.parse_args()
    return args


# ════════════════════════════════════════════════════════════════════════
# 日志
# ════════════════════════════════════════════════════════════════════════
def getLog(args):
    dirname = os.path.join(args.log_dir, args.arch,
                           str(args.batch_size), str(args.dataset),
                           str(args.epoch))
    filename = dirname + '/log.log'
    os.makedirs(dirname, exist_ok=True)
    logging.basicConfig(
        filename=filename,
        level=logging.DEBUG,
        format='%(asctime)s:%(levelname)s:%(message)s'
    )
    return logging


# ════════════════════════════════════════════════════════════════════════
# 模型
# ════════════════════════════════════════════════════════════════════════
def getModel(args):
    if args.arch == 'UNet':
        model = Unet(3, 1).to(device)
    elif args.arch == 'resnet34_unet':
        model = resnet34_unet(1, pretrained=False).to(device)
    elif args.arch == 'unet++':
        args.deepsupervision = True
        model = NestedUNet(args, 3, 1).to(device)
    elif args.arch == 'Attention_UNet':
        model = AttU_Net(3, 1).to(device)
    elif args.arch == 'segnet':
        model = SegNet(3, 1).to(device)
    elif args.arch == 'r2unet':
        model = R2U_Net(3, 1).to(device)
    elif args.arch == 'myChannelUnet':
        model = myChannelUnet(3, 1).to(device)
    elif args.arch == 'fcn8s':
        model = get_fcn8s(1).to(device)
    else:
        raise ValueError(f"未知模型架构: {args.arch}")
    return model


# ════════════════════════════════════════════════════════════════════════
# 数据集
# ════════════════════════════════════════════════════════════════════════
def getDataset(args):
    train_dataloaders = val_dataloaders = test_dataloaders = None

    if args.dataset == 'neudet':
        # ── NEU-DET 钢材缺陷数据集 ──────────────────────────────────
        common_kw = dict(
            images_dir=args.neu_images,
            annotations_dir=args.neu_annotations,
            img_size=args.img_size,
            transform=x_transforms,
            target_transform=y_transforms,
        )
        train_dataset = NEUDETDataset(state='train', augment=True,  **common_kw)
        val_dataset   = NEUDETDataset(state='val',   augment=False, **common_kw)
        train_dataloaders = DataLoader(
            train_dataset, batch_size=args.batch_size,
            shuffle=True, num_workers=0, pin_memory=False,
            drop_last=True
        )
        val_dataloaders = DataLoader(
            val_dataset, batch_size=1,
            shuffle=False, num_workers=0, pin_memory=False
        )
        test_dataloaders = val_dataloaders

    elif args.dataset == 'liver':
        train_dataset = LiverDataset('train', transform=x_transforms, target_transform=y_transforms)
        train_dataloaders = DataLoader(train_dataset, batch_size=args.batch_size)
        val_dataset = LiverDataset('val', transform=x_transforms, target_transform=y_transforms)
        val_dataloaders = DataLoader(val_dataset, batch_size=1)
        test_dataloaders = val_dataloaders

    elif args.dataset == 'seg':
        train_dataset = segDataset('train', transform=x_transforms, target_transform=y_transforms)
        train_dataloaders = DataLoader(train_dataset, batch_size=args.batch_size)
        val_dataset = segDataset('val', transform=x_transforms, target_transform=y_transforms)
        val_dataloaders = DataLoader(val_dataset, batch_size=1)
        test_dataset = segDataset('test', transform=x_transforms, target_transform=y_transforms)
        test_dataloaders = DataLoader(test_dataset, batch_size=1)

    else:
        raise ValueError(f"未知数据集: {args.dataset}，请检查 --dataset 参数")

    return train_dataloaders, val_dataloaders, test_dataloaders


# ════════════════════════════════════════════════════════════════════════
# 指标计算（内存中直接计算，不读磁盘文件）
# ════════════════════════════════════════════════════════════════════════
def compute_metrics_from_arrays(pred_np: np.ndarray, mask_np: np.ndarray,
                                 threshold: float = 0.5):
    """
    pred_np  : float32 [0,1]，模型输出（已从 GPU 移到 CPU）
    mask_np  : float32 [0,1]，真实 Mask
    返回: iou, dice, precision, recall, f1
    """
    pred_bin = (pred_np >= threshold).astype(np.int32)
    mask_bin = (mask_np >= 0.5).astype(np.int32)

    TP = int(np.sum(pred_bin & mask_bin))
    FP = int(np.sum(pred_bin & (1 - mask_bin)))
    FN = int(np.sum((1 - pred_bin) & mask_bin))
    TN = int(np.sum((1 - pred_bin) & (1 - mask_bin)))

    iou       = TP / (TP + FP + FN + 1e-8)
    dice      = 2 * TP / (2 * TP + FP + FN + 1e-8)
    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    return iou, dice, precision, recall, f1


def compute_ap(pred_np: np.ndarray, mask_np: np.ndarray,
               n_thresholds: int = 10):
    """
    简化版 AP：在多个阈值下计算 Precision-Recall 曲线面积。
    对于二值分割，AP ≈ mAP（只有一类前景）。
    """
    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    precisions, recalls = [1.0], [0.0]

    mask_bin = (mask_np >= 0.5).astype(np.int32)

    for t in thresholds:
        pred_bin = (pred_np >= t).astype(np.int32)
        TP = int(np.sum(pred_bin & mask_bin))
        FP = int(np.sum(pred_bin & (1 - mask_bin)))
        FN = int(np.sum((1 - pred_bin) & mask_bin))
        precision = TP / (TP + FP + 1e-8)
        recall    = TP / (TP + FN + 1e-8)
        precisions.append(precision)
        recalls.append(recall)

    precisions.append(0.0)
    recalls.append(1.0)

    # 梯形积分
    precisions = np.array(precisions)
    recalls    = np.array(recalls)
    # 按 recall 升序排列
    order = np.argsort(recalls)
    recalls    = recalls[order]
    precisions = precisions[order]
    ap = float(np.trapz(precisions, recalls))
    return max(0.0, ap)


# ════════════════════════════════════════════════════════════════════════
# 保存模型
# ════════════════════════════════════════════════════════════════════════
def save_model(model, args, suffix='best'):
    os.makedirs('./saved_model', exist_ok=True)
    path = f'./saved_model/{args.arch}_{args.batch_size}_{args.dataset}_{suffix}.pth'
    torch.save(model.state_dict(), path)
    return path


# ════════════════════════════════════════════════════════════════════════
# 验证
# ════════════════════════════════════════════════════════════════════════
def val(model, best_iou, val_dataloaders):
    model.eval()
    n = len(val_dataloaders)
    iou_sum = dice_sum = prec_sum = rec_sum = f1_sum = ap_sum = 0.0

    with torch.no_grad():
        for x, y, pic, mask_path in val_dataloaders:
            x = x.to(device)
            with autocast(device_type='cuda', enabled=args.amp):
                out = model(x)

            if args.deepsupervision:
                pred_raw = out[-1]
            else:
                pred_raw = out

            # 模型输出 logits，需 sigmoid 映射到 [0,1]
            pred = torch.sigmoid(pred_raw)
            pred = torch.squeeze(pred).cpu().numpy()
            if pred.ndim == 0:          # batch=1 时可能退化为标量
                pred = np.array([[pred]])

            # mask 从 Tensor 转为 numpy
            mask_arr = torch.squeeze(y).cpu().numpy()

            iou, dice, precision, recall, f1 = compute_metrics_from_arrays(pred, mask_arr)
            ap = compute_ap(pred, mask_arr)

            iou_sum  += iou
            dice_sum += dice
            prec_sum += precision
            rec_sum  += recall
            f1_sum   += f1
            ap_sum   += ap

    aver_iou  = iou_sum  / n
    aver_dice = dice_sum / n
    aver_prec = prec_sum / n
    aver_rec  = rec_sum  / n
    aver_f1   = f1_sum   / n
    aver_ap   = ap_sum   / n   # mAP (单类 = AP)

    # 根据 IoU 着色
    iou_str = GREEN(f'{aver_iou:.4f}') if aver_iou >= 0.6 else YELLOW(f'{aver_iou:.4f}')

    print(
        f"  {CYAN('Val')}  "
        f"IoU={iou_str}  "
        f"Dice={GREEN(f'{aver_dice:.4f}')}  "
        f"Prec={aver_prec:.4f}  "
        f"Rec={aver_rec:.4f}  "
        f"F1={aver_f1:.4f}  "
        f"mAP={YELLOW(f'{aver_ap:.4f}')}"
    )
    logging.info(
        f'Val IoU={aver_iou:.4f} Dice={aver_dice:.4f} '
        f'Prec={aver_prec:.4f} Rec={aver_rec:.4f} F1={aver_f1:.4f} mAP={aver_ap:.4f}'
    )

    improved = aver_iou > best_iou
    if improved:
        best_iou = aver_iou
        path = save_model(model, args, suffix='best')
        print(f"  {GREEN('★ 新最优模型已保存')} → {path}  (IoU={aver_iou:.4f})")
        logging.info(f'保存最优模型: IoU={aver_iou:.4f} → {path}')

    return best_iou, aver_iou, aver_dice, aver_prec, aver_rec, aver_f1, aver_ap


# ════════════════════════════════════════════════════════════════════════
# 训练（时间驱动）
# ════════════════════════════════════════════════════════════════════════
def train(model, criterion, optimizer, train_dataloader, val_dataloader, args):
    max_seconds = args.train_hours * 3600
    use_amp = args.amp
    scaler   = GradScaler('cuda', enabled=use_amp) if use_amp else None

    # 余弦退火学习率调度
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    best_iou = 0.0
    epoch    = 0

    # 记录历史
    loss_list = []
    iou_list  = []
    dice_list = []
    prec_list = []
    rec_list  = []
    f1_list   = []
    ap_list   = []

    train_start = time.time()

    print(BOLD('\n' + '=' * 65))
    print(BOLD(f'  开始训练 | 模型: {args.arch} | 数据集: {args.dataset}'))
    print(BOLD(f'  批大小: {args.batch_size} | 图像尺寸: {args.img_size}'))
    print(BOLD(f'  最长训练时间: {args.train_hours} 小时'))
    print(BOLD(f'  设备: {device}  |  AMP混合精度: {args.amp}'))
    print(BOLD('=' * 65 + '\n'))

    while epoch < args.epoch:
        elapsed = time.time() - train_start
        remaining = max_seconds - elapsed

        if remaining <= 0:
            print(YELLOW(f'\n⏰ 已达到 {args.train_hours} 小时训练上限，正常退出。'))
            logging.info(f'训练时间到达上限 {args.train_hours}h，退出。')
            break

        model.train()
        epoch_loss = 0.0
        step = 0
        dt_size = len(train_dataloader.dataset)
        total_steps = math.ceil(dt_size / args.batch_size)

        elapsed_h = elapsed / 3600
        remain_h  = remaining / 3600

        print(BOLD(f'\nEpoch [{epoch+1}]') +
              f'  已用: {elapsed_h:.2f}h  剩余: {remain_h:.2f}h  '
              f'lr={scheduler.get_last_lr()[0]:.2e}')
        print('-' * 55)

        for x, y, _, mask in train_dataloader:
            step += 1
            inputs = x.to(device)
            labels = y.to(device)

            optimizer.zero_grad()

            with autocast(device_type='cuda', enabled=use_amp):
                if args.deepsupervision:
                    outputs = model(inputs)
                    loss = sum(criterion(o, labels) for o in outputs) / len(outputs)
                else:
                    output = model(inputs)
                    loss = criterion(output, labels)

            if args.threshold is not None and loss.item() <= args.threshold:
                continue

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()

            # 进度条（使用 ASCII 兼容 Windows GBK 控制台）
            pct    = step / total_steps
            bar_w  = 30
            filled = int(bar_w * pct)
            bar    = '=' * filled + '-' * (bar_w - filled)
            try:
                sys.stdout.write(
                    f'\r  [{bar}] {step}/{total_steps}  '
                    f'loss={loss.item():.4f}'
                )
                sys.stdout.flush()
            except UnicodeEncodeError:
                sys.stdout.write(
                    f'\r  [{filled*">"}{(bar_w-filled)*"-"}] '
                    f'{step}/{total_steps}  loss={loss.item():.4f}'
                )
                sys.stdout.flush()

        print()  # 换行

        scheduler.step(epoch)
        loss_list.append(epoch_loss)

        print(f"  epoch_loss={epoch_loss:.4f}")
        logging.info(f'Epoch {epoch+1} loss={epoch_loss:.4f}')

        # ── 验证 ──────────────────────────────────────────────────
        best_iou, iou, dice, prec, rec, f1, ap = val(
            model, best_iou, val_dataloader
        )
        iou_list.append(iou)
        dice_list.append(dice)
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)
        ap_list.append(ap)

        # ── 定期 Checkpoint ───────────────────────────────────────
        if (epoch + 1) % args.ckpt_interval == 0:
            path = save_model(model, args, suffix=f'epoch{epoch+1}')
            print(f"  {CYAN('💾 Checkpoint 保存')} → {path}")

        epoch += 1

    # ── 训练结束，绘图 ────────────────────────────────────────────
    print(BOLD('\n' + '=' * 65))
    print(BOLD(f'  训练完成！共 {epoch} 轮，最优 IoU={best_iou:.4f}'))
    print(BOLD('=' * 65))
    logging.info(f'训练完成，共 {epoch} 轮，最优 IoU={best_iou:.4f}')

    # 绘制 Loss 曲线
    try:
        loss_plot(args, loss_list)
        metrics_plot(args, 'iou&dice', iou_list, dice_list)
        metrics_plot(args, 'precision&recall', prec_list, rec_list)
        metrics_plot(args, 'mAP', ap_list)
    except Exception as e:
        print(f"[警告] 绘图失败: {e}")

    return model


# ════════════════════════════════════════════════════════════════════════
# 测试
# ════════════════════════════════════════════════════════════════════════
def test(val_dataloaders, save_predict=False):
    logging.info('final test........')
    save_dir = None
    if save_predict:
        save_dir = os.path.join('./saved_predict', args.arch,
                                str(args.batch_size), str(args.epoch), args.dataset)
        os.makedirs(save_dir, exist_ok=True)

    # 加载最优模型
    best_path = f'./saved_model/{args.arch}_{args.batch_size}_{args.dataset}_best.pth'
    if not os.path.exists(best_path):
        # 回退到 epoch 路径
        best_path = f'./saved_model/{args.arch}_{args.batch_size}_{args.dataset}_{args.epoch}.pth'
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    n = len(val_dataloaders)
    iou_sum = dice_sum = prec_sum = rec_sum = ap_sum = 0.0
    img_count = 0

    print(BOLD('\n── 最终测试 ──'))
    with torch.no_grad():
        for pic, y, pic_path, mask_path in val_dataloaders:
            pic = pic.to(device)
            with autocast(device_type='cuda', enabled=args.amp):
                out = model(pic)

            # 模型输出 logits，需 sigmoid 映射到 [0,1]
            if args.deepsupervision:
                pred = torch.sigmoid(out[-1])
            else:
                pred = torch.sigmoid(out)
            pred = torch.squeeze(pred).cpu().numpy()
            if pred.ndim == 0:
                pred = np.array([[pred]])

            mask_arr = torch.squeeze(y).cpu().numpy()

            iou, dice, precision, recall, f1 = compute_metrics_from_arrays(pred, mask_arr)
            ap = compute_ap(pred, mask_arr)

            iou_sum  += iou
            dice_sum += dice
            prec_sum += precision
            rec_sum  += recall
            ap_sum   += ap
            img_count += 1

            print(f"  [{img_count:04d}] "
                  f"IoU={iou:.4f}  Dice={dice:.4f}  "
                  f"Prec={precision:.4f}  Rec={recall:.4f}  AP={ap:.4f}")

            # 保存预测图
            if save_predict and save_dir:
                fname = os.path.basename(pic_path[0])
                pred_uint8 = (pred * 255).astype(np.uint8)
                cv2_path = os.path.join(save_dir, fname)
                import cv2 as _cv2
                _cv2.imwrite(cv2_path, pred_uint8)

    m_iou  = iou_sum  / n
    m_dice = dice_sum / n
    m_prec = prec_sum / n
    m_rec  = rec_sum  / n
    m_ap   = ap_sum   / n

    print(BOLD('\n┌─ 测试集汇总 ─────────────────────────────────────'))
    print(f'│  mIoU      = {GREEN(f"{m_iou:.4f}")}')
    print(f'│  Dice      = {GREEN(f"{m_dice:.4f}")}')
    print(f'│  Precision = {m_prec:.4f}')
    print(f'│  Recall    = {m_rec:.4f}')
    print(f'│  mAP       = {YELLOW(f"{m_ap:.4f}")}')
    print(BOLD('└────────────────────────────────────────────────'))

    logging.info(
        f'Test mIoU={m_iou:.4f} Dice={m_dice:.4f} '
        f'Prec={m_prec:.4f} Rec={m_rec:.4f} mAP={m_ap:.4f}'
    )


# ════════════════════════════════════════════════════════════════════════
# 主程序
# ════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    # ── Transform 定义 ────────────────────────────────────────────
    x_transforms = transforms.Compose([
        transforms.ToTensor(),             # [0,1]
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # [-1,1]
    ])
    y_transforms = transforms.ToTensor()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args   = getArgs()
    logging = getLog(args)

    print(BOLD('\n' + '★' * 10 + ' Channel-UNet 钢材缺陷分割 ' + '★' * 10))
    print(f'  设备:    {device}')
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f'  GPU:     {gpu.name}  ({gpu.total_memory // 1024 // 1024} MB)')
    print(f'  模型:    {args.arch}')
    print(f'  数据集:  {args.dataset}')
    print(f'  批大小:  {args.batch_size}')
    print(f'  图像:    {args.img_size}×{args.img_size}')
    print(f'  训练:    最多 {args.train_hours} 小时 / {args.epoch} 轮')
    print(f'  AMP:     {args.amp}')
    print('  ' + '─' * 50)

    model = getModel(args)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  参数量:  总计 {total_params/1e6:.2f}M  可训练 {train_params/1e6:.2f}M')

    train_dataloaders, val_dataloaders, test_dataloaders = getDataset(args)

    # 损失函数：BCEWithLogitsLoss + Soft Dice Loss 联合
    # BCEWithLogitsLoss（不应用 sigmoid）完全兼容 AMP 混合精度
    bce_logits_loss = torch.nn.BCEWithLogitsLoss()

    def combined_loss(pred, target):
        bce = bce_logits_loss(pred, target)
        # Soft Dice（先 sigmoid 再算 Dice，与原版行为一致）
        smooth = 1e-5
        pred_sigmoid = torch.sigmoid(pred).view(-1)
        tgt_f  = target.view(-1)
        intersection = (pred_sigmoid * tgt_f).sum()
        dice = 1 - (2. * intersection + smooth) / (pred_sigmoid.sum() + tgt_f.sum() + smooth)
        return 0.5 * bce + 0.5 * dice

    criterion = combined_loss

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    os.makedirs('./saved_model', exist_ok=True)

    if 'train' in args.action:
        train(model, criterion, optimizer, train_dataloaders, val_dataloaders, args)
    if 'test' in args.action:
        test(test_dataloaders, save_predict=True)
