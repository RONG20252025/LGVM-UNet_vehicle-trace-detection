
import os
import csv
import time
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataio.loader import get_dataset, get_dataset_path
from dataio.transformation import get_dataset_transformation
from utils.util import json_file_to_pyobj
from utils.visualiser import Visualiser
from utils.error_logger import ErrorLogger

from models import get_model


# ============================================================
# 辅助：从混淆矩阵计算 Precision / IoU / F1
# ============================================================
def compute_precision_iou_f1(error_dict):
    """
    尝试从 error_logger 收集的 stats 里提取 precision/iou/f1。
    Attention-Gated 框架的 get_segmentation_stats() 返回:
      Class_X_Dice, Class_X_IoU, Overall_Acc, Mean_IOU, Class_X_Prec 等。
    我们直接用这些值推算或透传。
    """
    precision = error_dict.get('Precision', None)
    iou       = error_dict.get('Mean_IOU', error_dict.get('Mean_IoU', None))
    f1        = error_dict.get('Mean_Dice', error_dict.get('Mean_F1', None))

    # 如果框架返回 Class_1_IoU 等细粒度指标，聚合一下
    iou_keys  = [k for k in error_dict if 'IoU' in k and k.startswith('Class_')]
    dice_keys = [k for k in error_dict if 'Dice' in k and k.startswith('Class_')]
    prec_keys = [k for k in error_dict if 'Prec' in k and k.startswith('Class_')]

    if iou is None and iou_keys:
        iou = float(np.mean([error_dict[k] for k in iou_keys]))
    if f1 is None and dice_keys:
        f1 = float(np.mean([error_dict[k] for k in dice_keys]))
    if precision is None and prec_keys:
        # 从每个类的 Precision 计算整体 Precision（按类别平均）
        precision = float(np.mean([error_dict[k] for k in prec_keys]))
    if precision is None and f1 is not None and iou is not None and iou > 0:
        # Dice ≈ F1; 如果还是没有 Precision，标记为 -1
        precision = -1.0

    return (
        float(precision) if precision is not None else -1.0,
        float(iou)       if iou       is not None else -1.0,
        float(f1)        if f1        is not None else -1.0,
    )


# ============================================================
# 推理速度测量（单张图平均，单位秒）
# ============================================================
def measure_inference_speed(model, input_shape, device, n_warmup=10, n_runs=50):
    """
    input_shape: (C, H, W) or (C, D, H, W) — 不含 batch 维
    返回单张图平均推理时间（秒）
    """
    model.eval()
    dummy = torch.randn(1, *input_shape).to(device)
    # warm up
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    return elapsed / n_runs


def train(arguments):

    # Parse input arguments
    json_filename = arguments.config
    network_debug = arguments.debug

    # Load options
    json_opts   = json_file_to_pyobj(json_filename)
    train_opts  = json_opts.training
    model_opts  = json_opts.model

    # ---- 命令行参数覆盖 ----
    # 先保存命令行参数的值
    cli_epochs = arguments.epochs
    cli_num_workers = arguments.num_workers
    cli_batch_size = arguments.batch_size
    
    if cli_epochs is not None:
        print(f'[CLI Override] n_epochs: {cli_epochs}')
    if cli_num_workers is not None:
        print(f'[CLI Override] num_workers: {cli_num_workers}')
    if cli_batch_size is not None:
        print(f'[CLI Override] batch_size: {cli_batch_size}')

    # Architecture type
    arch_type = train_opts.arch_type

    # Setup Dataset and Augmentation
    ds_class     = get_dataset(arch_type)
    ds_path      = get_dataset_path(arch_type, json_opts.data_path)
    ds_transform = get_dataset_transformation(arch_type, opts=json_opts.augmentation)

    # Setup the NN Model
    model = get_model(json_opts.model)
    if network_debug:
        print('# of pars: ', model.get_number_parameters())
        print('fp time: {0:.3f} sec\tbp time: {1:.3f} sec per sample'.format(*model.get_fp_bp_time()))
        exit()

    # Setup Data Loader
    # 使用命令行覆盖的值，否则默认16
    num_workers = cli_num_workers if cli_num_workers is not None else 16
    batch_size  = cli_batch_size if cli_batch_size is not None else 16
    
    train_dataset = ds_class(ds_path, split='train',      transform=ds_transform['train'], preload_data=train_opts.preloadData)
    valid_dataset = ds_class(ds_path, split='validation', transform=ds_transform['valid'], preload_data=train_opts.preloadData)
    test_dataset  = ds_class(ds_path, split='test',       transform=ds_transform['valid'], preload_data=train_opts.preloadData)
    train_loader  = DataLoader(dataset=train_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=True)
    valid_loader  = DataLoader(dataset=valid_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=False)
    test_loader   = DataLoader(dataset=test_dataset,  num_workers=num_workers, batch_size=batch_size, shuffle=False)

    # Visualisation Parameters
    visualizer   = Visualiser(json_opts.visualisation, save_dir=model.save_dir)
    error_logger = ErrorLogger()

    # ---- 日志文件准备 ----
    log_dir = model.save_dir
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, 'training_log.csv')
    csv_file = open(csv_path, 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['epoch', 'split',
                         'precision', 'iou', 'f1',
                         'mean_dice', 'mean_iou', 'overall_acc',
                         'loss'])

    # Training Function
    model.set_scheduler(train_opts)
    best_metric   = -1.0   # 用 IoU 作为最优判据
    best_epoch    = -1

    # 使用命令行覆盖的值，否则使用 JSON 配置
    n_epochs = cli_epochs if cli_epochs is not None else train_opts.n_epochs

    for epoch in range(model.which_epoch, n_epochs):
        print('(epoch: %d, total # iters: %d)' % (epoch, len(train_loader)))

        # Training Iterations
        for epoch_iter, (images, labels) in tqdm(enumerate(train_loader, 1), total=len(train_loader)):
            model.set_input(images, labels)
            model.optimize_parameters()
            errors = model.get_current_errors()
            error_logger.update(errors, split='train')

        # Validation and Testing Iterations
        for loader, split in zip([valid_loader, test_loader], ['validation', 'test']):
            for epoch_iter, (images, labels) in tqdm(enumerate(loader, 1), total=len(loader)):
                model.set_input(images, labels)
                model.validate()
                errors = model.get_current_errors()
                stats  = model.get_segmentation_stats()
                error_logger.update({**errors, **stats}, split=split)
                visuals = model.get_current_visuals()
                visualizer.display_current_results(visuals, epoch=epoch, save_result=False)

        # Update plots
        for split in ['train', 'validation', 'test']:
            visualizer.plot_current_errors(epoch, error_logger.get_errors(split), split_name=split)
            visualizer.print_current_errors(epoch, error_logger.get_errors(split), split_name=split)

        # ---- 写 CSV 日志（precision / iou / f1 三项必须有）----
        for split in ['validation', 'test']:
            errs = error_logger.get_errors(split)
            precision, iou, f1 = compute_precision_iou_f1(errs)
            mean_dice    = errs.get('Mean_Dice',    errs.get('Mean_F1',  -1.0))
            mean_iou     = errs.get('Mean_IOU',     errs.get('Mean_IoU', iou))
            overall_acc  = errs.get('Overall_Acc',  -1.0)
            loss_val     = errs.get('loss',          -1.0)
            csv_writer.writerow([epoch, split,
                                  f'{precision:.6f}', f'{iou:.6f}', f'{f1:.6f}',
                                  f'{mean_dice:.6f}',  f'{mean_iou:.6f}',
                                  f'{overall_acc:.6f}', f'{loss_val:.6f}'])
            print(f'  [{split}] Epoch {epoch:3d} | Precision={precision:.4f}  IoU={iou:.4f}  F1={f1:.4f}')
        csv_file.flush()

        # ---- 保存 best pth（基于验证集 IoU）----
        val_errs = error_logger.get_errors('validation')
        _, current_iou, _ = compute_precision_iou_f1(val_errs)
        if current_iou > best_metric:
            best_metric = current_iou
            best_epoch  = epoch
            model.save('best')
            print(f'  >> Best model updated at epoch {epoch} (IoU={best_metric:.4f})')

        error_logger.reset()

        # ---- 每隔 save_epoch_freq 保存一次 + 每轮都保存 last ----
        if epoch % train_opts.save_epoch_freq == 0:
            model.save(epoch)
        model.save('last')   # 覆盖式保存最新权重

        model.update_learning_rate()

    csv_file.close()
    print(f'\nTraining done. Best epoch: {best_epoch}, Best IoU: {best_metric:.4f}')
    print(f'Log saved to: {csv_path}')

    # ---- 训练结束后测量推理速度 ----
    print('\n[Speed] Measuring inference speed ...')
    try:
        device = next(model.net.parameters()).device
        # 从 JSON 推断输入形状
        aug_cfg  = json_opts.augmentation
        arch_key = list(vars(aug_cfg).keys())[0] if hasattr(aug_cfg, '__dict__') else arch_type
        try:
            patch = getattr(aug_cfg, arch_key)['patch_size']   # e.g. [512, 512, 1]
            # 去掉深度为1的维度，得到 (C, H, W)
            C = model_opts.input_nc if hasattr(model_opts, 'input_nc') else 1
            spatial = [s for s in patch if s > 1]
            input_shape = (C, *spatial)
        except Exception:
            input_shape = (1, 256, 256)

        speed_s = measure_inference_speed(model.net, input_shape, device)
        print(f'  Inference speed: {speed_s*1000:.2f} ms/image  ({speed_s:.4f} s/image)')
        speed_path = os.path.join(log_dir, 'inference_speed.txt')
        with open(speed_path, 'w') as f:
            f.write(f'Inference Speed (single image)\n')
            f.write(f'  Input shape : {input_shape}\n')
            f.write(f'  Speed       : {speed_s:.6f} s/image  ({speed_s*1000:.2f} ms/image)\n')
            f.write(f'  Best epoch  : {best_epoch}\n')
            f.write(f'  Best IoU    : {best_metric:.6f}\n')
        print(f'  Speed result saved to: {speed_path}')
    except Exception as e:
        print(f'  [Warning] Speed measurement failed: {e}')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='CNN Seg Training Function')
    parser.add_argument('-c', '--config', help='training config file', required=True)
    parser.add_argument('-d', '--debug',  help='returns number of parameters and bp/fp runtime', action='store_true')
    parser.add_argument('-e', '--epochs',  type=int, default=None, help='override number of epochs')
    parser.add_argument('-w', '--num_workers', type=int, default=None, help='override num_workers for DataLoader')
    parser.add_argument('-b', '--batch_size', type=int, default=None, help='override batch_size')
    args = parser.parse_args()

    train(args)
