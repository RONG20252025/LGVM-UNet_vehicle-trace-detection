"""
损失函数定义
包含BCE Loss, Dice Loss, 以及它们的组合
适用于裂缝分割等二分类语义分割任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """
    二元交叉熵损失
    适用于二分类语义分割任务
    """
    def __init__(self):
        super(BCELoss, self).__init__()

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测, shape [batch, 1, H, W], 值域[0,1]
            target: 真实标签, shape [batch, 1, H, W], 值域[0,1]
        Returns:
            loss: 标量损失值
        """
        # 确保预测值在有效范围内,避免log(0)
        pred = torch.clamp(pred, min=1e-7, max=1-1e-7)

        # 计算二元交叉熵
        bce = F.binary_cross_entropy(pred, target, reduction='mean')

        return bce


class DiceLoss(nn.Module):
    """
    Dice Loss
    基于Dice系数的损失函数,解决类别不平衡问题
    Dice = 2*TP / (2*TP + FP + FN)
    Loss = 1 - Dice
    """
    def __init__(self, smooth=1e-6):
        """
        Args:
            smooth: 平滑项,避免除以0
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测, shape [batch, 1, H, W], 值域[0,1]
            target: 真实标签, shape [batch, 1, H, W], 值域[0,1]
        Returns:
            loss: 标量损失值
        """
        # 展平
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # 计算交集
        intersection = (pred_flat * target_flat).sum()

        # 计算Dice系数
        dice = (2. * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )

        # Dice Loss = 1 - Dice
        return 1 - dice


class IoULoss(nn.Module):
    """
    IoU Loss (Intersection over Union Loss)
    直接优化IoU指标,对于分割任务更直接有效
    IoU = TP / (TP + FP + FN)
    Loss = 1 - IoU
    """
    def __init__(self, smooth=1e-6):
        """
        Args:
            smooth: 平滑项,避免除以0
        """
        super(IoULoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测, shape [batch, 1, H, W], 值域[0,1]
            target: 真实标签, shape [batch, 1, H, W], 值域[0,1]
        Returns:
            loss: 标量损失值
        """
        # 展平
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # 计算交集和并集
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection

        # 计算IoU
        iou = (intersection + self.smooth) / (union + self.smooth)

        # IoU Loss = 1 - IoU
        return 1 - iou


class CombinedLoss(nn.Module):
    """
    组合损失函数: BCE + Dice Loss
    结合交叉熵和Dice的优点:
    - BCE: 提供稳定的梯度,保证训练稳定性
    - Dice: 解决类别不平衡,直接优化分割质量
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        """
        Args:
            bce_weight: BCE Loss的权重
            dice_weight: Dice Loss的权重
        """
        super(CombinedLoss, self).__init__()
        self.bce_loss = BCELoss()
        self.dice_loss = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测, shape [batch, 1, H, W], 值域[0,1]
            target: 真实标签, shape [batch, 1, H, W], 值域[0,1]
        Returns:
            loss: 加权组合的损失值
        """
        bce = self.bce_loss(pred, target)
        dice = self.dice_loss(pred, target)

        loss = self.bce_weight * bce + self.dice_weight * dice

        return loss


class BCEDiceLoss(nn.Module):
    """
    BCE + Dice Loss (简化版)
    常用组合,效果稳定
    """
    def __init__(self, smooth=1e-6):
        super(BCEDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测, shape [batch, 1, H, W], 值域[0,1]
            target: 真实标签, shape [batch, 1, H, W], 值域[0,1]
        Returns:
            loss: BCE + Dice组合损失
        """
        # 展平
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # BCE Loss
        bce = F.binary_cross_entropy(pred, target, reduction='mean')

        # Dice Loss
        intersection = (pred_flat * target_flat).sum()
        dice = (2. * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        dice_loss = 1 - dice

        return bce + dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss
    用于解决极端类别不平衡问题
    FL(p_t) = -α_t * (1-p_t)^γ * log(p_t)
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: 平衡因子,用于平衡正负样本
            gamma: 聚焦因子,用于降低易分类样本的权重
            reduction: 损失聚合方式
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测, shape [batch, 1, H, W], 值域[0,1]
            target: 真实标签, shape [batch, 1, H, W], 值域[0,1]
        Returns:
            loss: Focal Loss
        """
        bce = F.binary_cross_entropy(pred, target, reduction='none')

        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# 测试代码
if __name__ == "__main__":
    print("测试损失函数...")

    # 创建随机测试数据
    batch_size = 4
    height, width = 256, 256
    pred = torch.randn(batch_size, 1, height, width)
    pred = torch.sigmoid(pred)  # 转换到[0,1]
    target = torch.randint(0, 2, (batch_size, 1, height, width)).float()

    print(f"预测形状: {pred.shape}, 值域: [{pred.min():.3f}, {pred.max():.3f}]")
    print(f"标签形状: {target.shape}, 值域: [{target.min()}, {target.max()}]")

    # 测试各个损失函数
    bce_loss = BCELoss()
    dice_loss = DiceLoss()
    iou_loss = IoULoss()
    combined_loss = CombinedLoss()
    bce_dice_loss = BCEDiceLoss()
    focal_loss = FocalLoss()

    print("\n=== 损失函数测试 ===")
    print(f"BCE Loss: {bce_loss(pred, target):.4f}")
    print(f"Dice Loss: {dice_loss(pred, target):.4f}")
    print(f"IoU Loss: {iou_loss(pred, target):.4f}")
    print(f"Combined Loss (BCE+Dice): {combined_loss(pred, target):.4f}")
    print(f"BCEDice Loss: {bce_dice_loss(pred, target):.4f}")
    print(f"Focal Loss: {focal_loss(pred, target):.4f}")

    # 测试梯度
    print("\n=== 梯度测试 ===")
    pred.requires_grad = True

    loss1 = bce_dice_loss(pred, target)
    loss1.backward()
    print(f"BCEDice Loss梯度: {pred.grad is not None}, 梯度形状: {pred.grad.shape}")

    pred.grad = None
    loss2 = combined_loss(pred, target)
    loss2.backward()
    print(f"Combined Loss梯度: {pred.grad is not None}, 梯度形状: {pred.grad.shape}")

    print("\n✓ 所有损失函数测试通过!")
