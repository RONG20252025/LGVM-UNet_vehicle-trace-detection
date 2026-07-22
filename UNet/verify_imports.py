"""
验证损失函数导入和基本功能
"""
from losses import BCELoss, DiceLoss, IoULoss, BCEDiceLoss, FocalLoss
import torch

print("Loss functions imported successfully")

# 测试
pred = torch.randn(2, 1, 256, 256)
pred = torch.sigmoid(pred)
target = torch.randint(0, 2, (2, 1, 256, 256)).float()

print(f"预测形状: {pred.shape}, 标签形状: {target.shape}")

bce_loss = BCELoss()
dice_loss = DiceLoss()
iou_loss = IoULoss()
bce_dice_loss = BCEDiceLoss()
focal_loss = FocalLoss()

print(f"BCE Loss: {bce_loss(pred, target):.4f}")
print(f"Dice Loss: {dice_loss(pred, target):.4f}")
print(f"IOU Loss: {iou_loss(pred, target):.4f}")
print(f"BCE+Dice Loss: {bce_dice_loss(pred, target):.4f}")
print(f"Focal Loss: {focal_loss(pred, target):.4f}")

print("\nAll loss functions tested successfully!")
