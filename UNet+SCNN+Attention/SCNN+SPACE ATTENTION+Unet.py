import torch.nn as nn
import torch
from torch import autograd
from functools import partial
import torch.nn.functional as F

# ========== 双重卷积模块 ==========
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)

# ========== 空间注意力模块（SA） ==========
class SpatialAttention(nn.Module):
    """
    空间注意力机制：生成空间权重图，强调重要区域
    结构：AvgPool + MaxPool -> Concat -> 7x7 Conv -> Sigmoid
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)      # B,1,H,W
        max_out, _ = torch.max(x, dim=1, keepdim=True)    # B,1,H,W
        scale = torch.cat([avg_out, max_out], dim=1)      # B,2,H,W
        scale = self.conv(scale)                          # B,1,H,W
        return x * self.sigmoid(scale)                    # B,C,H,W

# ========== 空间卷积模块（Spatial Conv） ==========
class SpatialConv(nn.Module):
    """
    模拟图中橙色箭头的“Spatial Conv”
    使用 1x3 和 3x1 卷积实现水平和垂直方向的信息传播
    类似于 SCNN，但更轻量
    """
    def __init__(self, in_channels):
        super(SpatialConv, self).__init__()
        self.horizon = nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3), padding=(0, 1))
        self.vertical = nn.Conv2d(in_channels, in_channels, kernel_size=(3, 1), padding=(1, 0))
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        h = self.relu(self.horizon(x))
        v = self.relu(self.vertical(x))
        out = self.bn(h + v + x)  # 残差连接
        return out

# ========== 改进版 UNet（匹配 Fig. 3） ==========
class ChannelNet(nn.Module):
    """
    根据 Fig. 3 设计的改进 UNet：
    1. 编码器底部增加 SpatialConv 模块
    2. 每个跳跃连接前应用 SpatialAttention
    3. 解码器使用上采样 + 拼接 + 注意力增强
    """
    def __init__(self, in_ch=3, out_ch=1):
        super(ChannelNet, self).__init__()

        # 编码器
        self.conv1 = DoubleConv(in_ch, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = DoubleConv(128, 256)
        self.pool4 = nn.MaxPool2d(2)
        self.conv5 = DoubleConv(256, 512)

        # 底层空间卷积（对应图中橙色箭头）
        self.spatial_conv = SpatialConv(512)

        # 注意力模块（每层一个）
        self.attention4 = SpatialAttention()
        self.attention3 = SpatialAttention()
        self.attention2 = SpatialAttention()
        self.attention1 = SpatialAttention()

        # 解码器
        self.up6 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv6 = DoubleConv(512, 256)
        self.up7 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv7 = DoubleConv(256, 128)
        self.up8 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv8 = DoubleConv(128, 64)
        self.up9 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv9 = DoubleConv(64, 32)
        self.conv10 = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        # 编码器
        c1 = self.conv1(x)
        p1 = self.pool1(c1)
        c2 = self.conv2(p1)
        p2 = self.pool2(c2)
        c3 = self.conv3(p2)
        p3 = self.pool3(c3)
        c4 = self.conv4(p3)
        p4 = self.pool4(c4)
        c5 = self.conv5(p4)

        # 底层空间卷积（Spatial Conv）
        c5 = self.spatial_conv(c5)

        # 解码器
        up_6 = self.up6(c5)
        # 注意力增强编码器特征
        c4_att = self.attention4(c4)
        merge6 = torch.cat([up_6, c4_att], dim=1)
        c6 = self.conv6(merge6)

        up_7 = self.up7(c6)
        c3_att = self.attention3(c3)
        merge7 = torch.cat([up_7, c3_att], dim=1)
        c7 = self.conv7(merge7)

        up_8 = self.up8(c7)
        c2_att = self.attention2(c2)
        merge8 = torch.cat([up_8, c2_att], dim=1)
        c8 = self.conv8(merge8)

        up_9 = self.up9(c8)
        c1_att = self.attention1(c1)
        merge9 = torch.cat([up_9, c1_att], dim=1)
        c9 = self.conv9(merge9)

        out = self.conv10(c9)
        return torch.sigmoid(out)  # 二分类任务

    """
mIoU & Dice 提升：注意力机制聚焦裂缝等关键区域，减少背景误检
边界更清晰：SpatialConv 空间卷积增强细长结构连续性，降低 aver_hd
鲁棒性更强：对光照变化、噪声等干扰更具鲁棒性
    """

    """
使用建议
训练时：配合 Dice Loss + BCE Loss 混合损失函数
数据预处理：确保输入尺寸为 512x512
可视化：可打印 c4_att 的注意力图，观察网络关注区域
    """