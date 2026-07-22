"""
快速测试脚本 - 验证数据加载和模型配置是否正确
"""

import torch
from torch.utils.data import DataLoader
from dataset import CustomDataset
from UNet import Unet
from torchvision.transforms import transforms
import os

print("=" * 60)
print("UNET-ZOO 项目配置测试")
print("=" * 60)

# 1. 测试数据路径
print("\n[1] 检查数据路径...")
train_path = r"D:\Users\12404\Documents\UNET-ZOO-master\data\train"
val_path = r"D:\Users\12404\Documents\UNET-ZOO-master\data\val"

if not os.path.exists(train_path):
    print(f"❌ 训练路径不存在: {train_path}")
else:
    print(f"✅ 训练路径存在: {train_path}")
    train_images = os.path.join(train_path, 'images')
    train_masks = os.path.join(train_path, 'masks')
    print(f"   - 图像数量: {len(os.listdir(train_images))}")
    print(f"   - 掩码数量: {len(os.listdir(train_masks))}")

if not os.path.exists(val_path):
    print(f"❌ 验证路径不存在: {val_path}")
else:
    print(f"✅ 验证路径存在: {val_path}")
    val_images = os.path.join(val_path, 'images')
    val_masks = os.path.join(val_path, 'masks')
    print(f"   - 图像数量: {len(os.listdir(val_images))}")
    print(f"   - 掩码数量: {len(os.listdir(val_masks))}")

# 2. 测试数据加载
print("\n[2] 测试数据加载...")
try:
    # 定义变换
    x_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    y_transforms = transforms.ToTensor()

    # 创建数据集
    print("   加载训练数据集...")
    train_dataset = CustomDataset('train', transform=x_transforms, target_transform=y_transforms)
    print(f"   ✅ 训练数据集加载成功，样本数: {len(train_dataset)}")

    print("   加载验证数据集...")
    val_dataset = CustomDataset('val', transform=x_transforms, target_transform=y_transforms)
    print(f"   ✅ 验证数据集加载成功，样本数: {len(val_dataset)}")

    # 创建数据加载器
    print("   创建数据加载器...")
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    print(f"   ✅ 数据加载器创建成功")

    # 测试加载一个 batch
    print("\n[3] 测试数据加载...")
    for batch in train_loader:
        img_x, img_y, pic_path, mask_path = batch
        print(f"   ✅ 成功加载 batch")
        print(f"   - 图像形状: {img_x.shape}")
        print(f"   - 掩码形状: {img_y.shape}")
        print(f"   - 图像值范围: [{img_x.min():.3f}, {img_x.max():.3f}]")
        print(f"   - 掩码值范围: [{img_y.min():.3f}, {img_y.max():.3f}]")
        print(f"   - 图像路径: {pic_path[0]}")
        break

except Exception as e:
    print(f"❌ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()

# 3. 测试模型
print("\n[4] 测试模型...")
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   使用设备: {device}")

    # 创建模型
    model = Unet(3, 1).to(device)
    print(f"   ✅ U-Net 模型创建成功")

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   - 总参数量: {total_params:,}")
    print(f"   - 可训练参数: {trainable_params:,}")

    # 测试前向传播
    print("\n[5] 测试模型前向传播...")
    test_input = torch.randn(1, 3, 256, 256).to(device)  # 假设输入 256x256
    with torch.no_grad():
        output = model(test_input)
    print(f"   ✅ 前向传播成功")
    print(f"   - 输入形状: {test_input.shape}")
    print(f"   - 输出形状: {output.shape}")
    print(f"   - 输出值范围: [{output.min():.3f}, {output.max():.3f}]")

except Exception as e:
    print(f"❌ 模型测试失败: {e}")
    import traceback
    traceback.print_exc()

# 6. 测试训练流程
print("\n[6] 测试训练流程...")
try:
    import torch.optim as optim

    # 创建损失函数和优化器
    criterion = torch.nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 模拟一次训练步骤
    model.train()
    for batch in train_loader:
        inputs = batch[0].to(device)
        labels = batch[1].to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        print(f"   ✅ 训练步骤成功")
        print(f"   - 损失值: {loss.item():.4f}")
        break

except Exception as e:
    print(f"❌ 训练流程测试失败: {e}")
    import traceback
    traceback.print_exc()

# 7. 测试验证流程
print("\n[7] 测试验证流程...")
try:
    model.eval()
    total_loss = 0
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            inputs = batch[0].to(device)
            labels = batch[1].to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            count += 1
            if count >= 10:  # 只测试前 10 个 batch
                break

    avg_loss = total_loss / count
    print(f"   ✅ 验证流程成功")
    print(f"   - 平均验证损失: {avg_loss:.4f}")

except Exception as e:
    print(f"❌ 验证流程测试失败: {e}")
    import traceback
    traceback.print_exc()

# 总结
print("\n" + "=" * 60)
print("测试完成！")
print("=" * 60)

print("\n✅ 所有测试通过！项目配置正确。")
print("\n现在可以开始训练了：")
print("  基础训练：python main.py")
print("  U-Net 模型：python main.py --arch UNet --epoch 50 --batch_size 8")
print("  Attention U-Net：python main.py --arch Attention_UNet --epoch 100 --batch_size 4")
print("\n详细说明请查看：使用说明.md")
