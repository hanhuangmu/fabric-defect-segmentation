# train.py
import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score
#from attention_unet import AttentionUNet
from dataset import build_image_mask_pairs, DefectDataset
import torch.nn.functional as F
from tqdm import tqdm
import yaml

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default="", help="Checkpoint路径用于恢复训练")
    return parser.parse_args()

def main():
    args = parse_args()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {DEVICE}")

    # 配置
    DATA_DIR = "./data"
    IMG_SIZE = 224
    BATCH_SIZE = 8 if DEVICE.type == "cuda" else 2
    NUM_WORKERS = min(8, os.cpu_count())
    EPOCHS = 120
    LR = 5e-5

    # 加载数据
    img_dir = os.path.join(DATA_DIR, "imgs")
    mask_dir = os.path.join(DATA_DIR, "masks")
    image_paths, mask_paths = build_image_mask_pairs(img_dir, mask_dir)

    train_paths, val_paths = train_test_split(list(zip(image_paths, mask_paths)), test_size=0.2, random_state=42)
    train_imgs, train_masks = zip(*train_paths)
    val_imgs, val_masks = zip(*val_paths)

    train_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2()
    ])
    val_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2()
    ])

    train_dataset = DefectDataset(train_imgs, train_masks, transform=train_transform, copy_paste_prob=0.4)
    val_dataset = DefectDataset(val_imgs, val_masks, transform=val_transform, copy_paste_prob=0.0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=min(4, os.cpu_count()),
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )

        # --- Swin-Unet 配置 ---
    from argparse import Namespace
    config = Namespace()
    config.DATA = Namespace()
    config.DATA.IMG_SIZE = IMG_SIZE

    config.MODEL = Namespace()
    config.MODEL.SWIN = Namespace()
    config.MODEL.SWIN.PATCH_SIZE = 4
    config.MODEL.SWIN.IN_CHANS = 1
    config.MODEL.SWIN.EMBED_DIM = 96
    config.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
    config.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
    config.MODEL.SWIN.WINDOW_SIZE = 7
    config.MODEL.SWIN.MLP_RATIO = 4.
    config.MODEL.SWIN.QKV_BIAS = True
    config.MODEL.SWIN.QK_SCALE = None
    config.MODEL.SWIN.APE = False
    config.MODEL.SWIN.PATCH_NORM = True

    config.MODEL.DROP_RATE = 0.0
    config.MODEL.DROP_PATH_RATE = 0.1
    config.TRAIN = Namespace()
    config.TRAIN.USE_CHECKPOINT = False
    config.MODEL.PRETRAIN_CKPT = None # 先设为 None，不加载预训练

    # 模型
        # --- Swin-Unet 模型 ---
    from vision_transformer import SwinUnet
    
    # 注意：num_classes=1 表示二分类（缺陷/背景）
    model = SwinUnet(config, img_size=IMG_SIZE, num_classes=1).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    class TverskyFocalLoss(nn.Module):
        def __init__(self, alpha=0.2, beta=0.8, gamma=3, smooth=1e-6):
            super().__init__()
            self.alpha = alpha
            self.beta = beta
            self.gamma = gamma
            self.smooth = smooth
        def forward(self, pred, target):
            pred_sigmoid = torch.sigmoid(pred)
            tp = (pred_sigmoid * target).sum(dim=(2, 3))
            fp = ((1 - target) * pred_sigmoid).sum(dim=(2, 3))
            fn = (target * (1 - pred_sigmoid)).sum(dim=(2, 3))
            tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
            tversky_loss = 1 - tversky.mean()
            bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            pt = torch.exp(-bce)
            focal_loss = (1 - pt) ** self.gamma * bce
            return tversky_loss + focal_loss.mean()

    criterion = TverskyFocalLoss()

    def calculate_metrics(pred, target, threshold=0.3):
        pred_sigmoid = torch.sigmoid(pred)
        pred_binary = (pred_sigmoid > threshold).float()
        pred_flat = pred_binary.view(-1).cpu().numpy()
        target_flat = target.view(-1).cpu().numpy()
        if pred_flat.sum() == 0 and target_flat.sum() == 0:
            return 1.0, 1.0, 1.0
        inter = (pred_flat * target_flat).sum()
        dice = (2 * inter + 1e-6) / (pred_flat.sum() + target_flat.sum() + 1e-6)
        prec = precision_score(target_flat, pred_flat, zero_division=0)
        rec = recall_score(target_flat, pred_flat, zero_division=0)
        return dice, prec, rec

    # 恢复训练
    start_epoch = 1
    best_val_dice = 0.0
    SAVE_DIR = ""

    if args.resume:
        print(f"📂 恢复训练: {args.resume}")
        # 加载最佳模型权重（只包含 state_dict）
        ckpt = torch.load(args.resume, map_location=DEVICE)

        # --- 1. 加载模型权重 (核心部分) ---
        # 尝试多种可能的键名，或者直接加载
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        elif 'state_dict' in ckpt:
            model.load_state_dict(ckpt['state_dict'])
        else:
            # 如果直接就是 state_dict
            model.load_state_dict(ckpt)
        print("✅ 模型权重加载成功")

        # --- 2. 设置起始轮数 ---
        if 'epoch' in ckpt:
            start_epoch = ckpt['epoch'] + 1
        else:
            start_epoch = 0
            print(f"🆕 从第 {start_epoch} 轮开始训练")

        # --- 3. 恢复优化器 (如果存在) ---
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            print("✅ 成功恢复优化器状态")
        else:
            print("⚠️ 优化器状态未找到，使用新优化器")

        # --- 4. 恢复最佳指标 (如果存在) ---
        # 这是修复 KeyError: 'best_val_dice' 的关键
        if 'best_val_dice' in ckpt:
            best_val_dice = ckpt['best_val_dice']
            print(f"📊 恢复历史最佳 Dice: {best_val_dice:.4f}")
        else:
            best_val_dice = 0.0 # 如果没有记录，就从 0 开始，让模型重新刷新记录
            print("🆕 初始化最佳 Dice: 0.0000")

        SAVE_DIR = os.path.dirname(args.resume)
    else:
        SAVE_DIR = f"./checkpoints/{time.strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(SAVE_DIR, exist_ok=True)

    # 训练循环
        # 训练循环
    for epoch in range(start_epoch, EPOCHS + 1):
        
        # --- 训练阶段 ---
        model.train()
        train_loss = 0.0
        # 使用 tqdm 包装 DataLoader
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        
        for data, target in train_pbar:
            data, target = data.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            # 更新进度条信息
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        train_loss /= len(train_loader)

        # --- 验证阶段 ---
        model.eval()
        val_loss = 0.0
        total_dice, total_prec, total_rec = 0.0, 0.0, 0.0
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Val]")
        
        with torch.no_grad():
            for data, target in val_pbar:
                data, target = data.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item()
                val_pbar.set_postfix(loss=f"{loss.item():.4f}")

                # 计算指标
                dice, prec, rec = calculate_metrics(output, target, threshold=0.3)
                total_dice += dice
                total_prec += prec
                total_rec += rec

        val_loss /= len(val_loader)
        avg_dice = total_dice / len(val_loader)
        avg_prec = total_prec / len(val_loader)
        avg_rec = total_rec / len(val_loader)

        scheduler.step()

        # --- 保存模型 ---
        # 保存 latest checkpoint（用于 resume）
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_dice': best_val_dice,
        }, os.path.join(SAVE_DIR, "latest.pth"))

        # 保存最佳模型
        if avg_dice > best_val_dice:
            best_val_dice = avg_dice
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
            print(f"🏆 保存新最佳模型! Val Dice: {avg_dice:.4f} | Prec: {avg_prec:.4f} | Rec: {avg_rec:.4f}")

        # 每 10 个 epoch 或指标达标时打印
        
        print(f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {avg_dice:.4f} | Prec: {avg_prec:.4f} | Rec: {avg_rec:.4f} | "
            f"Best: {best_val_dice:.4f}")

    print(f"✅ 训练完成！最佳验证 Dice: {best_val_dice:.4f}")
    print(f"📁 模型保存至: {os.path.join(SAVE_DIR, 'best_model.pth')}")
if __name__ == "__main__":
    main()
