# inference_and_measure.py 最顶部
print("🚀 开始运行推理与测量脚本...")


# inference_and_measure.py
import os
import cv2
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from attention_unet import AttentionUNet
from dataset import DefectDataset, build_image_mask_pairs
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path

# ==================== 配置 ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./checkpoints/20260209_152754/best_model.pth"  # 使用最佳模型
DATA_DIR = "./data"
IMG_SIZE = 384
OUTPUT_DIR = "./measurement_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 🔑 标定比例：1 像素 = 0.1 毫米（你提供的）
PIXEL_SIZE_MM = 0.1

# ==================== 加载模型 ====================
model = AttentionUNet(in_channels=1, num_classes=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"✅ 模型加载成功: {MODEL_PATH}")

# ==================== 准备验证数据 ====================
img_dir = os.path.join(DATA_DIR, "imgs")
mask_dir = os.path.join(DATA_DIR, "masks")
image_paths, mask_paths = build_image_mask_pairs(img_dir, mask_dir)

# 取全部或部分用于推理（这里取前20张）
N_SAMPLES = min(20, len(image_paths))
val_imgs = image_paths[:N_SAMPLES]
val_masks = mask_paths[:N_SAMPLES]

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.5], std=[0.5]),
    ToTensorV2()
])

val_dataset = DefectDataset(val_imgs, val_masks, transform=val_transform, copy_paste_prob=0.0)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# ==================== 测量函数 ====================
def measure_defect(mask_binary, pixel_size_mm=0.1):
    """
    输入: 二值掩码 (H, W), uint8, 0/255
    输出: 包含物理尺寸的字典 (单位: mm / mm²)
    """
    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    # 取最大连通域（假设单缺陷）
    contour = max(contours, key=cv2.contourArea)
    
    # 面积 (mm²)
    area_px = cv2.contourArea(contour)
    area_mm2 = area_px * (pixel_size_mm ** 2)
    
    # 最小外接矩形
    rect = cv2.minAreaRect(contour)
    (_, _), (w_px, h_px), angle = rect
    length_mm = max(w_px, h_px) * pixel_size_mm
    width_mm = min(w_px, h_px) * pixel_size_mm
    
    # 最小外接圆直径
    (_, _), radius_px = cv2.minEnclosingCircle(contour)
    diameter_mm = 2 * radius_px * pixel_size_mm
    
    return {
        "area_mm2": round(area_mm2, 2),
        "length_mm": round(length_mm, 2),
        "width_mm": round(width_mm, 2),
        "diameter_mm": round(diameter_mm, 2),
        "contour": contour,
        "rect": rect
    }

# ==================== 推理 + 测量 + 可视化 ====================
results = []

with torch.no_grad():
    for i, (data, target) in enumerate(val_loader):
        # 获取原始图像路径（用于命名）
        img_path = val_imgs[i]
        img_name = Path(img_path).stem
        
        # 推理
        data = data.to(DEVICE)
        output = model(data)
        pred = torch.sigmoid(output).cpu().numpy()[0, 0]
        
        # 生成二值 mask (0/255, uint8)
        pred_mask = (pred > 0.3).astype(np.uint8) * 255
        
        # 读取原始图像用于可视化（保持原始分辨率）
        orig_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        H_orig, W_orig = orig_img.shape
        
        # 调整 mask 到原始尺寸（关键！）
        pred_mask_orig = cv2.resize(pred_mask, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)
        
        # 测量
        measurement = measure_defect(pred_mask_orig, PIXEL_SIZE_MM)
        
        # 初始化结果字典
        result_row = {"filename": img_name}
        
        if measurement:
            # 可视化：在原图上绘制
            vis = cv2.cvtColor(orig_img, cv2.COLOR_GRAY2BGR)
            
            # 绘制轮廓
            cv2.drawContours(vis, [measurement["contour"]], -1, (0, 0, 255), 2)
            
            # 绘制最小外接矩形
            box = cv2.boxPoints(measurement["rect"]).astype(int)
            cv2.drawContours(vis, [box], -1, (0, 255, 0), 2)
            
            # 添加文字标注
            text = (
                f"L={measurement['length_mm']}mm\n"
                f"W={measurement['width_mm']}mm\n"
                f"A={measurement['area_mm2']}mm²"
            )
            y0, dy = 30, 30
            for j, line in enumerate(text.split('\n')):
                y = y0 + j * dy
                cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # 保存可视化结果
            out_vis_path = os.path.join(OUTPUT_DIR, f"{img_name}_measure.png")
            cv2.imwrite(out_vis_path, vis)
            
            # 合并测量结果
            result_row.update(measurement)
            del result_row["contour"], result_row["rect"]  # 不存进 CSV
            print(f"✅ {img_name}: L={measurement['length_mm']}mm, A={measurement['area_mm2']}mm²")
        else:
            # 无缺陷
            result_row.update({
                "area_mm2": 0.0,
                "length_mm": 0.0,
                "width_mm": 0.0,
                "diameter_mm": 0.0
            })
            print(f"✅ {img_name}: 未检测到缺陷")
        
        results.append(result_row)

# ==================== 保存 CSV 报告 ====================
df = pd.DataFrame(results)
csv_path = os.path.join(OUTPUT_DIR, "defect_measurements.csv")
df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\n🎉 全部完成！共处理 {len(results)} 张图像")
print(f"📊 尺寸报告已保存至: {csv_path}")
print(f"🖼 可视化结果保存至: {OUTPUT_DIR}/")