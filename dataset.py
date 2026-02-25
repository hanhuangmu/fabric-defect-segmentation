# dataset.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}

def extract_stem(filename: str) -> str:
    """提取文件主干，兼容 '_mask' 后缀"""
    stem = Path(filename).stem.lower()
    if stem.endswith('_mask'):
        stem = stem[:-5]
    return stem

def build_image_mask_pairs(img_dir, mask_dir):
    img_files = [f for f in os.listdir(img_dir) if Path(f).suffix.lower() in IMG_EXTENSIONS]
    mask_files = [f for f in os.listdir(mask_dir) if Path(f).suffix.lower() in IMG_EXTENSIONS]

    mask_dict = {}
    for f in mask_files:
        stem = extract_stem(f)
        mask_dict[stem] = os.path.join(mask_dir, f)

    pairs = []
    for img_file in img_files:
        stem = extract_stem(img_file)
        if stem in mask_dict:
            pairs.append((os.path.join(img_dir, img_file), mask_dict[stem]))
    if not pairs:
        raise ValueError("未找到匹配的图像-掩码对！")
    print(f"✅ 成功匹配 {len(pairs)} 对图像-掩码")
    return list(zip(*pairs))

class DefectDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, copy_paste_prob=0.4):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.copy_paste_prob = copy_paste_prob
        self.defect_indices = [
            i for i, m in enumerate(mask_paths)
            if os.path.getsize(m) > 0
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
    # --- 1. 读取原始 uint8 图像 ---
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise RuntimeError(f"读取失败: {self.image_paths[idx]} 或掩码")

        # --- 2. 掩码二值化 (保持为 uint8) ---
        mask = (mask > 127).astype(np.uint8)  # 👈 关键：保持为 uint8

        # --- Copy-Paste 增强（安全修复版）---
        if self.copy_paste_prob > 0 and np.random.rand() < self.copy_paste_prob and self.defect_indices:
            src_idx = np.random.choice(self.defect_indices)
            d_img = cv2.imread(self.image_paths[src_idx], cv2.IMREAD_GRAYSCALE)
            d_mask = cv2.imread(self.mask_paths[src_idx], cv2.IMREAD_GRAYSCALE)
            if d_img is None or d_mask is None:
                pass
            else:
                d_mask = (d_mask > 127).astype(np.uint8)
                H_img, W_img = img.shape
                H_def, W_def = d_mask.shape

                # 找到缺陷区域
                coords = np.argwhere(d_mask > 0)
                if coords.size == 0:
                    pass
                else:
                    y_min, x_min = coords.min(axis=0)
                    y_max, x_max = coords.max(axis=0) + 1

                    # 裁剪出包含缺陷的区域，但不超过 32x32
                    h_crop = min(y_max - y_min, 32)
                    w_crop = min(x_max - x_min, 32)

                    # 在 defect 区域内随机选一个起始点（确保不越界）
                    y_start = np.random.randint(y_min, min(y_max - h_crop + 1, y_min + 1))
                    x_start = np.random.randint(x_min, min(x_max - w_crop + 1, x_min + 1))

                    # 再次确保不越界（防御性编程）
                    y_start = max(0, min(y_start, H_def - h_crop))
                    x_start = max(0, min(x_start, W_def - w_crop))

                    d_img_patch = d_img[y_start:y_start + h_crop, x_start:x_start + w_crop]
                    d_mask_patch = d_mask[y_start:y_start + h_crop, x_start:x_start + w_crop]

                    h_p, w_p = d_mask_patch.shape

                    # 确保目标图像能放下这个 patch
                    if h_p <= H_img and w_p <= W_img:
                        y = np.random.randint(0, H_img - h_p + 1)
                        x = np.random.randint(0, W_img - w_p + 1)

                        # 检查目标区域是否无缺陷
                        if mask[y:y + h_p, x:x + w_p].sum() == 0:
                            # 安全赋值（形状一致）
                            img[y:y + h_p, x:x + w_p] = np.where(
                                d_mask_patch > 0,
                                d_img_patch,
                                img[y:y + h_p, x:x + w_p]
                            )
                            mask[y:y + h_p, x:x + w_p] = np.maximum(
                                mask[y:y + h_p, x:x + w_p],
                                d_mask_patch
                            )
        # --- 4. 应用 Albumentations 变换 (此时 img 和 mask 都是 uint8) ---
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug['image'], aug['mask']  # 👈 CLAHE 在这里能正常工作

        # --- 5. 最后才进行归一化和张量化 ---
        # img 此时可能是 uint8 (如果没有 Normalize/ToTensor) 或 float32 (如果有)
        if isinstance(img, np.ndarray):
            if img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
            else:
                img = img.astype(np.float32)
            img = torch.from_numpy(img).unsqueeze(0)  # (H, W) -> (1, H, W)

        if isinstance(mask, np.ndarray):
            mask = mask.astype(np.float32)
            mask = torch.from_numpy(mask).unsqueeze(0)  # (H, W) -> (1, H, W)

        return img, mask