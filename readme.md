# 工业布匹缺陷分割系统（基于 Attention U-Net）

> 基于深度学习的工业布匹表面缺陷自动检测与像素级分割，适用于纺织品质检自动化。

## 📌 项目特点

- **模型架构**：采用 Attention U-Net，在编码器-解码器结构中引入注意力机制，精准定位微小、不规则缺陷。
- **数据增强**：支持弹性形变、高斯噪声、随机翻转，并实现 **Copy-Paste 缺陷增强**，有效缓解缺陷样本稀缺问题。
- **轻量高效**：单卡训练，推理速度快，适合部署到工业边缘设备。
- **端到端流程**：从数据加载 → 训练 → 评估 全流程覆盖。

## 📂 文件结构
├── train.py # 主训练脚本
├── dataset.py # 自定义数据集与数据增强
├── attention_unet.py # Attention U-Net 模型实现
├── requirements.txt # 依赖库
└── data/ # 数据目录
├── imgs/ # 原始布匹图像（.png / .jpg）
└── masks/ # 对应二值掩码（白色=缺陷，黑色=正常）

## ⚙️ 依赖安装

```bash
pip install -r requirements.txt

▶️ 快速开始
准备数据
将你的布匹图像和对应掩码放入：

data/
├── imgs/
│   ├── img_001.png
│   └── ...
└── masks/
    ├── img_001.png   # 注意：文件名需与 imgs/ 中一致
    └── ...

开始训练
python train.py

恢复训练（可选）
python train.py --resume ./checkpoints/20260209_181500/latest.pth
📊 输出说明
模型保存在 ./checkpoints/<timestamp>/
best_model.pth：验证集 Dice 最高的模型权重
latest.pth：最新 epoch 的完整 checkpoint（含优化器状态）