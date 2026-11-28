# StereoCA-SR: Lightweight Stereo Image Super-Resolution

基于 PyTorch 实现的轻量级双目图像超分辨率重建网络（4 倍超分），结合残差通道注意力块（`ResCABlock`）与行内极线交叉注意力模块（`EpipolarCrossAttention`），在 Flickr1024 上训练并在 KITTI 2012 测试集上完成评测。

## 目录结构

```text
stereo-sr/
├── dataset.py                   # Flickr1024 / KITTI 2012 数据集加载与双目增强
├── model.py                     # StereoCA-SR 网络结构（ResCABlock + EpipolarCrossAttention）
├── train.py                     # 混合精度训练与验证脚本
├── test.py                      # KITTI 2012 评测与局部放大对比图生成脚本
├── checkpoints/
│   ├── stereo_x4/               # 完整双目模型最优权重与训练日志
│   └── single_x4/               # 单目消融基线最优权重与训练日志
├── results/                     # 视觉对比图与训练曲线
└── sample_data/test_kitti2012/  # 3 对 KITTI 2012 示例测试图（可直接运行测试）
```

## KITTI 2012 测试结果（194 对，×4 超分，RTX 4060）

| 方法 | 参数量 (Params) | PSNR (Avg) | SSIM (Avg) | PSNR (Left) | 单对图推理时间 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bicubic | 0.000 M | 25.06 dB | 0.7416 | 25.06 dB | 4.40 ms |
| Single-View (w/o Stereo) | 0.935 M | 26.38 dB | 0.7890 | 26.36 dB | 60.44 ms |
| **StereoCA-SR (Ours)** | **1.036 M** | **26.45 dB** | **0.7904** | **26.42 dB** | **66.10 ms** |

## 快速运行（使用内置示例测试集）

```bash
python test.py \
  --test_dir sample_data/test_kitti2012 \
  --single_ckpt checkpoints/single_x4/best.pth \
  --stereo_ckpt checkpoints/stereo_x4/best.pth \
  --save_vis
```

## 训练命令

```bash
# 完整双目模型
python train.py --epochs 150 --batch_size 16 --val_interval 15 --save_dir checkpoints/stereo_x4

# 单目消融基线
python train.py --epochs 150 --batch_size 16 --val_interval 15 --no_stereo --save_dir checkpoints/single_x4
```
