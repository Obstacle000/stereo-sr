import os
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm

from dataset import StereoSRDataset
from model import StereoCASR


def tensor_to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()


@torch.no_grad()
def evaluate_bicubic(loader: DataLoader, scale: int, device: torch.device):
    psnr_l_list, psnr_avg_list = [], []
    ssim_l_list, ssim_avg_list = [], []
    times = []

    for batch in tqdm(loader, desc="评测 Bicubic 基线", leave=False):
        lr_l = batch["lr_l"].to(device)
        lr_r = batch["lr_r"].to(device)
        hr_l_np = tensor_to_np(batch["hr_l"][0])
        hr_r_np = tensor_to_np(batch["hr_r"][0])

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sr_l = F.interpolate(lr_l, scale_factor=scale, mode="bicubic", align_corners=False)
        sr_r = F.interpolate(lr_r, scale_factor=scale, mode="bicubic", align_corners=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

        sr_l_np = tensor_to_np(sr_l[0])
        sr_r_np = tensor_to_np(sr_r[0])

        p_l = calc_psnr(hr_l_np, sr_l_np, data_range=1.0)
        p_r = calc_psnr(hr_r_np, sr_r_np, data_range=1.0)
        s_l = calc_ssim(hr_l_np, sr_l_np, channel_axis=2, data_range=1.0)
        s_r = calc_ssim(hr_r_np, sr_r_np, channel_axis=2, data_range=1.0)

        psnr_l_list.append(p_l)
        psnr_avg_list.append(0.5 * (p_l + p_r))
        ssim_l_list.append(s_l)
        ssim_avg_list.append(0.5 * (s_l + s_r))

    return {
        "name": "Bicubic",
        "params_m": 0.0,
        "psnr_left": float(np.mean(psnr_l_list)),
        "psnr_avg": float(np.mean(psnr_avg_list)),
        "ssim_left": float(np.mean(ssim_l_list)),
        "ssim_avg": float(np.mean(ssim_avg_list)),
        "time_ms": float(np.mean(times[5:])) if len(times) > 5 else float(np.mean(times)),
    }


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_args = ckpt["args"]
    model = StereoCASR(
        scale=m_args["scale"],
        channels=m_args["channels"],
        num_stages=m_args["num_stages"],
        blocks_per_stage=m_args["blocks_per_stage"],
        use_stereo=(not m_args["no_stereo"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, m_args


@torch.no_grad()
def evaluate_checkpoint(ckpt_path: str, label: str, loader: DataLoader, device: torch.device):
    model, _ = load_model(ckpt_path, device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # GPU 预热 3 次，保证推理时间准确
    first_batch = next(iter(loader))
    for _ in range(3):
        _ = model(first_batch["lr_l"].to(device), first_batch["lr_r"].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    psnr_l_list, psnr_avg_list = [], []
    ssim_l_list, ssim_avg_list = [], []
    times = []

    for batch in tqdm(loader, desc=f"评测 {label}", leave=False):
        lr_l = batch["lr_l"].to(device)
        lr_r = batch["lr_r"].to(device)
        hr_l_np = tensor_to_np(batch["hr_l"][0])
        hr_r_np = tensor_to_np(batch["hr_r"][0])

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sr_l, sr_r = model(lr_l, lr_r)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

        sr_l_np = tensor_to_np(sr_l[0])
        sr_r_np = tensor_to_np(sr_r[0])

        p_l = calc_psnr(hr_l_np, sr_l_np, data_range=1.0)
        p_r = calc_psnr(hr_r_np, sr_r_np, data_range=1.0)
        s_l = calc_ssim(hr_l_np, sr_l_np, channel_axis=2, data_range=1.0)
        s_r = calc_ssim(hr_r_np, sr_r_np, channel_axis=2, data_range=1.0)

        psnr_l_list.append(p_l)
        psnr_avg_list.append(0.5 * (p_l + p_r))
        ssim_l_list.append(s_l)
        ssim_avg_list.append(0.5 * (s_l + s_r))

    return {
        "name": label,
        "params_m": params_m,
        "psnr_left": float(np.mean(psnr_l_list)),
        "psnr_avg": float(np.mean(psnr_avg_list)),
        "ssim_left": float(np.mean(ssim_l_list)),
        "ssim_avg": float(np.mean(ssim_avg_list)),
        "time_ms": float(np.mean(times)),
    }


@torch.no_grad()
def save_visual_comparison(
    test_ds: StereoSRDataset,
    scale: int,
    device: torch.device,
    out_dir: str,
    single_ckpt: str = None,
    stereo_ckpt: str = None,
    sample_indices=(0, 15, 42),
):
    """生成可直接放入实验报告的局部放大视觉对比图。"""
    os.makedirs(out_dir, exist_ok=True)
    single_model = load_model(single_ckpt, device)[0] if single_ckpt else None
    stereo_model = load_model(stereo_ckpt, device)[0] if stereo_ckpt else None

    for idx in sample_indices:
        if idx >= len(test_ds):
            continue
        sample = test_ds[idx]
        name = sample["name"]
        lr_l = sample["lr_l"].unsqueeze(0).to(device)
        lr_r = sample["lr_r"].unsqueeze(0).to(device)
        hr_l_np = tensor_to_np(sample["hr_l"])

        bic_l = F.interpolate(lr_l, scale_factor=scale, mode="bicubic", align_corners=False)
        items = [("Bicubic", tensor_to_np(bic_l[0]))]

        if single_model is not None:
            sr_l, _ = single_model(lr_l, lr_r)
            items.append(("Single-View (Ablation)", tensor_to_np(sr_l[0])))
        if stereo_model is not None:
            sr_l, _ = stereo_model(lr_l, lr_r)
            items.append(("StereoCA-SR (Ours)", tensor_to_np(sr_l[0])))

        items.append(("Ground Truth (HR)", hr_l_np))

        # 选图像中下部纹理丰富的区域放大 (120x180)
        h, w, _ = hr_l_np.shape
        cy, cx = int(h * 0.45), int(w * 0.45)
        ch, cw = 110, 160

        cols = len(items)
        fig, axes = plt.subplots(2, cols, figsize=(4.2 * cols, 5.5))
        for c_idx, (title, img) in enumerate(items):
            p = calc_psnr(hr_l_np, img, data_range=1.0) if title != "Ground Truth (HR)" else float("inf")
            sub_title = title if title == "Ground Truth (HR)" else f"{title}\nPSNR: {p:.2f} dB"

            axes[0, c_idx].imshow(img)
            rect = patches.Rectangle((cx, cy), cw, ch, linewidth=2, edgecolor="red", facecolor="none")
            axes[0, c_idx].add_patch(rect)
            axes[0, c_idx].set_title(sub_title, fontsize=11)
            axes[0, c_idx].axis("off")

            crop = img[cy : cy + ch, cx : cx + cw]
            axes[1, c_idx].imshow(crop)
            axes[1, c_idx].set_title("Zoomed Patch", fontsize=10)
            axes[1, c_idx].axis("off")

        plt.tight_layout()
        save_path = os.path.join(out_dir, f"compare_{name}.png")
        plt.savefig(save_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"已保存对比图: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="在 KITTI 2012 上评测双目超分模型")
    parser.add_argument("--test_dir", type=str, default=r"D:\stereo_sr_project\data\test_kitti2012")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4])
    parser.add_argument("--single_ckpt", type=str, default=None, help="单目消融模型权重路径")
    parser.add_argument("--stereo_ckpt", type=str, default=None, help="双目完整模型权重路径")
    parser.add_argument("--save_vis", action="store_true", help="保存局部放大视觉对比图")
    parser.add_argument("--vis_dir", type=str, default=r"D:\stereo_sr_project\results")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = StereoSRDataset(args.test_dir, scale=args.scale, mode="test", dataset_type="kitti")
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)
    print(f"KITTI 2012 测试集数量: {len(test_ds)} 对 | 放大倍数: x{args.scale} | 设备: {device}\n")

    results = [evaluate_bicubic(test_loader, args.scale, device)]

    if args.single_ckpt and os.path.exists(args.single_ckpt):
        results.append(evaluate_checkpoint(args.single_ckpt, "Single-View (w/o Stereo)", test_loader, device))

    if args.stereo_ckpt and os.path.exists(args.stereo_ckpt):
        results.append(evaluate_checkpoint(args.stereo_ckpt, "StereoCA-SR (Ours)", test_loader, device))

    print("\n================ KITTI 2012 测试结果 ================")
    header = f"{'方法':<26} | {'Params(M)':>9} | {'PSNR(Avg)':>9} | {'SSIM(Avg)':>9} | {'PSNR(L)':>8} | {'推理时间(ms)':>11}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<26} | {r['params_m']:>9.3f} | {r['psnr_avg']:>9.2f} | "
            f"{r['ssim_avg']:>9.4f} | {r['psnr_left']:>8.2f} | {r['time_ms']:>11.2f}"
        )

    if args.save_vis:
        save_visual_comparison(
            test_ds,
            args.scale,
            device,
            args.vis_dir,
            single_ckpt=args.single_ckpt,
            stereo_ckpt=args.stereo_ckpt,
        )


if __name__ == "__main__":
    main()
