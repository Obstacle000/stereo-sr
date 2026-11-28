import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
from tqdm import tqdm

from dataset import StereoSRDataset
from model import StereoCASR


def tensor_to_np(t: torch.Tensor) -> np.ndarray:
    """将 (3, H, W) 的 [0, 1] Tensor 转为 (H, W, 3) float32 numpy 数组。"""
    return t.detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()
    psnr_list, ssim_list = [], []
    for batch in val_loader:
        lr_l = batch["lr_l"].to(device, non_blocking=True)
        lr_r = batch["lr_r"].to(device, non_blocking=True)
        hr_l = batch["hr_l"]
        hr_r = batch["hr_r"]

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            sr_l, sr_r = model(lr_l, lr_r)

        sr_l_np = tensor_to_np(sr_l[0])
        sr_r_np = tensor_to_np(sr_r[0])
        hr_l_np = tensor_to_np(hr_l[0])
        hr_r_np = tensor_to_np(hr_r[0])

        p_l = calc_psnr(hr_l_np, sr_l_np, data_range=1.0)
        p_r = calc_psnr(hr_r_np, sr_r_np, data_range=1.0)
        s_l = calc_ssim(hr_l_np, sr_l_np, channel_axis=2, data_range=1.0)
        s_r = calc_ssim(hr_r_np, sr_r_np, channel_axis=2, data_range=1.0)

        psnr_list.append(0.5 * (p_l + p_r))
        ssim_list.append(0.5 * (s_l + s_r))

    return float(np.mean(psnr_list)), float(np.mean(ssim_list))


def parse_args():
    parser = argparse.ArgumentParser(description="训练 StereoCA-SR 双目超分辨率网络")
    parser.add_argument("--train_dir", type=str, default=r"D:\stereo_sr_project\data\train\Train")
    parser.add_argument("--val_dir", type=str, default=r"D:\stereo_sr_project\data\val\Validation")
    parser.add_argument("--save_dir", type=str, default=r"D:\stereo_sr_project\checkpoints\stereo_x4")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4])
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--num_stages", type=int, default=4)
    parser.add_argument("--blocks_per_stage", type=int, default=2)
    parser.add_argument("--no_stereo", action="store_true", help="关闭双目极线交叉注意力（用于单目消融基线）")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lr_patch_h", type=int, default=32)
    parser.add_argument("--lr_patch_w", type=int, default=96)
    parser.add_argument("--val_interval", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_stereo = not args.no_stereo

    print(f"设备: {device} | 双目交互: {use_stereo} | 倍率: x{args.scale} | 保存目录: {args.save_dir}")

    train_ds = StereoSRDataset(
        args.train_dir,
        scale=args.scale,
        mode="train",
        lr_patch_h=args.lr_patch_h,
        lr_patch_w=args.lr_patch_w,
        dataset_type="flickr",
    )
    val_ds = StereoSRDataset(
        args.val_dir,
        scale=args.scale,
        mode="val",
        dataset_type="flickr",
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = StereoCASR(
        scale=args.scale,
        channels=args.channels,
        num_stages=args.num_stages,
        blocks_per_stage=args.blocks_per_stage,
        use_stereo=use_stereo,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {num_params / 1e6:.3f} M")

    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_psnr = -1.0
    history = {"train_loss": [], "val_epochs": [], "val_psnr": [], "val_ssim": []}
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)

        for batch in pbar:
            lr_l = batch["lr_l"].to(device, non_blocking=True)
            lr_r = batch["lr_r"].to(device, non_blocking=True)
            hr_l = batch["hr_l"].to(device, non_blocking=True)
            hr_r = batch["hr_r"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                sr_l, sr_r = model(lr_l, lr_r)
                loss = 0.5 * (criterion(sr_l, hr_l) + criterion(sr_r, hr_r))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        history["train_loss"].append(avg_loss)

        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_psnr, val_ssim = evaluate_val(model, val_loader, device)
            history["val_epochs"].append(epoch)
            history["val_psnr"].append(val_psnr)
            history["val_ssim"].append(val_ssim)

            elapsed = (time.time() - start_time) / 60.0
            print(
                f"[Epoch {epoch:03d}/{args.epochs}] "
                f"Loss: {avg_loss:.4f} | Val PSNR: {val_psnr:.2f} dB | Val SSIM: {val_ssim:.4f} | "
                f"已用时: {elapsed:.1f} min"
            )

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "val_psnr": val_psnr,
                "val_ssim": val_ssim,
            }
            torch.save(ckpt, os.path.join(args.save_dir, "last.pth"))
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save(ckpt, os.path.join(args.save_dir, "best.pth"))

            with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    print(f"训练完成！验证集最高 PSNR: {best_psnr:.2f} dB，权重保存在 {args.save_dir}")


if __name__ == "__main__":
    main()
