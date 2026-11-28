import os
import glob
import random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """将 PIL RGB 图像转为 [0, 1] 范围的 float32 Tensor，形状为 (3, H, W)。"""
    # 把图片变成 numpy 数组。原本每个像素是 0 ~ 255 的整数，
    # 除以 255.0 后变成 0.0 ~ 1.0 的小数（神经网络吃 [0, 1] 这种小范围的浮点数训练才稳）。
    # 此时数组形状是 (高 H, 宽 W, 通道 3)。
    arr = np.array(img, dtype=np.float32) / 255.0
    # 形状变成了 PyTorch 卷积层要求的 (3, H, W)。行业里叫 NCHW 格式，即 Batch, Channel, Height, Width）
    # .contiguous()：permute 只是改了读数据的顺序，内存里的排列没真正动，加个 .contiguous() 是把内存整理连续，防止后面做 reshape 或 view 时报错。
    # 这意味着,第0维,每个元素代表了一个通道,比如第 1 个通道：整张 R 平面,第 2 个通道：整张 G 平面
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def modcrop(img: Image.Image, scale: int) -> Image.Image:
    """裁剪图像边缘，使宽高能被放大倍数 scale 整除。"""
    w, h = img.size
    # w % scale 是取余数。比如宽 w = 375，放大倍数 scale = 4，375 % 4 = 3，那么 w - 3 = 372。
    # 保证宽高能被 4 整除。
    w = w - (w % scale)
    h = h - (h % scale)
    return img.crop((0, 0, w, h))


class StereoSRDataset(Dataset):
    """
    双目超分辨率数据集加载器。
    支持两种目录格式：
      1) Flickr1024 格式：同一目录下包含 xxxx_L.png 和 xxxx_R.png
      2) KITTI 2012 格式：根目录下包含 colored_0/ 和 colored_1/ 两个子目录
    """

    def __init__(
        self,
        root_dir: str, # 数据文件夹路径，比如 D:\stereo_sr_project\data\train\Train。
        scale: int = 4, # scale：放大倍数，默认 4。
        mode: str = "train", # 当前是 "train"（训练，需要切小块和翻转增强）还是 "val" / "test"（验证或测试，测整张图）。
        lr_patch_h: int = 32, # 训练时低清小块的高和宽（默认 32 × 96）。
        lr_patch_w: int = 96,
        dataset_type: str = "flickr", # 区分 "flickr" 和 "kitti"，因为这两个数据集的文件夹命名方式不一样。
    ):
        super().__init__()
        self.root_dir = root_dir
        self.scale = scale
        self.mode = mode
        self.lr_patch_h = lr_patch_h
        self.lr_patch_w = lr_patch_w
        self.dataset_type = dataset_type

        self.pairs = self._scan_pairs()
        if len(self.pairs) == 0:
            raise RuntimeError(f"在目录 {root_dir} 下未找到任何双目图像对！")

    def _scan_pairs(self):
        # 把左右图的路径配对记在内存上 这里不会把图片读进内存（几百张高清图全读进内存太占空间
        pairs = []
        if self.dataset_type == "flickr":
            left_files = sorted(glob.glob(os.path.join(self.root_dir, "*_L.png")))
            for lf in left_files:
                # 把路径最后 6 个字符（也就是 _L.png）切掉，拼上 _R.png，就得到了对应的右图路径。
                rf = lf[:-6] + "_R.png"
                if os.path.exists(rf):
                    name = os.path.basename(lf)[:-6]
                    pairs.append((lf, rf, name))
        elif self.dataset_type == "kitti":
            # 取 *_10.png（194 对独立场景，避免与 *_11.png 重复场景）
            left_files = sorted(
                glob.glob(os.path.join(self.root_dir, "colored_0", "*_10.png"))
            )
            for lf in left_files:
                fname = os.path.basename(lf)
                # 取出文件名拼到colored_1目录下得到右图路径。
                rf = os.path.join(self.root_dir, "colored_1", fname)
                if os.path.exists(rf):
                    name = os.path.splitext(fname)[0]
                    pairs.append((lf, rf, name))
        else:
            raise ValueError(f"不支持的 dataset_type: {self.dataset_type}")
        return pairs

    def __len__(self):
        return len(self.pairs)
    # 先定数字：我们在参数里写死了 lr_patch_h = 32、lr_patch_w = 96（意思是“我最后想喂给模型 32 × 96 的模糊图”，此时还没动任何图片）。
    # 反推该切多大：代码算了一笔账——要想缩小 4 倍后刚好得到 32 × 96，那我现在就得从高清大图里切 32×4 = 128 高、96×4 = 384 宽，于是算出 hr_ph = 128、hr_pw = 384。
    # 从高清大图直接切：拿着 128 × 384 这个尺寸，直接从高清大图（比如 720 × 1280）里切下来一块真正的高清小块 hr_l, hr_r（这就是标准答案）。
    # 把切下来的高清块缩小：最后用 resize 把这块 128 × 384 的高清小块缩小 4 倍，得到 32 × 96 的模糊小块 lr_l, lr_r（这就是题目输入）。
    # __getitem__ 是用中括号 [] 按编号取值时自动触发的
    def __getitem__(self, idx):
        lf, rf, name = self.pairs[idx]
        # 一开始是原图,PIL.Image 图片对象。
        hr_l = Image.open(lf).convert("RGB")
        hr_r = Image.open(rf).convert("RGB")

        # 保证左右图尺寸一致，且能被 scale 整除
        # hr_l.size 返回的是 (宽, 高)。
        w = min(hr_l.size[0], hr_r.size[0])
        h = min(hr_l.size[1], hr_r.size[1])
        w = w - (w % self.scale)
        h = h - (h % self.scale)
        # 现在是裁剪
        hr_l = hr_l.crop((0, 0, w, h)) # 裁剪
        hr_r = hr_r.crop((0, 0, w, h))
        if self.mode == "train":
            # 1. 随机裁剪高清 Patch（宽是高的 3 倍，便于保留水平视差信息）
            # 算出高清小块的目标大小
            hr_ph = self.lr_patch_h * self.scale
            hr_pw = self.lr_patch_w * self.scale
            if h < hr_ph or w < hr_pw:
                # 极少数小图做保护性缩放,如果原图比 128 × 384 还小就先撑大一点。
                hr_l = hr_l.resize((max(w, hr_pw), max(h, hr_ph)), Image.BICUBIC)
                hr_r = hr_r.resize((max(w, hr_pw), max(h, hr_ph)), Image.BICUBIC)
                w, h = hr_l.size

            # lr_patch_h,lr_patch_w: 训练时喂给模型的模糊预期大小输入小块，高 32、宽 96。
            # hr_ph, hr_pw：是我们要从大图里切出来的那一小块（patch）的高和宽（p 就是 patch 的缩写），固定是 128 × 384。
            # 下面这四行就是在整张 720 × 1280 的大图里，随机扣出一块 128 × 384 的小图
            top = random.randint(0, h - hr_ph)
            left = random.randint(0, w - hr_pw)
            # 随机抠的话，同一张图几乎每次构图都不重样，整张图的各个位置也基本都能扫到，模型学得更泛化。
            # 把切出来的 384 × 128 高清小块直接覆盖存回了 hr_l。
            hr_l = hr_l.crop((left, top, left + hr_pw, top + hr_ph))
            hr_r = hr_r.crop((left, top, left + hr_pw, top + hr_ph))

            # 2. 数据增强：随机垂直翻转
            if random.random() < 0.5:
                hr_l = hr_l.transpose(Image.FLIP_TOP_BOTTOM)
                hr_r = hr_r.transpose(Image.FLIP_TOP_BOTTOM)

            # 3. 数据增强：随机水平翻转（双目关键细节：水平翻转后必须交换左右图，保持视差方向一致！）
            if random.random() < 0.5:
                hr_l = hr_l.transpose(Image.FLIP_LEFT_RIGHT)
                hr_r = hr_r.transpose(Image.FLIP_LEFT_RIGHT)
                hr_l, hr_r = hr_r, hr_l

        # 使用双三次插值（Bicubic）生成低分辨率输入图像
        # 训练时高清块是 384 × 128，除完算出 lr_w = 96、lr_h = 32。
        # 测试 KITTI 时高清图是 1224 × 368，除完算出 lr_w = 306、lr_h = 92。
        # 上面hr_l = hr_l.crop(),把切块覆盖回了hr_l
        lr_w = hr_l.size[0] // self.scale
        lr_h = hr_l.size[1] // self.scale
        # 得到模糊小块
        lr_l = hr_l.resize((lr_w, lr_h), Image.BICUBIC)
        lr_r = hr_r.resize((lr_w, lr_h), Image.BICUBIC)

        return {
            # 把 PIL 图像对象转换成 PyTorch 张量（Tensor）
            "lr_l": pil_to_tensor(lr_l),
            "lr_r": pil_to_tensor(lr_r),
            "hr_l": pil_to_tensor(hr_l),
            "hr_r": pil_to_tensor(hr_r),
            "name": name,
        }


if __name__ == "__main__":
    # 简单自检：测试三个数据集是否都能正常读取
    train_ds = StereoSRDataset(r"D:\stereo_sr_project\data\train\Train", scale=4, mode="train", dataset_type="flickr")
    val_ds = StereoSRDataset(r"D:\stereo_sr_project\data\val\Validation", scale=4, mode="val", dataset_type="flickr")
    test_ds = StereoSRDataset(r"D:\stereo_sr_project\data\test_kitti2012", scale=4, mode="test", dataset_type="kitti")

    print(f"Train pairs: {len(train_ds)}, Val pairs: {len(val_ds)}, KITTI2012 test pairs: {len(test_ds)}")
    sample = train_ds[0]
    print("Train sample shapes:", sample["lr_l"].shape, sample["hr_l"].shape)
    test_sample = test_ds[0]
    print("KITTI sample shapes:", test_sample["lr_l"].shape, test_sample["hr_l"].shape, "name:", test_sample["name"])
