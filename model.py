import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# dataset.py 跑完之后，会交出两张模糊小图 lr_l 和 lr_r，形状是 (3, 32, 96)（打包成 16 张一批就是 (16, 3, 32, 96)）。
# model.py 吃进这两张 32 × 96 的模糊图，吐出两张 128 × 384 的高清图 sr_l 和 sr_r。
class ChannelAttention(nn.Module):
    """通道注意力（Squeeze-and-Excitation），自适应调整各特征通道权重。"""
    # ChannelAttention：左眼自己整理手里的 64 页笔记，把重点页标粗、废话页划淡（右眼也各整各的）。

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            # 降维:降低维度大小
            # 就是这么理解,原图只有3个通道,进入卷积层之后就有64个通道了,每个通道都是一个特征图(二维),形状为(1,32,96)/(32,96)
            # 池化的作用就是降维,但维度没有减少,减少的是宽高,这里就是把(32,96),直接平均池化变成(1,1,)了
            # 这个跟在卷积快内部两层卷积之后,channels=64
            # 全局平均池化。把每张 32 × 96 的特征图直接求平均压成 1 × 1 一个数，形状从 (B, 64, 32, 96) 变成 (B, 64, 1, 1)。
            nn.AdaptiveAvgPool2d(1),
            # 池化后通常还要继续卷积
            # 1 × 1 卷积，等价于对 64 个数做全连接，先压缩到 mid = 64 // 8 = 8 维，形状变 (B, 8, 1, 1)。
            nn.Conv2d(channels, mid, 1, bias=True),
            # 激活函数（跟 ReLU 差不多，只是曲线更平滑，现在 Transformer 和超分网络里很常用）。
            nn.GELU(),
            # 再从 8 维升回 64 维，形状变回 (B, 64, 1, 1)。
            nn.Conv2d(mid, channels, 1, bias=True),
            # 把这 64 个数压缩到 0 ~ 1 之间，当作 64 个通道的“重要度分数”。这当然是通过训练不断更新的
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 把 (B, 64, 1, 1) 的分数自动广播乘回到原特征 (B, 64, 32, 96) 上——分数接近 1 的通道保留，接近 0 的通道被压暗。
        return x * self.fc(x)

# 它就是“两层普通 3 × 3 卷积 + 上面的通道注意力 + 残差连接”：
class ResCABlock(nn.Module):
    """残差通道注意力块（Residual Channel Attention Block）。"""
    # 第 1 层卷积：Conv2d(64, 64, 3, padding=1)，形状保持 (B, 64, 32, 96)。
    # 激活函数：GELU()（和 ReLU 作用一样，让网络能拟合非线性曲线）。
    # 第 2 层卷积：Conv2d(64, 64, 3, padding=1)，形状还是 (B, 64, 32, 96)。
    # 通道加权：ChannelAttention(64)，算出 64 个 0 ~ 1 的小数，分别乘到这 64 个通道上，重要的通道放大、没用的通道调小。
    # 最后一步把上面算完的结果加上原始输入 x（return x + self.body(x)）。

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            # 卷积里写了 padding=1，目的是让 3 × 3 卷积做完后，图的高和宽保持 32 × 96 不变。
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            ChannelAttention(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 后 return x + self.body(x)：把卷积处理后的结果加回原始输入 x，防止网络深了之后梯度消失、不好训练。
        return x + self.body(x)


class EpipolarCrossAttention(nn.Module):
    """
    行内极线交叉注意力模块（Epipolar Cross-Attention）：
    利用双目相机水平对齐的先验，仅沿图像宽度 W 方向计算左右视角的 Cross-Attention，
    将右图互补信息融合到左图，同时将左图互补信息融合到右图。
    """

    # EpipolarCrossAttention：左眼和右眼互相借笔记，把对方拍得更清楚的细节抄过来。

    def __init__(self, channels: int):
        super().__init__()
        # 在 PyTorch 里，nn.Linear(64, 64) 不只吃二维表格，它吃 (1, 32, 96, 64) 这种图像张量也完全没问题
        # 它会自动只作用在最后一维 64 上，也就是把图里 32 × 96 个像素各自独立的 64 维向量，统一乘以同一个 64 × 64 的矩阵。

        # 神经网络里线性层是要进行对样本加权求和的 这里是为什么需要线性层?
        # 这里过线性层干的依然是加权求和，只不过加权的对象是每个像素自己的 64 个通道特征。
        # 如果去掉这几个线性层，直接拿原特征 nl @ nr.T 再乘 nr，整个注意力计算过程里就几乎没有可训练的权重参数了，
        # 网络没法通过反向传播去学会“怎么匹配更准、该借什么特征”。加上这几个 64 × 64 的线性层，网络就能自己不断微调权重，
        # 把匹配和融合越学越准。

        # 这里64个输入,也就是64个通道里面的值早已不再是0-255,首先一开始dataset除以255,让他们变成0-1的小数
        # 接着经过卷积层之后,由于卷积核内部权重有正有负,会变成64 个可正可负的小数
        # 等进到 EpipolarCrossAttention 时,前面先过了一层 LayerNorm，
        # 会把这 64 个数规整成均值约为 0、标准差约为 1 的小数（大部分落在 -3 ~ +3 之间），方便后面算内积和 softmax。



        # 2个 LayerNorm(64)，做特征标准化，防止数值太大导致 softmax 饱和。
        self.norm_l = nn.LayerNorm(channels)
        self.norm_r = nn.LayerNorm(channels)
        # 4 个 64 -> 64 的线性层，用来生成 Transformer 里的  Q(要借的),K(借的),V(最终要借的特征)。
        self.q_proj = nn.Linear(channels, channels, bias=False)
        self.k_proj = nn.Linear(channels, channels, bias=False)
        self.v_l_proj = nn.Linear(channels, channels, bias=False)
        self.v_r_proj = nn.Linear(channels, channels, bias=False)

        self.out_l = nn.Linear(channels, channels)
        self.out_r = nn.Linear(channels, channels)

        # 可学习的残差缩放因子，初始化为 0 让网络训练初期稳定收敛
        self.beta_l = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta_r = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.scale = 1.0 / math.sqrt(channels)

    def forward(self, feat_l: torch.Tensor, feat_r: torch.Tensor):
        # 输入形状: (B, C, H, W) -> 转为 (B, H, W, C)
        b, c, h, w = feat_l.shape
        x_l = feat_l.permute(0, 2, 3, 1)
        x_r = feat_r.permute(0, 2, 3, 1)

        nl = self.norm_l(x_l)
        nr = self.norm_r(x_r)

        # 展平为 (B*H, W, C)，按每一行独立计算视差注意力
        q_l = self.q_proj(nl).reshape(b * h, w, c)
        k_r = self.k_proj(nr).reshape(b * h, w, c)
        v_r = self.v_r_proj(nr).reshape(b * h, w, c)
        v_l = self.v_l_proj(nl).reshape(b * h, w, c)

        # 相似度矩阵: (B*H, W, W) Q*K
        # torch.bmm 是 PyTorch 里的批量矩阵乘法
        attn_logits = torch.bmm(q_l, k_r.transpose(1, 2)) * self.scale

        # 右图 -> 左图（按最后一维 softmax） Q*K*V
        attn_r2l = F.softmax(attn_logits, dim=-1)
        fused_l = torch.bmm(attn_r2l, v_r).reshape(b, h, w, c)

        # 左图 -> 右图（转置相似度矩阵，共享相关性计算，省一半计算量！）
        attn_l2r = F.softmax(attn_logits.transpose(1, 2), dim=-1)
        fused_r = torch.bmm(attn_l2r, v_l).reshape(b, h, w, c)

        out_l = x_l + self.beta_l * self.out_l(fused_l)
        out_r = x_r + self.beta_r * self.out_r(fused_r)

        return out_l.permute(0, 3, 1, 2).contiguous(), out_r.permute(0, 3, 1, 2).contiguous()

# StereoCASR（真正拿去训练和测试的唯一模型）
#   ├── 零件 1：ResCABlock（“加强版卷积块”，装了 8 个）
#   │     └── 零件 1a：ChannelAttention（装在卷积块尾巴上的通道加权小模块）
#   └── 零件 2：EpipolarCrossAttention（“左右互看模块”，装了 4 个）
class StereoCASR(nn.Module):
    """
    轻量级双目交叉注意力超分辨率网络（StereoCA-SR）。
    当 use_stereo=False 时退化为同等骨干的单目超分网络，方便做消融实验对比。
    """

    def __init__(
        self,
        scale: int = 4,
        channels: int = 64,
        num_stages: int = 4,
        blocks_per_stage: int = 2,
        use_stereo: bool = True,
    ):
        super().__init__()
        self.scale = scale
        self.use_stereo = use_stereo

        # 1. 浅层特征提取（左右图共享权重）
        # 把刚进来的 3 通道彩色图，通过 64 个 3 × 3 × 3 的立体卷积核变成 64 通道特征图。
        # 深度那一维由第一个参数 in_channels 自动决定了
        self.head = nn.Conv2d(3, channels, 3, padding=1)

        # 2. 多阶段特征提取 + 双目极线交叉注意力
        # nn.ModuleList() 你可以理解成 PyTorch 专用的 Python 列表，用来装网络层。
        # 循环 num_stages=4 次，每次放进去 1 个 stage；
        # 每个 stage 里用 nn.Sequential 串联了 blocks_per_stage=2 个 ResCABlock。
        # 所以这里总共准备了 4 组、每组 2 个 = 8 个卷积块。
        self.stages = nn.ModuleList()
        self.stereo_attns = nn.ModuleList()
        for _ in range(num_stages):
            stage_blocks = nn.Sequential(
                *[ResCABlock(channels) for _ in range(blocks_per_stage)]
            )
            self.stages.append(stage_blocks)
            # 4 个左右互看模块,如果 use_stereo=True（完整双目模式），
            # 同样循环 4 次，放进去 4 个 EpipolarCrossAttention，准备穿插在上面 4 组卷积块后面。
            if use_stereo:
                self.stereo_attns.append(EpipolarCrossAttention(channels))

        # 3. 特征融合与 PixelShuffle 上采样重建（左右图共享权重）
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        if scale == 4:
            self.upsample = nn.Sequential(
                nn.Conv2d(channels, channels * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(channels, channels * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(channels, 3, 3, padding=1),
            )
        elif scale == 2:
            self.upsample = nn.Sequential(
                nn.Conv2d(channels, channels * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(channels, 3, 3, padding=1),
            )
        else:
            raise ValueError(f"暂只支持 scale=2 或 4，收到: {scale}")

    def forward(self, lr_l: torch.Tensor, lr_r: torch.Tensor):
        # 第 1 步：先用传统 Bicubic 把模糊图强行拉大 4 倍，当底图 (128×384)
        base_l = F.interpolate(lr_l, scale_factor=self.scale, mode="bicubic", align_corners=False)
        base_r = F.interpolate(lr_r, scale_factor=self.scale, mode="bicubic", align_corners=False)

        # 第 2 步：进门第一层卷积，把 3 通道 RGB 变成 64 通道特征 (还是 32×96)
        shallow_l = self.head(lr_l)
        shallow_r = self.head(lr_r)

        feat_l, feat_r = shallow_l, shallow_r

        # 第 3 步：核心加工（循环 4 轮）：先各自卷积提特征，再左右互看一次
        for i, stage in enumerate(self.stages):
            feat_l = stage(feat_l)
            feat_r = stage(feat_r)
            if self.use_stereo:
                feat_l, feat_r = self.stereo_attns[i](feat_l, feat_r)

        # 第 4 步：再过一层卷积，把进门时的浅层特征加回来（防止忘掉原图信息）
        feat_l = self.body_tail(feat_l) + shallow_l
        feat_r = self.body_tail(feat_r) + shallow_r
        # 第 5 步：把 32×96 放大 4 倍变回 3 通道 (128×384)，叠加到第 1 步的底图上
        sr_l = self.upsample(feat_l) + base_l
        sr_r = self.upsample(feat_r) + base_r
        return sr_l, sr_r


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StereoCASR(scale=4, channels=64, num_stages=4, blocks_per_stage=2, use_stereo=True).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"StereoCA-SR 参数量: {params / 1e6:.3f} M")

    x_l = torch.randn(2, 3, 32, 96, device=device)
    x_r = torch.randn(2, 3, 32, 96, device=device)
    with torch.no_grad():
        y_l, y_r = model(x_l, x_r)
    print("输出形状:", y_l.shape, y_r.shape)
