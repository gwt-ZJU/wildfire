"""试点基线网络：共享权重孪生骨干 + concat/diff 特征 + 轻量 FPN -> 2 通道热图 logits。

正式论文模型（Prior-Guided Dual-Branch）在此骨架上演进，接口保持 forward(pre, post) 不变。
通道约定：输出通道 0=intact, 1=damaged。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.env_bootstrap import ensure_dlls

ensure_dlls()  # Windows: 必须先于 torchvision
import torchvision  # noqa: E402


BACKBONES = {
    "resnet18": (torchvision.models.resnet18, (64, 128, 256, 512),
                 torchvision.models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (torchvision.models.resnet50, (256, 512, 1024, 2048),
                 torchvision.models.ResNet50_Weights.IMAGENET1K_V1),  # V1 命中本机缓存，禁止 DEFAULT(V2)
}


class ContextBlock(nn.Module):
    """轻量全局上下文：pre-norm 单头自注意力 + 残差（投影零初始化 => 初始恒等，保底不劣化）。

    spec 2026-12-02：插在 FPN 融合后的 /32、/16 层（token 数 256/1024，计算可忽略），
    为遮挡建筑提供邻域布局的长程推理。"""

    def __init__(self, ch=128, d=128):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, 3 * d, 1)
        self.proj = nn.Conv2d(d, ch, 1)
        self.d = d
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)  # 残差恒等初始化

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q, k, v = (t.flatten(2).transpose(1, 2) for t in (q, k, v))  # (B, N, d)
        att = torch.softmax(q @ k.transpose(-2, -1) / self.d ** 0.5, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, self.d, H, W)
        return x + self.proj(o)


class DualBranchHeatmapNet(nn.Module):
    def __init__(self, in_ch=4, n_cls=2, backbone="resnet50", pretrained=True, out_stride=1,
                 gated_fusion=False, context_module=False):
        super().__init__()
        self.out_stride = out_stride
        self.gated_fusion = gated_fusion
        self.context_module = context_module
        self.last_gates = []  # 门控模式缓存各级门图，供机制分析（训练外读取）
        factory, chs, weights_enum = BACKBONES[backbone]
        m = factory(weights=weights_enum if pretrained else None)
        conv1 = m.conv1
        m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        if pretrained:
            with torch.no_grad():
                m.conv1.weight[:, :3] = conv1.weight.data          # RGB 复用 ImageNet 权重
                m.conv1.weight[:, 3:] = conv1.weight.data.mean(dim=1, keepdim=True)  # NIR 用 RGB 通道均值初始化
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)  # /4（含 maxpool，与 ImageNet 权重对齐）
        self.layer1, self.layer2 = m.layer1, m.layer2              # /4, /8
        self.layer3, self.layer4 = m.layer3, m.layer4              # /16, /32
        if gated_fusion:
            # 变化门控非对称融合：g 压 post 主导 / 1-g 压 pre 主导，差分恒在（spec 2026-12-02）
            self.gate_conv = nn.ModuleList([nn.Conv2d(c * 3, 1, 1) for c in chs])
            self.lat_pre = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in chs])
            self.lat_post = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in chs])
            self.lat_diff = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in chs])
        else:
            self.lateral = nn.ModuleList([nn.Conv2d(c * 3, 128, 1) for c in chs])  # pre|post|absdiff
        if context_module:
            self.ctx = nn.ModuleList([ContextBlock(128, 128), ContextBlock(128, 128)])  # /32, /16
        self.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(128, n_cls, 1))

    def _encode(self, x):
        s = self.stem(x)
        f1 = self.layer1(s)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f1, f2, f3, f4]

    def forward(self, pre, post):
        fp, fo = self._encode(pre), self._encode(post)
        x = None
        self.last_gates = []
        for i in reversed(range(4)):
            diff = (fp[i] - fo[i]).abs()
            if self.gated_fusion:
                g = torch.sigmoid(self.gate_conv[i](torch.cat([fp[i], fo[i], diff], dim=1)))
                self.last_gates.append(g.detach())
                d = ((1 - g) * self.lat_pre[i](fp[i]) + g * self.lat_post[i](fo[i])
                     + self.lat_diff[i](diff))
            else:
                d = self.lateral[i](torch.cat([fp[i], fo[i], diff], dim=1))
            if self.context_module and i >= 2:  # 顶层 /32(i=3) 与次顶层 /16(i=2) 注入全局上下文
                d = self.ctx[3 - i](d)
            x = d if x is None else d + F.interpolate(x, size=d.shape[-2:], mode="nearest")
        if self.out_stride == 1:
            x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)  # /4 -> 全分辨率
        return self.head(x)  # out_stride=4: (B,n_cls,H/4,W/4)；=1: (B,n_cls,H,W) 兼容旧路径
