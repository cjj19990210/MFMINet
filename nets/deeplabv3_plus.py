import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from nets.xception import xception
from nets.resnet import ResNet, resnet101, resnet50, resnet34, resnet18
from .eca_module import eca_layer
from functools import partial
from timm.models.layers import DropPath

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU6, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1, 0, bias=True)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1, 0, bias=True)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

# ------------------------------
# 2D Self-Attention (MHSA)
# ------------------------------
class SelfAttention2D(nn.Module):
    """
    Lightweight multi-head self-attention for (B,C,H,W).
    Projects to Q/K/V with 1x1 conv, flattens spatial dims, applies scaled dot-product attention, then reshape back.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x)  # (B, 3C, H, W)
        q, k, v = torch.chunk(qkv, 3, dim=1)  # each (B, C, H, W)

        # reshape to (B, heads, HW, head_dim) / (B, heads, head_dim, HW)
        q = q.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)      # (B, heads, HW, head_dim)
        k = k.view(B, self.num_heads, self.head_dim, H * W)                       # (B, heads, head_dim, HW)
        v = v.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)      # (B, heads, HW, head_dim)

        attn = torch.matmul(q, k) * self.scale                                    # (B, heads, HW, HW)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)                                               # (B, heads, HW, head_dim)
        out = out.transpose(2, 3).contiguous().view(B, C, H, W)                   # (B, C, H, W)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

# ------------------------------
# CNN-style FEM (for wide channels)
# ------------------------------
class ConvFEM(nn.Module):
    """
    A CNN-based enhancement block similar in spirit to the original MFM,
    but with depthwise separable conv to be efficient.
    Ends with a pwconv (1x1) to merge channels.
    """
    def __init__(self, dim_in, dim_out, act_layer=nn.ReLU6, drop=0.2):
        super().__init__()
        self.in_proj = nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=True)
        self.dw = nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, groups=dim_out, bias=True)
        self.bn1 = nn.BatchNorm2d(dim_out)
        self.act = act_layer()
        self.pw = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=True)  # pwconv merge
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.in_proj(x)
        residual = x
        x = self.dw(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pw(x)                      # pwconv merge
        x = self.drop(x)
        return x + residual

# ------------------------------
# Transformer-style FEM (for narrow channels)
# ------------------------------
class TransformerFEM(nn.Module):
    """
    Transformer block for narrow channels: LN -> MHSA -> LN -> MLP.
    Ends with a pwconv (1x1) to merge channels.
    """
    def __init__(self, dim_in, dim_out, num_heads=4, mlp_ratio=4., drop=0.1, attn_drop=0.1, act_layer=nn.GELU):
        super().__init__()
        self.proj_in = nn.Conv2d(dim_in, dim_out, 1, bias=True)
        self.norm1 = nn.BatchNorm2d(dim_out)
        self.attn = SelfAttention2D(dim_out, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.BatchNorm2d(dim_out)
        hidden = int(dim_out * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim_out, hidden, 1, bias=True),
            act_layer(),
            nn.Dropout(drop, inplace=True),
            nn.Conv2d(hidden, dim_out, 1, bias=True),
            nn.Dropout(drop, inplace=True),
        )
        self.pw_merge = nn.Conv2d(dim_out, dim_out, 1, bias=True)  # pwconv merge

    def forward(self, x):
        x = self.proj_in(x)
        # SA block
        sa = self.attn(self.norm1(x))
        x = x + sa
        # MLP block
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out
        # final pwconv merge
        x = self.pw_merge(x)
        return x

# ------------------------------
# Hybrid FEM (Transformer for narrow / CNN for wide)
# ------------------------------
class HybridFEM(nn.Module):
    """
    If dim_out is narrow (<= 96 by default), use TransformerFEM; else use ConvFEM.
    You can change the threshold by passing 'narrow_thresh'.
    """
    def __init__(self, dim_in, dim_out, narrow_thresh=96):
        super().__init__()
        if dim_out <= narrow_thresh:
            self.block = TransformerFEM(dim_in, dim_out)
        else:
            self.block = ConvFEM(dim_in, dim_out)

    def forward(self, x):
        return self.block(x)

# ------------------------------
# ASPP 
# ------------------------------
class ASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):
        super(ASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=5 * rate, dilation=5 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=11 * rate, dilation=11 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True)
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        self.branch5_relu = nn.ReLU(inplace=True)
        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        [b, c, row, col] = x.size()
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)
        conv3x3_2 = self.branch3(x)
        conv3x3_3 = self.branch4(x)

        global_feature = torch.mean(x, 2, True)
        global_feature = torch.mean(global_feature, 3, True)
        global_feature = self.branch5_conv(global_feature)
        global_feature = self.branch5_bn(global_feature)
        global_feature = self.branch5_relu(global_feature)
        global_feature = F.interpolate(global_feature, (row, col), None, 'bilinear', True)

        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        result = self.conv_cat(feature_cat)
        return result

# ------------------------------
# Multimodal Cross-layer Fusion 
# ------------------------------
class MultiFunsion(nn.Module):
    def __init__(self, rin1, rin, din, dim_out, shape=(256,256)):
        super(MultiFunsion, self).__init__()
        stride = 1 if rin1 == 64 else 2
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=stride, padding=1)
        self.rgb1_cbr = nn.Sequential(
            nn.Conv2d(rin1, rin, 1),
            nn.BatchNorm2d(rin),
            nn.ReLU(inplace=True),

            nn.Conv2d(rin, dim_out, 3, 1, 1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
        )
        self.rgb2_cbr = nn.Sequential(
            nn.Conv2d(rin, dim_out, 1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),

            nn.Conv2d(dim_out, dim_out, 3, 1, 1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
        )
        self.dsm_conv = nn.Sequential(
            nn.Conv2d(din, dim_out, 3, 1, 1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
            nn.Sigmoid()
        )
        self.conv1x1 = nn.Conv2d(din, dim_out, 1)
        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, 1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, r1, r2, dsm):
        r1 = self.maxpool(r1)
        r1 = self.rgb1_cbr(r1)
        r2 = self.rgb2_cbr(r2)
        fr = r1 * r2

        d1 = self.dsm_conv(dsm)
        d2 = self.conv1x1(dsm)
        fd = d1 * d2

        res = self.conv_cat(torch.cat((fd, fr), dim=1))
        return res

# ------------------------------
# DeepLab 
# ------------------------------
class DeepLab(nn.Module):
    def __init__(self, num_classes, backbone="xception", pretrained=True, downsample_factor=16):
        super(DeepLab, self).__init__()
        if backbone == "xception":
            self.backbone = xception(downsample_factor=downsample_factor, pretrained=pretrained)
            in_channels = 2048
        elif backbone == "Resnet":
            self.backbone = resnet50(pretrained=pretrained)
            in_channels = 2048
        else:
            raise ValueError('Unsupported backbone - `{}`, Use mobilenet, xception.'.format(backbone))

        self.resnet = resnet34(pretrained=pretrained)
        self.dsm_conv = nn.Conv2d(1, 3, 3, 1, 1)
        self.aspp = ASPP(dim_in=in_channels, dim_out=256, rate=16 // downsample_factor)

        # cross-layer multimodal fusion (MCFM)
        self.layer1 = MultiFunsion(64, 256, 64, 64, (64, 64))
        self.layer2 = MultiFunsion(256, 512, 128, 128, (32, 32))
        self.layer3 = MultiFunsion(512, 1024, 256, 256, (16, 16))
        self.layer4 = MultiFunsion(1024, 2048, 512, 512, (8,8))

        self.rd_conv = nn.Sequential(
            nn.Conv2d(2048 + 512, 2048, 3, stride=1, padding=1),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True)
        )

        # ---------- FEM replaced by HybridFEM ----------
        # <<< changed: use HybridFEM (Transformer for narrow, CNN for wide), each with pwconv merge inside
        self.md1 = HybridFEM(512, 256)   # was MFM(512,256)
        self.md2 = HybridFEM(256, 128)   # was MFM(256,128)
        self.md3 = HybridFEM(128, 64)    # was MFM(128,64)  -> narrow -> TransformerFEM
        self.md4 = HybridFEM(64, 32)     # was MFM(64,32)   -> narrow -> TransformerFEM

        self.cls_conv = nn.Conv2d(32, num_classes, 1)
        self.eca = eca_layer(in_channels, 3)
        self.cat = nn.Conv2d(2048+256, 512, 1)

        # ---------- Self-Attention inserted between R5 and DSAM ----------
        # <<< changed: SA before ASPP+ECA (DSAM) on the deepest fused feature map
        self.sa_r5 = SelfAttention2D(dim=2048, num_heads=8, attn_drop=0.1, proj_drop=0.1)

    def forward(self, x, y):
        b, c, H, W = x.size()

        # Encoder
        y = self.dsm_conv(y)
        y, y_features = self.resnet(y)              # D1..D5 (fig)  
        x, x_features = self.backbone(x)            # R1..R5 (fig)  

        # Fuse deepest RGB/DSM before DSAM
        x = self.rd_conv(torch.cat((x, y), dim=1))  # fused R5+D5

        # <<< changed: Self-Attention before DSAM (ASPP + ECA)
        x = x + self.sa_r5(x)                       # residual SA on deepest features

        # DSAM ~ ASPP + ECA + 1x1 cat (as in your original)  
        x1 = self.aspp(x)
        x2 = self.eca(x)
        f = self.cat(torch.cat((x1, x2), dim=1))    # [B, 512, h, w]

        # Cross-layer multimodal fusion outputs (f1..f4)  
        f1 = self.layer1(x_features[0], x_features[1], y_features[1]) # [B, 64, 64, 64]
        f2 = self.layer2(x_features[1], x_features[2], y_features[2]) # [B, 128, 32, 32]
        f3 = self.layer3(x_features[2], x_features[3], y_features[3]) # [B, 256, 16, 16]
        f4 = self.layer4(x_features[3], x, y)                         # [B, 512, 8, 8]

        # Decoder with HybridFEM (FEM path in the figure)  
        f = f + f4
        f = F.interpolate(f, scale_factor=2, mode='bilinear', align_corners=True)
        f = self.md1(f)  # -> 256

        f = f + f3
        f = F.interpolate(f, scale_factor=2, mode='bilinear', align_corners=True)
        f = self.md2(f)  # -> 128

        f = f + f2
        f = F.interpolate(f, scale_factor=2, mode='bilinear', align_corners=True)
        f = self.md3(f)  # -> 64 (TransformerFEM)

        f = f + f1
        f = F.interpolate(f, scale_factor=2, mode='bilinear', align_corners=True)
        f = self.md4(f)  # -> 32 (TransformerFEM)

        f = self.cls_conv(f)
        f = F.interpolate(f, size=(H, W), mode='bilinear', align_corners=True)
        return f


if __name__ == "__main__":
    # Example dummy run (CPU/GPU as available)
    model = DeepLab(num_classes=6, backbone='Resnet', pretrained=False)
    x = torch.randn(1, 3, 256, 256)
    y = torch.randn(1, 1, 256, 256)
    out = model(x, y)
    print(out.shape)
