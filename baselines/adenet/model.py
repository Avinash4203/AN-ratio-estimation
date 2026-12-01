"""AdeNet implementation with two-scale window attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x, window_size):
    """Split [B, H, W, C] into [B * windows, window_size**2, C]."""
    B, H, W, C = x.shape
    p = window_size

    if H % p != 0 or W % p != 0:
        raise ValueError(f"Feature map {(H, W)} is not divisible by window size {p}")

    x = x.view(B, H // p, p, W // p, p, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(-1, p * p, C)


def window_reverse(windows, window_size, H, W, B):
    p = window_size
    C = windows.shape[-1]

    x = windows.view(B, H // p, W // p, p, p, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(B, H, W, C)


class WindowAttentionPath(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        z = self.norm1(x)
        z, _ = self.attn(z, z, z, need_weights=False)
        x = x + z
        x = x + self.mlp(self.norm2(x))
        return x


class AdeBlock(nn.Module):
    """Attention in P x P and 2P x 2P windows, fused and added residually."""

    def __init__(self, dim, num_heads, window_size):
        super().__init__()

        self.window_size = window_size
        self.fine_path = WindowAttentionPath(dim, num_heads)
        self.coarse_path = WindowAttentionPath(dim, num_heads)
        self.fusion = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, H, W, C = x.shape
        p = self.window_size
        q = 2 * p

        fine_windows = window_partition(x, p)
        fine_windows = self.fine_path(fine_windows)
        fine = window_reverse(fine_windows, p, H, W, B)

        coarse_windows = window_partition(x, q)
        coarse_windows = self.coarse_path(coarse_windows)
        coarse = window_reverse(coarse_windows, q, H, W, B)

        fused = self.fusion(torch.cat([fine, coarse], dim=-1))
        return self.norm(x + fused)


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=1, embed_dim=64, patch_size=4):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        return self.norm(x)


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        B, H, W, C = x.shape

        if H % 2 or W % 2:
            raise ValueError("PatchMerging requires even spatial dimensions.")

        x00 = x[:, 0::2, 0::2, :]
        x10 = x[:, 1::2, 0::2, :]
        x01 = x[:, 0::2, 1::2, :]
        x11 = x[:, 1::2, 1::2, :]

        x = torch.cat([x00, x10, x01, x11], dim=-1)
        return self.reduction(self.norm(x))


class DecoderStage(nn.Module):
    def __init__(self, in_dim, skip_dim, out_dim, num_heads, window_size):
        super().__init__()

        self.reduce = nn.Linear(in_dim + skip_dim, out_dim)
        self.blocks = nn.ModuleList(
            [
                AdeBlock(out_dim, num_heads, window_size),
                AdeBlock(out_dim, num_heads, window_size),
            ]
        )

    def forward(self, x, skip):
        x = (
            F.interpolate(
                x.permute(0, 3, 1, 2),
                size=skip.shape[1:3],
                mode="bilinear",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .contiguous()
        )

        x = torch.cat([x, skip], dim=-1)
        x = self.reduce(x)

        for block in self.blocks:
            x = block(x)

        return x


class AdeNet(nn.Module):
    def __init__(self, in_channels=1, num_landmarks=3):
        super().__init__()

        dims = [64, 128, 256, 512]
        heads = [4, 4, 8, 8]
        windows = [4, 4, 2, 1]

        self.patch_embed = PatchEmbedding(
            in_channels=in_channels, embed_dim=dims[0], patch_size=4
        )

        self.encoder1 = nn.ModuleList(
            [
                AdeBlock(dims[0], heads[0], windows[0]),
                AdeBlock(dims[0], heads[0], windows[0]),
            ]
        )
        self.merge1 = PatchMerging(dims[0])

        self.encoder2 = nn.ModuleList(
            [
                AdeBlock(dims[1], heads[1], windows[1]),
                AdeBlock(dims[1], heads[1], windows[1]),
            ]
        )
        self.merge2 = PatchMerging(dims[1])

        self.encoder3 = nn.ModuleList(
            [
                AdeBlock(dims[2], heads[2], windows[2]),
                AdeBlock(dims[2], heads[2], windows[2]),
            ]
        )
        self.merge3 = PatchMerging(dims[2])

        self.bottleneck = nn.ModuleList(
            [
                AdeBlock(dims[3], heads[3], windows[3]),
                AdeBlock(dims[3], heads[3], windows[3]),
            ]
        )

        self.decoder3 = DecoderStage(dims[3], dims[2], dims[2], heads[2], windows[2])
        self.decoder2 = DecoderStage(dims[2], dims[1], dims[1], heads[1], windows[1])
        self.decoder1 = DecoderStage(dims[1], dims[0], dims[0], heads[0], windows[0])

        self.output_head = nn.Sequential(
            nn.Conv2d(dims[0], dims[0] // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, num_landmarks, kernel_size=1),
        )

    def forward(self, x):
        x = self.patch_embed(x)

        for block in self.encoder1:
            x = block(x)
        skip1 = x

        x = self.merge1(x)
        for block in self.encoder2:
            x = block(x)
        skip2 = x

        x = self.merge2(x)
        for block in self.encoder3:
            x = block(x)
        skip3 = x

        x = self.merge3(x)
        for block in self.bottleneck:
            x = block(x)

        x = self.decoder3(x, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder1(x, skip1)

        x = F.interpolate(
            x.permute(0, 3, 1, 2),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )

        return self.output_head(x)
