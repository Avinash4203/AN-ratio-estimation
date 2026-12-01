"""CASEMark implementation: window-attention encoder-decoder with skip attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x, window_size):
    B, H, W, C = x.shape
    ws = window_size
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(-1, ws * ws, C)


def window_reverse(windows, window_size, H, W, B):
    ws = window_size
    C = windows.shape[-1]
    x = windows.view(B, H // ws, W // ws, ws, ws, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(B, H, W, C)


class ContinuousRelativePositionBias(nn.Module):
    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size), torch.arange(window_size), indexing="ij"
            )
        )
        coords = coords.flatten(1)
        relative = coords[:, :, None] - coords[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous().float()
        relative = torch.sign(relative) * torch.log1p(torch.abs(relative))

        self.register_buffer("relative_coords", relative)
        self.mlp = nn.Sequential(
            nn.Linear(2, 128), nn.ReLU(inplace=True), nn.Linear(128, num_heads)
        )

    def forward(self):
        bias = self.mlp(self.relative_coords)
        return bias.permute(2, 0, 1)


class CosineWindowAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.position_bias = ContinuousRelativePositionBias(window_size, num_heads)

    def forward(self, x, mask=None):
        B_, N, C = x.shape

        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attention = q @ k.transpose(-2, -1)
        temperature = self.scale.clamp(min=0.01, max=100.0)
        attention = attention * temperature.unsqueeze(0)

        bias = self.position_bias()
        attention = attention + bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attention = attention.view(B_ // nW, nW, self.num_heads, N, N)
            attention = attention + mask.unsqueeze(0).unsqueeze(2)
            attention = attention.view(-1, self.num_heads, N, N)

        attention = attention.softmax(dim=-1)
        x = attention @ v
        x = x.transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


class SwinBlock(nn.Module):
    """CAST attention sub-block.

    X1 = LN(CA(X)) + X
    X2 = LN(MLP(X1)) + X1

    Shifted-window attention uses a boundary mask.
    """

    def __init__(self, dim, num_heads, window_size=4, shift_size=0, mlp_ratio=4.0):
        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.attn = CosineWindowAttention(dim, num_heads, window_size)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def _make_shift_mask(self, H, W, device):
        ws = self.window_size
        shift = self.shift_size

        if shift == 0:
            return None

        if H % ws != 0 or W % ws != 0:
            raise ValueError(
                f"Feature dimensions {(H, W)} must be divisible by window_size={ws}."
            )

        mask = torch.zeros((1, H, W, 1), device=device)
        h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))

        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                mask[:, h_slice, w_slice, :] = count
                count += 1

        mask_windows = window_partition(mask, ws).squeeze(-1)
        attention_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attention_mask = attention_mask.masked_fill(attention_mask != 0, float(-100.0))
        attention_mask = attention_mask.masked_fill(attention_mask == 0, float(0.0))
        return attention_mask

    def forward(self, x):
        B, H, W, C = x.shape
        shortcut = x

        if self.shift_size > 0:
            shifted = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted = x

        windows = window_partition(shifted, self.window_size)
        attention_mask = self._make_shift_mask(H, W, x.device)
        attended = self.attn(windows, mask=attention_mask)
        shifted = window_reverse(attended, self.window_size, H, W, B)

        if self.shift_size > 0:
            attended = torch.roll(
                shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            attended = shifted

        x = shortcut + self.norm1(attended)
        x = x + self.norm2(self.mlp(x))
        return x


class CAST(nn.Module):
    """Window-attention blocks followed by a two-branch convolutional refinement."""

    def __init__(self, dim, num_heads, window_size=4, depth=2):
        super().__init__()

        self.swin_blocks = nn.ModuleList(
            [
                SwinBlock(
                    dim,
                    num_heads,
                    window_size,
                    shift_size=0 if i % 2 == 0 else window_size // 2,
                )
                for i in range(depth)
            ]
        )
        self.conv1a = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.conv1b = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.conv_branch1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm2d(dim)
        self.conv_branch2 = nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2)
        self.norm2 = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        z = x.permute(0, 2, 3, 1).contiguous()
        for block in self.swin_blocks:
            z = block(z)
        z = z.permute(0, 3, 1, 2).contiguous()

        x3 = self.conv1b(self.conv1a(z))
        branch = self.conv_branch1(z)
        branch = self.relu(self.norm1(branch))
        x4 = self.conv_branch2(branch)
        x4 = self.norm2(x4)
        return self.relu(x3 + x4)


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.norm(self.proj(x))


class PatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.reduction = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.norm(self.reduction(x))


class ESAM(nn.Module):
    """Enhanced Skip Attention Module.

    Position-wise channel attention, spatial attention, additive fusion with the
    decoder features and a final channel-wise linear projection.
    """

    def __init__(self, encoder_channels, decoder_channels):
        super().__init__()

        if encoder_channels != decoder_channels:
            raise ValueError(
                "ESAM addition requires matching encoder and decoder channels; "
                f"received {encoder_channels} and {decoder_channels}."
            )

        hidden = max(1, encoder_channels // 4)
        self.channel_fc1 = nn.Linear(encoder_channels, hidden)
        self.channel_fc2 = nn.Linear(hidden, encoder_channels)
        self.spatial_conv1 = nn.Conv2d(
            encoder_channels, encoder_channels, kernel_size=7, padding=3
        )
        self.spatial_norm = nn.BatchNorm2d(encoder_channels)
        self.spatial_conv2 = nn.Conv2d(
            encoder_channels, encoder_channels, kernel_size=7, padding=3
        )
        self.output_linear = nn.Linear(encoder_channels, encoder_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, encoder_features, decoder_features):
        B, C, H, W = encoder_features.shape

        if decoder_features.shape[-2:] != (H, W):
            decoder_features = F.interpolate(
                decoder_features, size=(H, W), mode="bilinear", align_corners=False
            )

        if decoder_features.shape[1] != C:
            raise ValueError(
                "ESAM additive fusion requires matching channels: "
                f"encoder={C}, decoder={decoder_features.shape[1]}"
            )

        f1 = encoder_features.permute(0, 2, 3, 1)
        channel_weights = self.channel_fc1(f1)
        channel_weights = self.relu(channel_weights)
        channel_weights = torch.sigmoid(self.channel_fc2(channel_weights))
        f1 = f1 * channel_weights
        f1 = f1.permute(0, 3, 1, 2).contiguous()

        f2 = self.spatial_conv1(f1)
        f2 = self.relu(self.spatial_norm(f2))
        f2 = torch.sigmoid(self.spatial_conv2(f2))
        f2 = f1 * f2

        f3 = f2 + decoder_features
        output = f3.permute(0, 2, 3, 1)
        output = self.output_linear(output)
        return output.permute(0, 3, 1, 2).contiguous()


class DecoderStage(nn.Module):
    def __init__(
        self, in_channels, skip_channels, out_channels, num_heads, window_size=4
    ):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.esam = ESAM(encoder_channels=skip_channels, decoder_channels=out_channels)
        self.cast = CAST(out_channels, num_heads, window_size)

    def forward(self, x, skip):
        x = self.up(x)
        x = self.esam(skip, x)
        return self.cast(x)


class DualConv(nn.Module):
    def __init__(self, in_channels, num_landmarks):
        super().__init__()

        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels, num_landmarks, kernel_size=1)

    def forward(self, x):
        x = self.conv3(x)
        return self.conv1(x)


class CASEMark(nn.Module):
    def __init__(
        self,
        in_channels=1,
        num_landmarks=3,
        channels=(32, 64, 128, 256, 512),
        heads=(2, 4, 8, 8, 16),
        window_size=4,
        cast_depth=2,
    ):
        super().__init__()

        assert len(channels) == 5
        assert len(heads) == 5

        c1, c2, c3, c4, c5 = channels

        self.patch1 = PatchEmbedding(in_channels, c1)
        self.enc1 = CAST(c1, heads[0], window_size, cast_depth)
        self.patch2 = PatchMerging(c1, c2)
        self.enc2 = CAST(c2, heads[1], window_size, cast_depth)
        self.patch3 = PatchMerging(c2, c3)
        self.enc3 = CAST(c3, heads[2], window_size, cast_depth)
        self.patch4 = PatchMerging(c3, c4)
        self.enc4 = CAST(c4, heads[3], window_size, cast_depth)
        self.patch5 = PatchMerging(c4, c5)
        self.enc5 = CAST(c5, heads[4], window_size, cast_depth)

        self.bottleneck = CAST(c5, heads[4], window_size, cast_depth)

        self.dec1 = DecoderStage(c5, c4, c4, heads[3], window_size)
        self.dec2 = DecoderStage(c4, c3, c3, heads[2], window_size)
        self.dec3 = DecoderStage(c3, c2, c2, heads[1], window_size)
        self.dec4 = DecoderStage(c2, c1, c1, heads[0], window_size)
        self.dec5_up = nn.ConvTranspose2d(c1, c1, kernel_size=2, stride=2)
        self.dec5_cast = CAST(c1, heads[0], window_size, cast_depth)

        self.final_head = DualConv(c1, num_landmarks)
        self.aux_head = DualConv(c2, num_landmarks)

    def forward(self, x):
        e1 = self.enc1(self.patch1(x))
        e2 = self.enc2(self.patch2(e1))
        e3 = self.enc3(self.patch3(e2))
        e4 = self.enc4(self.patch4(e3))
        e5 = self.enc5(self.patch5(e4))

        z = self.bottleneck(e5)

        d1 = self.dec1(z, e4)
        d2 = self.dec2(d1, e3)
        d3 = self.dec3(d2, e2)
        aux = self.aux_head(d3)
        d4 = self.dec4(d3, e1)
        d5 = self.dec5_up(d4)
        d5 = self.dec5_cast(d5)
        main = self.final_head(d5)

        return {"main": main, "aux": aux}
