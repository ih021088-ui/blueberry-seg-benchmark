"""Self-contained Swin Transformer V1 backbone.

Key-compatible with Microsoft official checkpoints
(e.g. `swin_tiny_patch4_window7_224.pth`, `swin_small_patch4_window7_224.pth`)
and tolerant of mmsegmentation-style checkpoints via key remapping in
`init_pretrained`. No timm / transformers dependency.
"""

import re
import torch
import torch.nn as nn
import torch.nn.functional as F

from semseg.models.layers import DropPath, trunc_normal_


# ---------------------------------------------------------------------------
# Window utilities
# ---------------------------------------------------------------------------

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class Mlp(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class WindowAttention(nn.Module):
    """W-MSA / SW-MSA module. Keys: qkv, proj, relative_position_bias_table, relative_position_index."""
    def __init__(self, dim, window_size, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flat = torch.flatten(coords, 1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size - 1
        rel[:, :, 1] += window_size - 1
        rel[:, :, 0] *= 2 * window_size - 1
        self.register_buffer('relative_position_index', rel.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)

        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1
        ).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0, mlp_ratio=4.,
                 qkv_bias=True, drop_path=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, qkv_bias=qkv_bias)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def _make_attn_mask(self, H, W, device, dtype):
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, H, W, 1), device=device, dtype=dtype)
        cnt = 0
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, f"input has wrong size: L={L}, H*W={H*W}"
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        if pad_r or pad_b:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = x.shape[1], x.shape[2]

        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._make_attn_mask(Hp, Wp, x.device, x.dtype)
        else:
            shifted = x
            attn_mask = None

        x_windows = window_partition(shifted, self.window_size).view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted = window_reverse(attn_windows, self.window_size, Hp, Wp)

        if self.shift_size > 0:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted

        if pad_r or pad_b:
            x = x[:, :H, :W, :].contiguous()
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    """Downsample by 2x. Keys: norm (LayerNorm 4*dim), reduction (Linear 4*dim -> 2*dim, no bias)."""
    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W
        x = x.view(B, H, W, C)
        if H % 2 == 1 or W % 2 == 1:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        H2, W2 = x.shape[1], x.shape[2]
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x, H2, W2


class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size, drop_path, downsample=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
            ) for i in range(depth)
        ])
        self.downsample = PatchMerging(dim) if downsample else None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        out, oH, oW = x, H, W
        if self.downsample is not None:
            x, H, W = self.downsample(x, H, W)
        return out, oH, oW, x, H, W


class PatchEmbed(nn.Module):
    """Keys: proj (Conv2d 4x4 stride 4 with bias), norm (LayerNorm)."""
    def __init__(self, patch_size=4, in_ch=3, embed_dim=96, norm=True):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_ch, embed_dim, patch_size, patch_size)
        self.norm = nn.LayerNorm(embed_dim) if norm else None

    def forward(self, x):
        _, _, H, W = x.shape
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        x = self.proj(x)
        _, _, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x, Hp, Wp


swin_settings = {
    'T': {'embed_dim': 96,  'depths': [2, 2,  6, 2], 'num_heads': [3, 6, 12, 24], 'drop_path': 0.2},
    'S': {'embed_dim': 96,  'depths': [2, 2, 18, 2], 'num_heads': [3, 6, 12, 24], 'drop_path': 0.3},
    'B': {'embed_dim': 128, 'depths': [2, 2, 18, 2], 'num_heads': [4, 8, 16, 32], 'drop_path': 0.5},
    'L': {'embed_dim': 192, 'depths': [2, 2, 18, 2], 'num_heads': [6, 12, 24, 48], 'drop_path': 0.5},
}


class SwinTransformer(nn.Module):
    """Microsoft-compatible Swin V1 backbone for semantic segmentation.
    Variants: 'T', 'S', 'B', 'L' (also accepts full HF/timm-style names like 'tiny').
    """
    def __init__(self, model_name: str = 'T', window_size: int = 7) -> None:
        super().__init__()
        short = model_name if model_name in swin_settings else None
        if short is None:
            for s in swin_settings:
                if s.lower() in model_name.lower():
                    short = s; break
        if short is None and 'tiny' in model_name.lower():  short = 'T'
        if short is None and 'small' in model_name.lower(): short = 'S'
        if short is None and 'base' in model_name.lower():  short = 'B'
        if short is None and 'large' in model_name.lower(): short = 'L'
        assert short in swin_settings, f"Swin variant should be in {list(swin_settings.keys())}, got '{model_name}'"

        cfg = swin_settings[short]
        embed_dim = cfg['embed_dim']
        depths = cfg['depths']
        num_heads = cfg['num_heads']
        drop_path_rate = cfg['drop_path']
        self.channels = [embed_dim * 2 ** i for i in range(4)]

        self.patch_embed = PatchEmbed(patch_size=4, in_ch=3, embed_dim=embed_dim, norm=True)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        cur = 0
        for i in range(4):
            self.layers.append(BasicLayer(
                dim=embed_dim * 2 ** i,
                depth=depths[i],
                num_heads=num_heads[i],
                window_size=window_size,
                drop_path=dpr[cur:cur + depths[i]],
                downsample=(i < 3),
            ))
            cur += depths[i]

        for i in range(4):
            self.add_module(f"norm{i}", nn.LayerNorm(self.channels[i]))

    def forward(self, x):
        outs = []
        x, H, W = self.patch_embed(x)
        for i, layer in enumerate(self.layers):
            out, oH, oW, x, H, W = layer(x, H, W)
            out = getattr(self, f"norm{i}")(out)
            B = out.shape[0]
            outs.append(out.view(B, oH, oW, -1).permute(0, 3, 1, 2).contiguous())
        return outs

    def init_pretrained(self, pretrained: str = None) -> None:
        if not pretrained:
            return
        state = torch.load(pretrained, map_location='cpu')
        if isinstance(state, dict) and 'model' in state:     state = state['model']
        if isinstance(state, dict) and 'state_dict' in state: state = state['state_dict']

        cleaned = {}
        for k, v in state.items():
            nk = k
            if nk.startswith('module.'):   nk = nk[len('module.'):]
            if nk.startswith('backbone.'): nk = nk[len('backbone.'):]
            cleaned[nk] = v

        def remap_mmseg(s):
            """mmsegmentation/mmcls Swin -> microsoft Swin keys."""
            out = {}
            for k, v in s.items():
                nk = k
                nk = nk.replace('patch_embed.projection', 'patch_embed.proj')
                nk = re.sub(r'^stages\.', 'layers.', nk)
                nk = nk.replace('.attn.w_msa.', '.attn.')
                nk = nk.replace('.ffn.layers.0.0.', '.mlp.fc1.')
                nk = nk.replace('.ffn.layers.1.', '.mlp.fc2.')
                out[nk] = v
            return out

        target = self.state_dict()

        def count_match(s):
            return sum(1 for k, v in s.items() if k in target and target[k].shape == v.shape)

        candidates = {
            'as-is (microsoft)': cleaned,
            'mmseg->microsoft':  remap_mmseg(cleaned),
        }
        label, best = max(candidates.items(), key=lambda kv: count_match(kv[1]))

        # Reuse ImageNet final norm as our stage-3 segmentation norm if available.
        if 'norm.weight' in best and 'norm3.weight' in target:
            best['norm3.weight'] = best.pop('norm.weight')
            best['norm3.bias']   = best.pop('norm.bias')

        filtered = {k: v for k, v in best.items() if k in target and target[k].shape == v.shape}
        msg = self.load_state_dict(filtered, strict=False)
        print(f"[Swin] Loaded {len(filtered)}/{len(target)} keys from {pretrained} (format: {label})")
        if msg.unexpected_keys:
            print(f"[Swin] unexpected ({len(msg.unexpected_keys)}): e.g. {msg.unexpected_keys[:5]}")


if __name__ == '__main__':
    m = SwinTransformer('T')
    m.init_pretrained('weights/swin_tiny_patch4_window7_224.pth')
    x = torch.zeros(1, 3, 480, 480)
    m.eval()
    with torch.no_grad():
        outs = m(x)
    for i, y in enumerate(outs):
        print(f"  stage{i}: {tuple(y.shape)}")
