from __future__ import annotations

import os
from typing import List, Dict, Any, Optional, Tuple

import torch
import torch.nn as nn


class MambaVision(nn.Module):
    """
    MambaVision backbone wrapper with a lightweight adapter to stabilize feature statistics.

    - forward(x) returns 4-stage NCHW features [c1, c2, c3, c4]
    - self.channels is exposed
    - Optional input normalization guard (auto_normalize)
    """

    def __init__(
        self,
        variant: str = "T",
        pretrained_id: Optional[str] = None,
        force_fp32: bool = True,
        auto_normalize: bool = True,
        debug: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.variant = str(variant).upper()
        self.force_fp32 = bool(force_fp32)
        self.auto_normalize = bool(auto_normalize)

        variant_table: Dict[str, Tuple[List[int], str]] = {
            "T": ([80, 160, 320, 640], "nvidia/MambaVision-T-1K"),
            "S": ([96, 192, 384, 768], "nvidia/MambaVision-S-1K"),
            "B": ([128, 256, 512, 1024], "nvidia/MambaVision-B-1K"),
            "L": ([192, 384, 768, 1536], "nvidia/MambaVision-L-1K"),
            "L2": ([192, 384, 768, 1536], "nvidia/MambaVision-L2-1K"),
        }

        if self.variant not in variant_table and pretrained_id is None:
            raise ValueError(
                f"Unsupported variant={self.variant}. "
                f"Use one of {sorted(variant_table.keys())} or provide pretrained_id."
            )

        if pretrained_id is None:
            self.channels, self.hf_id = variant_table[self.variant]
        else:
            self.channels = variant_table.get(self.variant, ([80, 160, 320, 640], ""))[0]
            self.hf_id = str(pretrained_id)

        try:
            from transformers import AutoModel
        except Exception as e:
            raise ImportError("transformers is required for MambaVision. pip install transformers") from e

        self.model = AutoModel.from_pretrained(self.hf_id, trust_remote_code=True, return_dict=True)

        self.adapter = nn.ModuleList()
        for c in self.channels:
            g = 32
            if c < g:
                g = max(1, c // 4)
            while g > 1 and (c % g != 0):
                g -= 1

            gn = nn.GroupNorm(num_groups=g, num_channels=c, eps=1e-5, affine=True)
            conv = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False)
            self._init_identity_1x1(conv)
            self.adapter.append(nn.Sequential(gn, conv))

        init_scale = 1.0
        self.stage_scale = nn.Parameter(
            torch.tensor([init_scale, init_scale, init_scale, init_scale], dtype=torch.float32)
        )

        if debug is None:
            self.debug = os.getenv("MAMBA_DEBUG", "0") == "1"
        else:
            self.debug = bool(debug)
        self._debug_calls_left = 3

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def load_pretrained(self, path: str) -> None:
        if not path:
            return
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Pretrained not found: {path}")

        state = self._load_torch_ckpt(path) if not path.endswith(".safetensors") else self._load_safetensors(path)
        state = self._clean_keys(state)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        print(f"[MambaVision] pretrained loaded_keys={len(state)} missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self._ensure_nchw(x)
        if self.auto_normalize:
            x = self._maybe_normalize_input(x)

        if self.force_fp32 and x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                out = self._call_model(x.float())
        else:
            out = self._call_model(x)

        feats = self._extract_4stage_features(out)
        feats = self._fix_and_validate_features(feats)

        # Force fp32 for adapter + scaling to avoid fp16-induced foreground collapse under AMP.
        out_feats: List[torch.Tensor] = []
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                for i in range(4):
                    f = feats[i].float()
                    f = self.adapter[i](f)
                    f = f * self.stage_scale[i].float()
                    out_feats.append(f.float())
        else:
            for i in range(4):
                f = feats[i].float()
                f = self.adapter[i](f)
                f = f * self.stage_scale[i].float()
                out_feats.append(f.float())

        if self.debug and self._debug_calls_left > 0:
            self._debug_calls_left -= 1
            print("====== MAMBA BACKBONE DEBUG ======")
            print("hf_id:", self.hf_id, "variant:", self.variant)
            print("stage_scale:", [float(s) for s in self.stage_scale.detach().cpu()])
            print("input:", tuple(x.shape), float(x.min()), float(x.max()), float(x.mean()), x.dtype)
            for i, f in enumerate(out_feats):
                print("feat", i, tuple(f.shape), float(f.min()), float(f.max()), float(f.mean()), f.dtype)
            print("=================================")

        return out_feats

    def _ensure_nchw(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise RuntimeError(f"Expected 4D input BCHW, got {x.shape}")
        if x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        if x.shape[1] != 3:
            raise RuntimeError(f"Expected channel=3 at dim=1 (NCHW), got {x.shape}")
        return x

    def _maybe_normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        # Prevent double-normalization:
        # - If values already look standardized (wide range), do nothing.
        # - Else, map [0..255] -> [0..1] if needed and apply ImageNet mean/std.
        x = x.float()

        vmin = float(x.detach().min())
        vmax = float(x.detach().max())

        # Already normalized (common after mean/std): values often exceed [-3.5, 3.5].
        if vmin < -3.5 or vmax > 3.5:
            return x

        # Likely uint8-like range.
        if vmax > 10.0:
            x = x / 255.0

        x = (x - self.img_mean.to(x.device)) / self.img_std.to(x.device)
        return x

    def _init_identity_1x1(self, conv: nn.Conv2d) -> None:
        with torch.no_grad():
            conv.weight.zero_()
            c = conv.weight.shape[0]
            for i in range(c):
                conv.weight[i, i, 0, 0] = 1.0

    def _call_model(self, x: torch.Tensor):
        try:
            return self.model(pixel_values=x)
        except TypeError:
            return self.model(x)

    def _extract_4stage_features(self, out: Any) -> List[torch.Tensor]:
        if isinstance(out, dict):
            feats = out.get("features", None)
            if self._is_4stage_list(feats):
                return list(feats)

        feats = getattr(out, "features", None)
        if self._is_4stage_list(feats):
            return list(feats)

        if isinstance(out, (list, tuple)):
            for item in out:
                if self._is_4stage_list(item):
                    return list(item)
            if self._is_4stage_list(out):
                return list(out)

        raise RuntimeError("MambaVision forward: cannot find 4-stage features in model output.")

    def _fix_and_validate_features(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        fixed: List[torch.Tensor] = []
        for i, (feat, c) in enumerate(zip(feats, self.channels)):
            if not torch.is_tensor(feat) or feat.ndim != 4:
                raise RuntimeError(f"Stage {i}: expected 4D tensor, got {type(feat)} {getattr(feat, 'shape', None)}")

            if feat.shape[-1] == c and feat.shape[1] != c:
                feat = feat.permute(0, 3, 1, 2).contiguous()

            if feat.shape[1] != c:
                raise RuntimeError(f"Stage {i}: channel mismatch, expected {c}, got {feat.shape}")

            if not torch.isfinite(feat).all():
                raise RuntimeError(f"Stage {i}: non-finite values detected (NaN/Inf)")

            fixed.append(feat)

        for i in range(3):
            h0, w0 = fixed[i].shape[-2:]
            h1, w1 = fixed[i + 1].shape[-2:]
            if not (h1 <= h0 and w1 <= w0):
                raise RuntimeError(
                    f"Stage resolution not decreasing: stage{i}={fixed[i].shape}, stage{i+1}={fixed[i+1].shape}"
                )

        return fixed

    def _is_4stage_list(self, obj: Any) -> bool:
        return (
            isinstance(obj, (list, tuple))
            and len(obj) == 4
            and all(torch.is_tensor(t) and t.ndim == 4 for t in obj)
        )

    def _load_safetensors(self, path: str) -> Dict[str, torch.Tensor]:
        from safetensors.torch import load_file
        return load_file(path)

    def _load_torch_ckpt(self, path: str) -> Dict[str, torch.Tensor]:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        if isinstance(ckpt, dict) and "model" in ckpt:
            ckpt = ckpt["model"]

        if not isinstance(ckpt, dict):
            raise RuntimeError(f"Unsupported checkpoint format: {type(ckpt)}")

        return ckpt

    def _clean_keys(self, state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in state.items():
            if not torch.is_tensor(v):
                continue

            if k.startswith("module."):
                k = k[len("module.") :]
            if k.startswith("backbone."):
                k = k[len("backbone.") :]
            if k.startswith("model."):
                k = k[len("model.") :]

            if k.startswith("head.") or k.startswith("classifier."):
                continue

            cleaned[k] = v
        return cleaned
