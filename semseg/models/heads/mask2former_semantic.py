import torch
import torch.nn as nn
import torch.nn.functional as F


class Mask2FormerSemanticHead(nn.Module):
    """
    Minimal Mask2Former-style semantic head that works with this repo's backbones:
    - input: features = [c1, c2, c3, c4] (list of feature maps)
    - output: logits [B, num_classes, H, W] at stride 4 (then model upsamples to input size)
    """

    def __init__(
        self,
        in_channels,
        num_classes: int,
        hidden_dim: int = 256,
        num_queries: int = 100,
        nheads: int = 8,
        dim_feedforward: int = 2048,
        num_decoder_layers: int = 6,
        dropout: float = 0.0,
        use_task_token: bool = False,
        task_token_dim: int = 256,
    ) -> None:
        super().__init__()
        assert isinstance(in_channels, (list, tuple)) and len(in_channels) >= 1

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.use_task_token = use_task_token

        # Project multi-scale features to a common hidden dim
        self.proj = nn.ModuleList([nn.Conv2d(c, hidden_dim, kernel_size=1) for c in in_channels])

        # Learnable object queries
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Optional task token (OneFormer-style conditioning, semantic-only uses a fixed token)
        if use_task_token:
            self.task_embed = nn.Embedding(1, task_token_dim)
            self.task_proj = nn.Linear(task_token_dim, hidden_dim)

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # Prediction heads (class + mask)
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)  # +1 for "no-object"
        self.mask_embed_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, features):
        # Choose a target resolution: highest resolution feature (usually c1, stride 4)
        tgt_size = features[0].shape[-2:]

        # Fuse multi-scale into a single pixel feature map at tgt_size
        pix = 0.0
        for feat, proj in zip(features, self.proj):
            x = proj(feat)
            if x.shape[-2:] != tgt_size:
                x = F.interpolate(x, size=tgt_size, mode="bilinear", align_corners=False)
            pix = pix + x
        pix = pix / max(1, len(self.proj))  # [B, C, H, W]

        B, C, H, W = pix.shape
        memory = pix.flatten(2).transpose(1, 2)  # [B, HW, C]

        # Prepare queries
        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  # [B, Q, C]

        # Optional task conditioning (semantic token)
        if self.use_task_token:
            task = self.task_proj(self.task_embed.weight).unsqueeze(0).repeat(B, 1, 1)  # [B, 1, C]
            queries = queries + task

        # Decode
        hs = self.decoder(tgt=queries, memory=memory)  # [B, Q, C]

        # Predict per-query class and mask embeddings
        class_logits = self.class_head(hs)  # [B, Q, K+1]
        mask_embed = self.mask_embed_head(hs)  # [B, Q, C]

        # Mask logits: [B, Q, H, W]
        mask_logits = torch.einsum("bqc,bchw->bqhw", mask_embed, pix)

        # Mask2Former-style semantic aggregation in LOGIT space (BCEWithLogits-friendly).
        # Standard inference is `softmax(class) @ sigmoid(mask)`, but doing that and converting
        # back to a logit saturates at random init (sum over Q queries pushes the "prob" past
        # 1.0, the resulting logit hits the clamp boundary, and gradients die).
        # Instead, treat class softmax as an attention weight over queries and compute a
        # class-attention-weighted mean of the raw mask logits. This stays close to the mask
        # logit range at init, is fully differentiable, and recovers the paper's behavior as
        # class softmax becomes peaky during training.
        class_prob = F.softmax(class_logits, dim=-1)[..., : self.num_classes]   # [B, Q, K]
        weights = class_prob / (class_prob.sum(dim=1, keepdim=True) + 1e-8)     # normalize over Q per (B, K)
        sem_logits = torch.einsum("bqk,bqhw->bkhw", weights, mask_logits)       # [B, K, H, W]
        return sem_logits