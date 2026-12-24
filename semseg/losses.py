import torch
from torch import nn, Tensor
from torch.nn import functional as F


BINARY_LOSS_NAMES = {'BinaryCrossEntropy', 'BCEDice', 'IoUFocal'}


class CrossEntropy(nn.Module):
    def __init__(self, ignore_label: int = 255, weight: Tensor = None, aux_weights: list = [1, 0.4, 0.4]) -> None:
        super().__init__()
        self.aux_weights = aux_weights
        self.criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_label)

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        # preds in shape [B, C, H, W] and labels in shape [B, H, W]
        return self.criterion(preds, labels)

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


class OhemCrossEntropy(nn.Module):
    def __init__(self, ignore_label: int = 255, weight: Tensor = None, thresh: float = 0.7, aux_weights: list = [1, 1]) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.aux_weights = aux_weights
        self.thresh = -torch.log(torch.tensor(thresh, dtype=torch.float))
        self.criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_label, reduction='none')

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        # preds in shape [B, C, H, W] and labels in shape [B, H, W]
        n_min = labels[labels != self.ignore_label].numel() // 16
        loss = self.criterion(preds, labels).view(-1)
        loss_hard = loss[loss > self.thresh]

        if loss_hard.numel() < n_min:
            loss_hard, _ = loss.topk(n_min)

        return torch.mean(loss_hard)

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


class FocalLoss(nn.Module):
    def __init__(
        self,
        ignore_label: int = 255,
        weight: Tensor = None,
        alpha: float = 0.25,
        gamma: float = 2.0,
        aux_weights: list = [1, 0.4, 0.4],
    ) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.alpha = alpha
        self.gamma = gamma
        self.aux_weights = aux_weights
        self.criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_label, reduction='none')

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        ce_loss = self.criterion(preds, labels)
        valid_mask = labels != self.ignore_label
        if not valid_mask.any():
            return (preds * 0).sum()

        ce_loss = ce_loss[valid_mask]
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


class BinaryCrossEntropy(nn.Module):
    def __init__(
        self,
        ignore_label: int = 255,
        weight: Tensor = None,
        pos_weight: float = 1.0,
        aux_weights: list = [1, 0.4, 0.4],
    ) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.aux_weights = aux_weights
        self.register_buffer('pos_weight_tensor', torch.tensor([pos_weight], dtype=torch.float32))

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        if labels.ndim == 3:
            labels = labels.unsqueeze(1)

        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
        elif preds.ndim != 4:
            raise ValueError(f"BinaryCrossEntropy expects preds with 3 or 4 dims, got shape {tuple(preds.shape)}")

        if preds.shape[1] != 1:
            raise ValueError(
                'BinaryCrossEntropy expects a single-channel prediction [B, 1, H, W]. '
                f'Got shape {tuple(preds.shape)}. Set the model output channels to 1 when using BCE.'
            )

        valid_mask = labels != self.ignore_label
        if not valid_mask.any():
            return (preds * 0).sum()

        preds_valid = preds[valid_mask]
        labels_valid = labels[valid_mask].float()
        pos_weight = self.pos_weight_tensor.to(device=preds.device, dtype=preds.dtype)
        return F.binary_cross_entropy_with_logits(preds_valid, labels_valid, pos_weight=pos_weight)

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


class BCEDice(nn.Module):
    def __init__(
        self,
        ignore_label: int = 255,
        weight: Tensor = None,
        pos_weight: float = 1.0,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1e-6,
        aux_weights: list = [1, 0.4, 0.4],
    ) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.aux_weights = aux_weights
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.register_buffer('pos_weight_tensor', torch.tensor([pos_weight], dtype=torch.float32))

    def _prepare_binary_tensors(self, preds: Tensor, labels: Tensor):
        if labels.ndim == 3:
            labels = labels.unsqueeze(1)

        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
        elif preds.ndim != 4:
            raise ValueError(f"BCEDice expects preds with 3 or 4 dims, got shape {tuple(preds.shape)}")

        if preds.shape[1] != 1:
            raise ValueError(
                'BCEDice expects a single-channel prediction [B, 1, H, W]. '
                f'Got shape {tuple(preds.shape)}. Set the model output channels to 1 when using BCEDice.'
            )

        valid_mask = labels != self.ignore_label
        return preds, labels.float(), valid_mask

    def _binary_dice_loss(self, preds: Tensor, labels: Tensor, valid_mask: Tensor) -> Tensor:
        probs = torch.sigmoid(preds)
        valid_mask = valid_mask.to(preds.dtype)

        probs = probs * valid_mask
        labels = labels * valid_mask

        intersection = torch.sum(probs * labels, dim=(1, 2, 3))
        denominator = torch.sum(probs, dim=(1, 2, 3)) + torch.sum(labels, dim=(1, 2, 3))
        dice_score = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1 - dice_score.mean()

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        preds, labels, valid_mask = self._prepare_binary_tensors(preds, labels)
        if not valid_mask.any():
            return (preds * 0).sum()

        preds_valid = preds[valid_mask]
        labels_valid = labels[valid_mask]
        pos_weight = self.pos_weight_tensor.to(device=preds.device, dtype=preds.dtype)
        bce_loss = F.binary_cross_entropy_with_logits(preds_valid, labels_valid, pos_weight=pos_weight)
        dice_loss = self._binary_dice_loss(preds, labels, valid_mask)
        return (self.bce_weight * bce_loss) + (self.dice_weight * dice_loss)

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


class IoUFocal(nn.Module):
    def __init__(
        self,
        ignore_label: int = 255,
        weight: Tensor = None,
        alpha: float = 0.8,
        gamma: float = 0.2,
        iou_weight: float = 1.0,
        focal_weight: float = 1.0,
        smooth: float = 1e-4,
        aux_weights: list = [1, 0.4, 0.4],
    ) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.alpha = alpha
        self.gamma = gamma
        self.iou_weight = iou_weight
        self.focal_weight = focal_weight
        self.smooth = smooth
        self.aux_weights = aux_weights
        self.weight = weight

    def _prepare_binary_tensors(self, preds: Tensor, labels: Tensor):
        if labels.ndim == 3:
            labels = labels.unsqueeze(1)

        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
        elif preds.ndim != 4:
            raise ValueError(f"IoUFocal expects preds with 3 or 4 dims, got shape {tuple(preds.shape)}")

        if preds.shape[1] != 1:
            raise ValueError(
                'IoUFocal expects a single-channel prediction [B, 1, H, W]. '
                f'Got shape {tuple(preds.shape)}. Set the model output channels to 1 when using IoUFocal.'
            )

        valid_mask = labels != self.ignore_label
        return preds, labels.float(), valid_mask

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        preds, labels, valid_mask = self._prepare_binary_tensors(preds, labels)
        if not valid_mask.any():
            return (preds * 0).sum()

        # Compute loss terms in fp32 to avoid AMP underflow/overflow around sigmoid/log.
        logits = preds.float()
        targets = labels.float()
        valid_mask_f = valid_mask.to(logits.dtype)

        probs = torch.sigmoid(logits).clamp(min=self.smooth, max=1.0 - self.smooth)
        probs = probs * valid_mask_f
        targets = targets * valid_mask_f

        intersection = torch.sum(probs * targets, dim=(1, 2, 3))
        union = torch.sum(probs + targets - probs * targets, dim=(1, 2, 3))
        iou_loss = 1 - (intersection + self.smooth) / (union + self.smooth)

        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        alpha_factor = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_term = alpha_factor * (1.0 - pt) ** self.gamma * bce_loss
        focal_term = focal_term * valid_mask_f
        valid_count = valid_mask_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
        focal_loss = focal_term.sum(dim=(1, 2, 3)) / valid_count

        total = (self.iou_weight * iou_loss.mean()) + (self.focal_weight * focal_loss.mean())
        return total.to(dtype=preds.dtype)

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


class Dice(nn.Module):
    def __init__(self, ignore_label: int = 255, delta: float = 0.5, aux_weights: list = [1, 0.4, 0.4]):
        """
        delta: Controls weight given to FP and FN. This equals to dice score when delta=0.5
        """
        super().__init__()
        self.ignore_label = ignore_label
        self.delta = delta
        self.aux_weights = aux_weights

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        # preds in shape [B, C, H, W] and labels in shape [B, H, W]
        num_classes = preds.shape[1]
        preds = F.softmax(preds, dim=1)

        valid_mask = (labels != self.ignore_label) & (labels >= 0) & (labels < num_classes)
        safe_labels = labels.clone()
        safe_labels[~valid_mask] = 0
        labels = F.one_hot(safe_labels, num_classes).permute(0, 3, 1, 2).to(preds.dtype)
        valid_mask = valid_mask.unsqueeze(1).to(preds.dtype)

        preds = preds * valid_mask
        labels = labels * valid_mask

        tp = torch.sum(labels * preds, dim=(2, 3))
        fn = torch.sum(labels * (1 - preds), dim=(2, 3))
        fp = torch.sum((1 - labels) * preds, dim=(2, 3))

        dice_score = (tp + 1e-6) / (tp + self.delta * fn + (1 - self.delta) * fp + 1e-6)
        dice_score = torch.sum(1 - dice_score, dim=-1)

        dice_score = dice_score / num_classes
        return dice_score.mean()

    def forward(self, preds, targets: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, targets) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, targets)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(
        self,
        ignore_label: int = 255,
        weight: Tensor = None,
        smoothing: float = 0.1,
        aux_weights: list = [1, 0.4, 0.4],
    ) -> None:
        super().__init__()
        self.aux_weights = aux_weights
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_label,
            label_smoothing=smoothing,
        )

    def _forward(self, preds: Tensor, labels: Tensor) -> Tensor:
        return self.criterion(preds, labels)

    def forward(self, preds, labels: Tensor) -> Tensor:
        if isinstance(preds, tuple):
            return sum([w * self._forward(pred, labels) for (pred, w) in zip(preds, self.aux_weights)])
        return self._forward(preds, labels)


__all__ = [
    'CrossEntropy',
    'OhemCrossEntropy',
    'FocalLoss',
    'Dice',
    'BinaryCrossEntropy',
    'BCEDice',
    'IoUFocal',
    'LabelSmoothingCrossEntropy',
]


def get_loss(
    loss_fn_name: str = 'CrossEntropy',
    ignore_label: int = 255,
    cls_weights: Tensor = None,
    pos_weight: float = 1.0,
    alpha: float = 0.25,
    gamma: float = 2.0,
    thresh: float = 0.7,
    smoothing: float = 0.1,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    iou_weight: float = 1.0,
    focal_weight: float = 1.0,
    smooth: float = 1e-6,
):
    assert loss_fn_name in __all__, f"Unavailable loss function name >> {loss_fn_name}.\nAvailable loss functions: {__all__}"
    if loss_fn_name == 'Dice':
        return Dice(ignore_label=ignore_label)
    if loss_fn_name == 'BinaryCrossEntropy':
        return BinaryCrossEntropy(ignore_label=ignore_label, pos_weight=pos_weight)
    if loss_fn_name == 'BCEDice':
        return BCEDice(
            ignore_label=ignore_label,
            pos_weight=pos_weight,
            bce_weight=bce_weight,
            dice_weight=dice_weight,
            smooth=smooth,
        )
    if loss_fn_name == 'IoUFocal':
        return IoUFocal(
            ignore_label=ignore_label,
            alpha=alpha,
            gamma=gamma,
            iou_weight=iou_weight,
            focal_weight=focal_weight,
            smooth=smooth,
        )
    if loss_fn_name == 'FocalLoss':
        return FocalLoss(ignore_label=ignore_label, weight=cls_weights, alpha=alpha, gamma=gamma)
    if loss_fn_name == 'OhemCrossEntropy':
        return OhemCrossEntropy(ignore_label=ignore_label, weight=cls_weights, thresh=thresh)
    if loss_fn_name == 'LabelSmoothingCrossEntropy':
        return LabelSmoothingCrossEntropy(ignore_label=ignore_label, weight=cls_weights, smoothing=smoothing)
    return eval(loss_fn_name)(ignore_label, cls_weights)


if __name__ == '__main__':
    pred = torch.randint(0, 19, (2, 19, 480, 640), dtype=torch.float)
    label = torch.randint(0, 19, (2, 480, 640), dtype=torch.long)
    loss_fn = Dice()
    y = loss_fn(pred, label)
    print(y)
