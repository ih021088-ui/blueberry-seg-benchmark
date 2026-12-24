import argparse
from pathlib import Path
from typing import Optional

import torch
import yaml
from PIL import Image, ImageDraw
from torch.nn import functional as F
import torchvision.transforms.functional as TF

from semseg.datasets import *
from semseg.models import *
from semseg.augmentations import get_eval_augmentation


def parse_args():
    parser = argparse.ArgumentParser(description='Save best/worst test predictions as panels')
    parser.add_argument('--cfg', type=str, required=True, help='Path to config yaml')
    parser.add_argument('--model-path', type=str, default=None, help='Checkpoint path override')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'], help='Dataset split')
    parser.add_argument('--topk', type=int, default=10, help='Number of best/worst samples to save')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory override')
    return parser.parse_args()


def _resolve_model_name(name: str) -> str:
    return name.replace('-', '').replace('_', '')


def _use_binary_output(loss_cfg) -> bool:
    return loss_cfg['NAME'] in {'BinaryCrossEntropy', 'BCEDice', 'IoUFocal'}


def _get_model_output_channels(dataset, loss_cfg) -> int:
    return 1 if _use_binary_output(loss_cfg) else dataset.n_classes


def extract_logits(output):
    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, dict):
        for key in ['logits', 'seg_logits', 'semantic_logits', 'sem_logits', 'out']:
            value = output.get(key)
            if isinstance(value, torch.Tensor) and value.ndim == 4:
                return value
        for value in output.values():
            if isinstance(value, torch.Tensor) and value.ndim == 4:
                return value

    if isinstance(output, (list, tuple)):
        for value in reversed(output):
            if isinstance(value, torch.Tensor) and value.ndim == 4:
                return value

    raise TypeError(f'Cannot extract logits from output type: {type(output)}')


def get_model_path(cfg, override: Optional[str]) -> Path:
    if override:
        return Path(override)

    test_cfg = cfg.get('TEST', {})
    model_path_str = test_cfg.get('MODEL_PATH', '')
    model_path = Path(model_path_str) if model_path_str else Path('')
    if model_path.exists():
        return model_path

    save_dir = Path(cfg['SAVE_DIR'])
    model_name = cfg['MODEL']['NAME']
    backbone = cfg['MODEL']['BACKBONE']
    dataset_name = cfg['DATASET']['NAME']
    candidates = [
        save_dir / f'{model_name}_{backbone}_{dataset_name}_best.pth',
        save_dir / f'{model_name}_{backbone}_{dataset_name}.pth',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def get_palette(dataset_cls):
    if hasattr(dataset_cls, 'PALETTE'):
        palette = dataset_cls.PALETTE
        if isinstance(palette, torch.Tensor):
            return palette.to(torch.uint8)
        return torch.tensor(palette, dtype=torch.uint8)

    return torch.tensor([
        [0, 0, 0],
        [0, 200, 0],
    ], dtype=torch.uint8)


def colorize_mask(mask: torch.Tensor, palette: torch.Tensor, ignore_label: int) -> Image.Image:
    mask = mask.detach().cpu().to(torch.long)
    color = torch.zeros((3, mask.shape[0], mask.shape[1]), dtype=torch.uint8)

    valid = (mask >= 0) & (mask < len(palette))
    if valid.any():
        color[:, valid] = palette[mask[valid]].permute(1, 0)

    ignore = mask == ignore_label
    if ignore.any():
        color[:, ignore] = torch.tensor([255, 0, 255], dtype=torch.uint8).view(3, 1)

    return TF.to_pil_image(color)


def to_pil(tensor: torch.Tensor) -> Image.Image:
    return TF.to_pil_image(tensor.detach().cpu().to(torch.uint8))


def make_overlay(image: torch.Tensor, pred_mask: torch.Tensor, palette: torch.Tensor) -> Image.Image:
    base = image.detach().cpu().to(torch.uint8).permute(1, 2, 0).float()
    pred_rgb = palette[pred_mask.detach().cpu().to(torch.long)].float()
    overlay = (0.45 * base + 0.55 * pred_rgb).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(overlay.numpy())


def compute_binary_scores(pred_mask: torch.Tensor, true_mask: torch.Tensor):
    pred_fg = pred_mask == 1
    true_fg = true_mask == 1

    tp = (pred_fg & true_fg).sum().item()
    fp = (pred_fg & ~true_fg).sum().item()
    fn = (~pred_fg & true_fg).sum().item()

    denom_iou = tp + fp + fn
    denom_dice = 2 * tp + fp + fn
    iou = tp / denom_iou if denom_iou > 0 else 1.0
    dice = (2 * tp) / denom_dice if denom_dice > 0 else 1.0
    return iou, dice


def build_panel(sample, palette: torch.Tensor, ignore_label: int) -> Image.Image:
    original = to_pil(sample['image'])
    gt = colorize_mask(sample['label'], palette, ignore_label)
    pred = colorize_mask(sample['pred'], palette, ignore_label)
    overlay = make_overlay(sample['image'], sample['pred'], palette)

    images = [original.convert('RGB'), gt.convert('RGB'), pred.convert('RGB'), overlay.convert('RGB')]
    captions = ['original', 'gt', 'prediction', 'overlay']
    width, height = images[0].size
    title_height = 48
    caption_height = 24
    panel = Image.new('RGB', (width * 4, height + title_height + caption_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(panel)
    title = f"idx={sample['index']:04d} dice={sample['dice']:.4f} iou={sample['iou']:.4f}"
    draw.text((10, 12), title, fill=(0, 0, 0))

    for idx, (image, caption) in enumerate(zip(images, captions)):
        x = idx * width
        panel.paste(image, (x, title_height))
        draw.text((x + 10, title_height + height + 4), caption, fill=(0, 0, 0))

    return panel


@torch.no_grad()
def main():
    args = parse_args()
    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    device = torch.device(cfg['DEVICE'])
    dataset_cls = eval(cfg['DATASET']['NAME'])
    section_cfg = cfg['TEST'] if args.split == 'test' else cfg.get('EVAL', {})
    image_size = section_cfg.get('IMAGE_SIZE', cfg['TRAIN']['IMAGE_SIZE'])
    transform = get_eval_augmentation(
        image_size,
        seg_fill=cfg['DATASET']['IGNORE_LABEL'],
        use_crop=bool(section_cfg.get('CROP', False)),
        augment=bool(section_cfg.get('AUGMENT', False)),
    )
    dataset = dataset_cls(cfg['DATASET']['ROOT'], args.split, transform)

    model_path = get_model_path(cfg, args.model_path)
    model_name = _resolve_model_name(cfg['MODEL']['NAME'])
    model_cls = eval(model_name)
    model_output_channels = _get_model_output_channels(dataset, cfg['LOSS'])
    if model_name in ['CondNet', 'LightHam', 'TopFormer', 'Lawin'] and cfg['MODEL'].get('HEAD_CHANNELS') is not None:
        model = model_cls(cfg['MODEL']['BACKBONE'], model_output_channels, cfg['MODEL']['HEAD_CHANNELS'])
    else:
        model = model_cls(cfg['MODEL']['BACKBONE'], model_output_channels)

    state = torch.load(str(model_path), map_location='cpu')
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()

    palette = get_palette(dataset_cls)
    ignore_label = int(cfg['DATASET'].get('IGNORE_LABEL', getattr(dataset, 'ignore_label', 255)))

    results = []
    for index in range(len(dataset)):
        image, label = dataset[index]
        logits = extract_logits(model(image.unsqueeze(0).to(device)))
        if logits.shape[-2:] != label.shape[-2:]:
            logits = F.interpolate(logits, size=label.shape[-2:], mode='bilinear', align_corners=False)
        if _use_binary_output(cfg['LOSS']):
            pred = (torch.sigmoid(logits) >= 0.5).squeeze(0).squeeze(0).long().cpu()
        else:
            pred = logits.softmax(dim=1).argmax(dim=1).squeeze(0).cpu()
        iou, dice = compute_binary_scores(pred, label)
        results.append({
            'index': index,
            'image': image.cpu(),
            'label': label.cpu(),
            'pred': pred,
            'iou': iou,
            'dice': dice,
        })

    results.sort(key=lambda item: item['dice'], reverse=True)
    topk = min(args.topk, len(results))
    best_samples = results[:topk]
    worst_samples = list(reversed(results[-topk:]))

    default_output = Path(cfg['SAVE_DIR']) / f'{args.split}_vis_ranked'
    output_dir = Path(args.output_dir) if args.output_dir else default_output
    best_dir = output_dir / f'best_{topk}'
    worst_dir = output_dir / f'worst_{topk}'
    best_dir.mkdir(parents=True, exist_ok=True)
    worst_dir.mkdir(parents=True, exist_ok=True)

    for rank, sample in enumerate(best_samples, start=1):
        panel = build_panel(sample, palette, ignore_label)
        name = f"rank_{rank:02d}_idx_{sample['index']:04d}_dice_{sample['dice']:.4f}_iou_{sample['iou']:.4f}.png"
        panel.save(best_dir / name)

    for rank, sample in enumerate(worst_samples, start=1):
        panel = build_panel(sample, palette, ignore_label)
        name = f"rank_{rank:02d}_idx_{sample['index']:04d}_dice_{sample['dice']:.4f}_iou_{sample['iou']:.4f}.png"
        panel.save(worst_dir / name)

    print(f'Saved best {topk} visualizations to {best_dir}')
    print(f'Saved worst {topk} visualizations to {worst_dir}')


if __name__ == '__main__':
    main()
