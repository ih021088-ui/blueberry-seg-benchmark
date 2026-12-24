import argparse
import random
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image, ImageDraw
from torchvision.transforms import InterpolationMode

from semseg.datasets import *


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize image/mask rotation pairs')
    parser.add_argument('--cfg', type=str, required=True, help='Path to config yaml')
    parser.add_argument('--split', type=str, default='train', help='Dataset split to visualize')
    parser.add_argument('--degrees', type=float, default=5.0, help='Rotation range in degrees')
    parser.add_argument('--num-samples', type=int, default=10, help='Number of samples to save')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed for reproducible sampling')
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/rotation_debug',
        help='Directory to save visualization images',
    )
    return parser.parse_args()


def load_cfg(cfg_path: str):
    with open(cfg_path) as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def get_palette(dataset, num_classes: int):
    if hasattr(dataset, 'PALETTE'):
        palette = dataset.PALETTE
        if isinstance(palette, torch.Tensor):
            return palette.to(torch.uint8)
        return torch.tensor(palette, dtype=torch.uint8)

    if num_classes <= 2:
        return torch.tensor([
            [0, 0, 0],
            [0, 200, 0],
        ], dtype=torch.uint8)

    colors = [
        [0, 0, 0],
        [0, 200, 0],
        [220, 20, 60],
        [30, 144, 255],
        [255, 165, 0],
        [148, 0, 211],
        [255, 215, 0],
        [0, 206, 209],
    ]
    return torch.tensor(colors[:num_classes], dtype=torch.uint8)


def colorize_mask(mask: torch.Tensor, palette: torch.Tensor, ignore_label: int) -> torch.Tensor:
    mask = mask.to(torch.long)
    color_mask = torch.zeros((3, mask.shape[0], mask.shape[1]), dtype=torch.uint8)

    valid = (mask >= 0) & (mask < len(palette))
    if valid.any():
        color_mask[:, valid] = palette[mask[valid]].permute(1, 0)

    ignore = mask == ignore_label
    if ignore.any():
        color_mask[:, ignore] = torch.tensor([255, 0, 255], dtype=torch.uint8).view(3, 1)

    return color_mask


def tensor_to_pil_image(image: torch.Tensor) -> Image.Image:
    image = image.detach().cpu().to(torch.uint8)
    return TF.to_pil_image(image)


def tensor_to_pil_mask(mask: torch.Tensor, palette: torch.Tensor, ignore_label: int) -> Image.Image:
    color_mask = colorize_mask(mask.detach().cpu(), palette, ignore_label)
    return TF.to_pil_image(color_mask)


def make_panel(images, captions, angle: float) -> Image.Image:
    pil_images = []
    for image in images:
        if image.mode != 'RGB':
            pil_images.append(image.convert('RGB'))
        else:
            pil_images.append(image)

    width, height = pil_images[0].size
    title_height = 32
    caption_height = 24
    canvas = Image.new('RGB', (width * len(pil_images), height + title_height + caption_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), f'rotation angle: {angle:+.2f} deg', fill=(0, 0, 0))

    for i, (image, caption) in enumerate(zip(pil_images, captions)):
        x = i * width
        canvas.paste(image, (x, title_height))
        draw.text((x + 10, title_height + height + 4), caption, fill=(0, 0, 0))

    return canvas


def main():
    args = parse_args()
    cfg = load_cfg(args.cfg)

    dataset_name = cfg['DATASET']['NAME']
    dataset_root = cfg['DATASET']['ROOT']
    dataset_cls = eval(dataset_name)
    dataset = dataset_cls(dataset_root, split=args.split, transform=None)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    total = min(args.num_samples, len(dataset))
    indices = rng.sample(range(len(dataset)), total)

    num_classes = getattr(dataset, 'n_classes', len(getattr(dataset, 'CLASSES', [])))
    palette = get_palette(dataset_cls, num_classes)
    ignore_label = int(getattr(dataset, 'ignore_label', cfg['DATASET'].get('IGNORE_LABEL', 0)))

    for order, index in enumerate(indices):
        image, mask = dataset[index]
        angle = rng.random() * 2 * args.degrees - args.degrees

        rotated_image = TF.rotate(
            image,
            angle,
            interpolation=InterpolationMode.BILINEAR,
            expand=False,
            fill=0,
        )
        rotated_mask = TF.rotate(
            mask.unsqueeze(0).float(),
            angle,
            interpolation=InterpolationMode.NEAREST,
            expand=False,
            fill=ignore_label,
        ).squeeze(0).long()

        panel = make_panel(
            [
                tensor_to_pil_image(image),
                tensor_to_pil_mask(mask, palette, ignore_label),
                tensor_to_pil_image(rotated_image),
                tensor_to_pil_mask(rotated_mask, palette, ignore_label),
            ],
            ['original image', 'original mask', 'rotated image', 'rotated mask'],
            angle,
        )

        output_path = output_dir / f'sample_{order:03d}_idx_{index:04d}_angle_{angle:+.2f}.png'
        panel.save(output_path)
        print(f'Saved {output_path}')


if __name__ == '__main__':
    main()
