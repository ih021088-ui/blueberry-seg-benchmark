"""Test set 시각화: 원본 / GT / 예측 / 에러맵(TP/FP/FN) 4장을 나란히 저장.

사용법:
    python tools/visualize_errors.py --cfg configs/blueberry_ccaseg_pvt_b2_bce.yaml

옵션:
    --max-images N   최대 N장만 시각화 (기본: 전체)
    --save-dir DIR   저장 경로 (기본: output/<모델명>/error_vis)
"""

import torch
import argparse
import yaml
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.nn import functional as F
from PIL import Image

from semseg.models import *
from semseg.datasets import *
from semseg.augmentations import get_eval_augmentation
from semseg.utils.utils import setup_cudnn


def _resolve_model_name(name: str) -> str:
    return name.replace('-', '').replace('_', '')


def _use_binary_output(loss_cfg) -> bool:
    return loss_cfg['NAME'] in {'BinaryCrossEntropy', 'BCEDice', 'IoUFocal'}


def _get_model_output_channels(dataset, loss_cfg) -> int:
    return 1 if _use_binary_output(loss_cfg) else dataset.n_classes


def _prepare_pred_mask(logits: torch.Tensor, loss_cfg) -> torch.Tensor:
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if _use_binary_output(loss_cfg):
        return (torch.sigmoid(logits) >= 0.5).squeeze(1).long()
    return logits.softmax(dim=1).argmax(dim=1)


def make_error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """블루베리(class=1) 기준 TP/FP/FN 컬러맵 생성.

    Returns:
        RGB numpy array
        - TP (맞춤): 초록 (0, 200, 0)
        - FP (없는데 있다고 함): 빨강 (255, 0, 0)
        - FN (있는데 못 찾음): 파랑 (0, 0, 255)
        - TN (배경 맞춤): 검정 (0, 0, 0)
    """
    h, w = pred.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)

    canvas[tp] = [0, 200, 0]    # 초록: 맞춤
    canvas[fp] = [255, 0, 0]    # 빨강: 오탐
    canvas[fn] = [0, 0, 255]    # 파랑: 미탐

    return canvas


def make_mask_overlay(image: np.ndarray, mask: np.ndarray, color, alpha=0.45) -> np.ndarray:
    """원본 이미지 위에 마스크를 반투명 오버레이."""
    overlay = image.copy()
    overlay[mask == 1] = (
        image[mask == 1] * (1 - alpha) + np.array(color) * alpha
    ).astype(np.uint8)
    return overlay


MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """정규화된 텐서를 원본 이미지(uint8)로 복원."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)  # HWC
    img = (img * STD + MEAN) * 255
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


@torch.no_grad()
def main(cfg, max_images, save_dir_override):
    device = torch.device(cfg['DEVICE'])

    test_cfg = cfg['TEST']
    image_size = test_cfg.get('IMAGE_SIZE', cfg.get('EVAL', {}).get('IMAGE_SIZE', [512, 512]))

    transform = get_eval_augmentation(
        image_size,
        seg_fill=cfg['DATASET']['IGNORE_LABEL'],
        use_crop=bool(test_cfg.get('CROP', False)),
        augment=bool(test_cfg.get('AUGMENT', False)),
    )

    split = test_cfg.get('SPLIT', 'test')
    dataset = eval(cfg['DATASET']['NAME'])(cfg['DATASET']['ROOT'], split, transform)
    dataloader = DataLoader(dataset, 1, num_workers=1, pin_memory=True)
    model_output_channels = _get_model_output_channels(dataset, cfg['LOSS'])

    # 모델 로드
    model_path_str = test_cfg.get('MODEL_PATH', '')
    model_path = Path(model_path_str) if model_path_str else Path('')
    if not model_path.exists():
        model_path = Path(cfg['SAVE_DIR']) / f"{cfg['MODEL']['NAME']}_{cfg['MODEL']['BACKBONE']}_{cfg['DATASET']['NAME']}_best.pth"

    print(f"Model: {model_path}")

    model_name = _resolve_model_name(cfg['MODEL']['NAME'])
    model_cls = eval(model_name)
    if model_name in ['CondNet', 'LightHam', 'TopFormer', 'Lawin'] and cfg['MODEL'].get('HEAD_CHANNELS') is not None:
        model = model_cls(cfg['MODEL']['BACKBONE'], model_output_channels, cfg['MODEL']['HEAD_CHANNELS'])
    else:
        model = model_cls(cfg['MODEL']['BACKBONE'], model_output_channels)
    model.load_state_dict(torch.load(str(model_path), map_location='cpu'), strict=False)
    model = model.to(device)
    model.eval()

    # 저장 경로
    if save_dir_override:
        save_dir = Path(save_dir_override)
    else:
        save_dir = Path(cfg['SAVE_DIR']) / 'error_vis'
    save_dir.mkdir(parents=True, exist_ok=True)

    # 파일명 리스트 가져오기
    img_files = sorted(dataset.img_dir.glob('*'))

    total = min(max_images, len(dataloader)) if max_images else len(dataloader)
    pbar = tqdm(enumerate(dataloader), total=total, desc="Visualizing")

    for i, (images, labels) in pbar:
        if max_images and i >= max_images:
            break

        images = images.to(device)
        labels = labels.to(device)

        preds = model(images)
        target_h, target_w = labels.shape[-2], labels.shape[-1]
        if preds.shape[-2] != target_h or preds.shape[-1] != target_w:
            preds = F.interpolate(preds, size=(target_h, target_w), mode='bilinear', align_corners=False)
        preds = _prepare_pred_mask(preds, cfg['LOSS'])

        # numpy 변환
        pred_np = preds[0].cpu().numpy()
        gt_np = labels[0].cpu().numpy()
        orig_img = denormalize(images[0])

        # 4장 만들기
        gt_overlay = make_mask_overlay(orig_img, gt_np, color=[0, 200, 0])
        pred_overlay = make_mask_overlay(orig_img, pred_np, color=[255, 100, 0])
        error_map = make_error_map(pred_np, gt_np)

        # 가로로 합치기: 원본 | GT overlay | Pred overlay | Error map
        combined = np.concatenate([orig_img, gt_overlay, pred_overlay, error_map], axis=1)

        fname = img_files[i].stem if i < len(img_files) else f"{i:04d}"
        Image.fromarray(combined).save(save_dir / f"{fname}.png")

    print(f"\n저장 완료: {save_dir} ({total}장)")
    print("범례 - 에러맵(우측): 초록=TP(맞춤), 빨강=FP(오탐), 파랑=FN(미탐)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=True)
    parser.add_argument('--max-images', type=int, default=None, help='최대 시각화 이미지 수')
    parser.add_argument('--save-dir', type=str, default=None, help='저장 경로 (기본: output/<모델>/error_vis)')
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    setup_cudnn()
    main(cfg, args.max_images, args.save_dir)
