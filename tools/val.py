import torch
import argparse
import yaml
import math
import sys
from pathlib import Path
from tqdm import tqdm
from tabulate import tabulate
from torch.utils.data import DataLoader
from torch.nn import functional as F
from semseg.models import *
from semseg.datasets import *
from semseg.augmentations import get_eval_augmentation
from semseg.metrics import Metrics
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


@torch.no_grad()
def evaluate(model, dataloader, device, loss_cfg):
    model.eval()
    metrics = Metrics(dataloader.dataset.n_classes, dataloader.dataset.ignore_label, device)

    # GPU 메모리 통계 초기화
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Eval")

    for i, (images, labels) in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # [디버깅] 첫 배치에서 실제 텐서 위치 확인 (빨간색 경고처럼 출력)
        if i == 0:
            if images.device.type == 'cpu':
                tqdm.write("\n" + "="*50)
                tqdm.write(" [WARNING] 현재 데이터가 CPU에 있습니다! (GPU 사용 안함)")
                tqdm.write(" configs/blueberry.yaml 파일의 DEVICE 설정을 확인하세요.")
                tqdm.write("="*50 + "\n")
            else:
                tqdm.write(f"\n[Info] Running on GPU: {torch.cuda.get_device_name(0)}")

        # 1. 모델 예측
        preds = model(images)
        
        # 2. 강제 리사이즈 (라벨 크기에 맞춤)
        target_h, target_w = labels.shape[-2], labels.shape[-1]
        if preds.shape[-2] != target_h or preds.shape[-1] != target_w:
            preds = F.interpolate(preds, size=(target_h, target_w), mode='bilinear', align_corners=False)

        preds = _prepare_pred_mask(preds, loss_cfg)

        metrics.update(preds, labels)
        
        # [수정] 메모리 사용량 업데이트 (MB 단위)
        if torch.cuda.is_available() and device.type == 'cuda':
            mem_use = torch.cuda.memory_allocated(device) / 1024**2
            mem_max = torch.cuda.max_memory_allocated(device) / 1024**2
            pbar.set_postfix({'Mem': f'{mem_use:.0f}MB', 'Max': f'{mem_max:.0f}MB'})
        else:
            pbar.set_postfix({'Device': 'CPU'})
    
    acc, macc = metrics.compute_pixel_acc()
    f1, mf1 = metrics.compute_f1()
    ious, miou = metrics.compute_iou()
    precision, mprecision = metrics.compute_precision()
    recall, mrecall = metrics.compute_recall()

    return acc, macc, f1, mf1, ious, miou, precision, mprecision, recall, mrecall


@torch.no_grad()
def evaluate_msf(model, dataloader, device, scales, flip, loss_cfg):
    model.eval()
    n_classes = dataloader.dataset.n_classes
    metrics = Metrics(n_classes, dataloader.dataset.ignore_label, device)
    binary_output = _use_binary_output(loss_cfg)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pbar = tqdm(dataloader, desc="Eval MSF")
    
    for images, labels in pbar:
        labels = labels.to(device)
        B, H, W = labels.shape
        channels = 1 if binary_output else n_classes
        scaled_logits = torch.zeros(B, channels, H, W).to(device)

        for scale in scales:
            new_H, new_W = int(scale * H), int(scale * W)
            new_H, new_W = int(math.ceil(new_H / 32)) * 32, int(math.ceil(new_W / 32)) * 32
            
            scaled_images = F.interpolate(images, size=(new_H, new_W), mode='bilinear', align_corners=True)
            scaled_images = scaled_images.to(device)
            
            logits = model(scaled_images)
            
            logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=True)
            if binary_output:
                scaled_logits += torch.sigmoid(logits)
            else:
                scaled_logits += logits.softmax(dim=1)

            if flip:
                scaled_images = torch.flip(scaled_images, dims=(3,))
                logits = model(scaled_images)
                logits = torch.flip(logits, dims=(3,))
                logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=True)
                if binary_output:
                    scaled_logits += torch.sigmoid(logits)
                else:
                    scaled_logits += logits.softmax(dim=1)

        if binary_output:
            preds = (scaled_logits >= 0.5).squeeze(1).long()
        else:
            preds = scaled_logits.argmax(dim=1)
        metrics.update(preds, labels)
        
        if torch.cuda.is_available() and device.type == 'cuda':
            mem_use = torch.cuda.memory_allocated() / 1024**2
            mem_max = torch.cuda.max_memory_allocated() / 1024**2
            pbar.set_postfix({'Mem': f'{mem_use:.0f}MB', 'Max': f'{mem_max:.0f}MB'})
    
    acc, macc = metrics.compute_pixel_acc()
    f1, mf1 = metrics.compute_f1()
    ious, miou = metrics.compute_iou()
    precision, mprecision = metrics.compute_precision()
    recall, mrecall = metrics.compute_recall()
    return acc, macc, f1, mf1, ious, miou, precision, mprecision, recall, mrecall


def main(cfg, split_override=None, model_path_override=None, use_test_cfg=False):
    # --- [Device 진단 코드 시작] ---
    print("\n" + "="*30)
    print(" >>> SYSTEM CHECK <<<")
    
    # 1. CUDA 사용 가능 여부 확인
    cuda_available = torch.cuda.is_available()
    print(f" 1. CUDA Available: {cuda_available}")
    
    # 2. Config 파일 설정 확인
    cfg_device = cfg.get('DEVICE', 'cuda') # 없으면 기본 cuda
    print(f" 2. Config Setting: '{cfg_device}'")

    if not cuda_available:
        print(" [!] 주의: PyTorch가 GPU를 찾지 못했습니다. 드라이버나 설치를 확인하세요.")
        device = torch.device('cpu')
    else:
        # CUDA가 있는데 Config가 cpu라면 경고
        if cfg_device == 'cpu':
            print(" [!] 주의: GPU가 있지만 Config 파일이 'cpu'로 설정되어 있습니다.")
            device = torch.device('cpu')
        else:
            device = torch.device(cfg_device)
            print(f" 3. Target GPU: {torch.cuda.get_device_name(device)}")

    print(f" >>> Final Device: {device}")
    print("="*30 + "\n")
    # --- [Device 진단 코드 끝] ---

    section_cfg = cfg['TEST'] if use_test_cfg else cfg['EVAL']
    eval_cfg = cfg.get('EVAL', {})
    transform = get_eval_augmentation(
        section_cfg['IMAGE_SIZE'],
        seg_fill=cfg['DATASET']['IGNORE_LABEL'],
        augment=bool(section_cfg.get('AUGMENT', False)),
    )
    default_split = 'test' if use_test_cfg else 'val'
    split = split_override if split_override is not None else section_cfg.get('SPLIT', default_split)
    dataset = eval(cfg['DATASET']['NAME'])(cfg['DATASET']['ROOT'], split, transform)
    dataloader = DataLoader(dataset, 1, num_workers=1, pin_memory=True)
    model_output_channels = _get_model_output_channels(dataset, cfg['LOSS'])

    model_path_str = model_path_override if model_path_override is not None else section_cfg.get('MODEL_PATH', '')
    model_path = Path(model_path_str) if model_path_str else Path('')
    if not model_path.exists(): model_path = Path(cfg['SAVE_DIR']) / f"{cfg['MODEL']['NAME']}_{cfg['MODEL']['BACKBONE']}_{cfg['DATASET']['NAME']}.pth"
    print(f"Evaluating {model_path}...")

    model_name = _resolve_model_name(cfg['MODEL']['NAME'])
    model_cls = eval(model_name)
    if model_name in ['CondNet', 'LightHam', 'TopFormer','Lawin'] and cfg['MODEL'].get('HEAD_CHANNELS') is not None:
        model = model_cls(cfg['MODEL']['BACKBONE'], model_output_channels, cfg['MODEL']['HEAD_CHANNELS'])
    else:
        model = model_cls(cfg['MODEL']['BACKBONE'], model_output_channels)
    
    # Load Model
    model.load_state_dict(torch.load(str(model_path), map_location='cpu'))
    model = model.to(device)

    msf_cfg = eval_cfg.get('MSF', {'ENABLE': False, 'FLIP': True, 'SCALES': [1.0]})
    if msf_cfg['ENABLE']:
        acc, macc, f1, mf1, ious, miou, precision, mprecision, recall, mrecall = evaluate_msf(model, dataloader, device, msf_cfg['SCALES'], msf_cfg['FLIP'], cfg['LOSS'])
    else:
        acc, macc, f1, mf1, ious, miou, precision, mprecision, recall, mrecall = evaluate(model, dataloader, device, cfg['LOSS'])

    dice = f1
    table = {
        'Class': list(dataset.CLASSES),
        'IoU': ious,
        'Dice': dice,
        'Precision': precision,
        'Recall': recall,
    }

    print(tabulate(table, headers='keys'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='configs/custom.yaml')
    parser.add_argument('--split', type=str, default=None, choices=['train', 'val', 'test'])
    parser.add_argument('--model-path', type=str, default=None)
    parser.add_argument('--use-test-cfg', action='store_true')
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    setup_cudnn()
    main(
        cfg,
        split_override=args.split,
        model_path_override=args.model_path,
        use_test_cfg=args.use_test_cfg,
    )
