import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from typing import Tuple


class BlueberryDataset(Dataset):
    """
    Binary semantic segmentation dataset for blueberry detection.
    0: background
    1: blueberry
    """

    CLASSES = ['background', 'blueberry']

    def __init__(self, root: str, split: str = 'train', transform=None) -> None:
        super().__init__()
        assert split in ['train', 'val', 'test']

        self.root = Path(root)
        self.split = split
        self.transform = transform

        self.n_classes = 2
        self.ignore_label = 255

        # dataset_split/<split>/images, dataset_split/<split>/masks
        self.img_dir = self.root / split / 'images'
        self.mask_dir = self.root / split / 'masks'

        self.files = sorted(self.img_dir.glob('*'))
        if not self.files:
            raise RuntimeError(f'No images found in {self.img_dir}')

        print(f'[BlueberryDataset] Found {len(self.files)} {split} images')

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        img_path = self.files[index]
        mask_path = self.mask_dir / img_path.name
        
        # 마스크 파일 찾기 (기존 코드 동일)
        if not mask_path.exists():
            candidates = sorted(self.mask_dir.glob(f"{img_path.stem}.*"))
            if not candidates:
                raise FileNotFoundError(f"Mask not found for image: {img_path.name}")
            mask_path = candidates[0]

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L') # 흑백(Grayscale)으로 로드

        # 텐서 변환
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
        mask = torch.from_numpy(np.array(mask)).long().unsqueeze(0)

        # --------------------------------------------------------
        # [수정된 부분] 라벨 값 정규화 (Cleaning)
        # --------------------------------------------------------
        # 기존: mask[mask == 255] = 1 (9는 처리 안 됨)
        # 수정: 0(배경)보다 큰 값은 전부 1(블루베리)로 통일!
        mask[mask > 0] = 1  
        # --------------------------------------------------------

        if self.transform:
            image, mask = self.transform(image, mask)

        return image, mask.squeeze(0)