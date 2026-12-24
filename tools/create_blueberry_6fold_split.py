"""
Generate a 6-fold cross-validation split of the blueberry dataset using GroupKFold,
where the group key is `Camera N Video (X)` (parsed from the filename). This prevents
data leakage between adjacent video frames being placed across train/val/test.

Each fold k (1..6) gets:
    test  = images whose group is in GroupKFold split k
    val   = images whose group is in GroupKFold split (k % 6) + 1   (next fold rotated)
    train = remaining 4 folds

Files are linked via os.link (hardlink) into:
    {OUT_ROOT}/cv{k}/{train,val,test}/{images,masks}/
so disk usage stays close to 1x of the unsplit dataset.

Usage:
    python tools/create_blueberry_6fold_split.py \
        --src   /data/project/2026winter/cih0210/dataset_unsplit \
        --out   /data/project/2026winter/cih0210/dataset_6fold
"""
import argparse
import os
import re
import sys
from pathlib import Path

from sklearn.model_selection import GroupKFold


GROUP_RE = re.compile(r"(Camera \d+ Video \(\d+\))_\d+\.[a-zA-Z]+$")


def group_of(name: str) -> str:
    m = GROUP_RE.match(name)
    if not m:
        raise ValueError(f"Could not parse group from filename: {name}")
    return m.group(1)


def link_pair(src_img: Path, src_msk: Path, dst_img_dir: Path, dst_msk_dir: Path) -> None:
    """Create hardlinks for an image+mask pair into the destination split."""
    dst_img = dst_img_dir / src_img.name
    dst_msk = dst_msk_dir / src_msk.name
    if not dst_img.exists():
        os.link(src_img, dst_img)
    if not dst_msk.exists():
        os.link(src_msk, dst_msk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to dataset_unsplit (containing images/ and masks/)")
    ap.add_argument("--out", required=True, help="Output root for dataset_6fold/")
    ap.add_argument("--n-splits", type=int, default=6)
    ap.add_argument("--img-ext", default=".bmp")
    ap.add_argument("--mask-ext", default=".png")
    args = ap.parse_args()

    src_root = Path(args.src)
    out_root = Path(args.out)
    img_dir = src_root / "images"
    msk_dir = src_root / "masks"

    if not img_dir.is_dir() or not msk_dir.is_dir():
        sys.exit(f"src must contain images/ and masks/ subfolders. Got: {src_root}")

    # Collect image filenames and verify mask counterparts exist.
    images = sorted(p.name for p in img_dir.iterdir() if p.suffix == args.img_ext)
    if not images:
        sys.exit(f"No {args.img_ext} files in {img_dir}")
    print(f"[info] Found {len(images)} images in {img_dir}")

    pairs = []
    missing_masks = 0
    for img_name in images:
        stem = Path(img_name).stem
        mask_name = stem + args.mask_ext
        if not (msk_dir / mask_name).exists():
            missing_masks += 1
            continue
        pairs.append((img_name, mask_name, group_of(img_name)))

    if missing_masks:
        sys.exit(f"[error] {missing_masks} images have no matching mask. Aborting.")

    groups = [p[2] for p in pairs]
    print(f"[info] Unique video groups: {len(set(groups))}")

    # GroupKFold is deterministic (no random_state); produces near-equal-size group folds.
    gkf = GroupKFold(n_splits=args.n_splits)
    fold_assignment = [-1] * len(pairs)
    for k, (_, te_idx) in enumerate(gkf.split(pairs, groups=groups)):
        for i in te_idx:
            fold_assignment[i] = k

    # Build directory layout.
    print(f"\n{'cv':>4} | {'train':>6} | {'val':>4} | {'test':>5}")
    print("-" * 30)
    for k in range(args.n_splits):
        val_k = (k + 1) % args.n_splits
        test_k = k
        train_idxs = [i for i, f in enumerate(fold_assignment) if f != val_k and f != test_k]
        val_idxs = [i for i, f in enumerate(fold_assignment) if f == val_k]
        test_idxs = [i for i, f in enumerate(fold_assignment) if f == test_k]

        cv_root = out_root / f"cv{k + 1}"
        for split_name, split_idxs in [("train", train_idxs), ("val", val_idxs), ("test", test_idxs)]:
            (cv_root / split_name / "images").mkdir(parents=True, exist_ok=True)
            (cv_root / split_name / "masks").mkdir(parents=True, exist_ok=True)
            for i in split_idxs:
                img_name, mask_name, _ = pairs[i]
                link_pair(
                    img_dir / img_name,
                    msk_dir / mask_name,
                    cv_root / split_name / "images",
                    cv_root / split_name / "masks",
                )

        # Verify group disjointness (sanity check).
        tr_groups = {pairs[i][2] for i in train_idxs}
        va_groups = {pairs[i][2] for i in val_idxs}
        te_groups = {pairs[i][2] for i in test_idxs}
        leak = (tr_groups & va_groups) | (tr_groups & te_groups) | (va_groups & te_groups)
        if leak:
            sys.exit(f"[error] Group leak in cv{k + 1}: {leak}")

        print(f" cv{k + 1:<2} | {len(train_idxs):>6} | {len(val_idxs):>4} | {len(test_idxs):>5}")

    print(f"\n[ok] Output: {out_root}")


if __name__ == "__main__":
    main()
