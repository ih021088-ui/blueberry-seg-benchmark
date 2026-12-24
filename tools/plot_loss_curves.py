"""
Plot train / val / test loss convergence curves from TensorBoard event files.

Reads scalars logged by tools/train.py (train/loss, val/loss, test/loss, and
optionally val/mIoU, test/mIoU, val/fg_IoU, test/fg_IoU) and renders matplotlib
figures suitable for reports.

Usage examples:
    # Single experiment
    python tools/plot_loss_curves.py \
        --logdir output/upernet_pvtv2_b2_bcedice_cv1/logs \
        --out output/upernet_pvtv2_b2_bcedice_cv1/loss_curves.png

    # Compare multiple experiments (one figure per metric)
    python tools/plot_loss_curves.py \
        --logdir output/upernet_pvtv2_b2_bcedice_cv1/logs \
                 output/mask2former_pvtv2_b2_bcedice_cv1/logs \
        --labels UperNet Mask2Former \
        --out output/compare_loss.png \
        --compare
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


SCALAR_TAGS = {
    'train_loss': 'train/loss',
    'val_loss':   'val/loss',
    'test_loss':  'test/loss',
    'val_miou':   'val/mIoU',
    'test_miou':  'test/mIoU',
    'val_fg_iou': 'val/fg_IoU',
    'test_fg_iou': 'test/fg_IoU',
}


def load_scalars(logdir: Path) -> dict:
    """Return {key: ([steps], [values])} for tags present in the run."""
    ea = EventAccumulator(str(logdir), size_guidance={'scalars': 0})
    ea.Reload()
    available = set(ea.Tags().get('scalars', []))
    out = {}
    for key, tag in SCALAR_TAGS.items():
        if tag not in available:
            continue
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        vals = [e.value for e in events]
        out[key] = (steps, vals)
    return out


def plot_single(scalars: dict, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    for key, color, label in [
        ('train_loss', 'tab:blue',   'train'),
        ('val_loss',   'tab:orange', 'val'),
        ('test_loss',  'tab:green',  'test'),
    ]:
        if key in scalars:
            steps, vals = scalars[key]
            ax.plot(steps, vals, color=color, label=label, linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{title} — loss')
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    plotted = False
    for key, color, label in [
        ('val_fg_iou',  'tab:orange', 'val fg IoU'),
        ('test_fg_iou', 'tab:green',  'test fg IoU'),
        ('val_miou',    'tab:red',    'val mIoU'),
        ('test_miou',   'tab:purple', 'test mIoU'),
    ]:
        if key in scalars:
            steps, vals = scalars[key]
            ax.plot(steps, vals, color=color, label=label, linewidth=1.5)
            plotted = True
    ax.set_xlabel('Epoch')
    ax.set_ylabel('IoU')
    ax.set_title(f'{title} — IoU')
    ax.grid(True, alpha=0.3)
    if plotted:
        ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f'[plot] saved {out_path}')
    plt.close(fig)


def plot_compare(runs: list, out_path: Path) -> None:
    """runs: list of (label, scalars_dict)."""
    metrics = [
        ('train_loss', 'Train loss'),
        ('val_loss',   'Val loss'),
        ('test_loss',  'Test loss'),
        ('val_fg_iou', 'Val fg IoU'),
        ('test_fg_iou', 'Test fg IoU'),
    ]
    present = [(k, t) for k, t in metrics if any(k in s for _, s in runs)]
    n = len(present)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4 * rows), squeeze=False)

    for idx, (key, title) in enumerate(present):
        ax = axes[idx // cols][idx % cols]
        for label, scalars in runs:
            if key not in scalars:
                continue
            steps, vals = scalars[key]
            ax.plot(steps, vals, label=label, linewidth=1.5)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    for idx in range(len(present), rows * cols):
        axes[idx // cols][idx % cols].axis('off')

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f'[plot] saved {out_path}')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logdir', nargs='+', required=True,
                    help='One or more TensorBoard logdirs (output/<exp>/logs).')
    ap.add_argument('--labels', nargs='+', default=None,
                    help='Optional labels matching --logdir order.')
    ap.add_argument('--out', type=str, required=True,
                    help='Output figure path (.png/.pdf). For per-run mode without '
                         '--compare and multiple logdirs, this is a directory.')
    ap.add_argument('--compare', action='store_true',
                    help='Overlay all runs on the same figure (one subplot per metric).')
    ap.add_argument('--no-test', action='store_true',
                    help='Skip test/* curves even if present in the event files.')
    args = ap.parse_args()

    logdirs = [Path(p) for p in args.logdir]
    labels = args.labels or [p.parent.name for p in logdirs]
    if len(labels) != len(logdirs):
        raise SystemExit('--labels count must match --logdir count')

    runs = []
    for label, ld in zip(labels, logdirs):
        scalars = load_scalars(ld)
        if args.no_test:
            scalars = {k: v for k, v in scalars.items() if not k.startswith('test_')}
        if not scalars:
            print(f'[warn] no scalars found in {ld}')
        runs.append((label, scalars))

    out = Path(args.out)
    if args.compare:
        plot_compare(runs, out)
    else:
        if len(runs) == 1:
            plot_single(runs[0][1], runs[0][0], out)
        else:
            out.mkdir(parents=True, exist_ok=True)
            for label, scalars in runs:
                plot_single(scalars, label, out / f'{label}.png')


if __name__ == '__main__':
    main()
