from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task_b_boundary_refinement.scripts.refiner_model import (  # noqa: E402
    bce_dice_loss,
    build_refiner_model,
    compute_mask_iou_from_logits,
    default_base_channels_for_variant,
    resolve_refiner_variant,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RefinementPatchDataset(Dataset):
    def __init__(self, index_jsonl: Path):
        self.samples = []
        self.base_dir = index_jsonl.parent
        with index_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                npz_path = (self.base_dir / rec["npz_path"]).resolve()
                if npz_path.exists():
                    self.samples.append((npz_path, rec))
        if not self.samples:
            raise RuntimeError(f"no valid samples found in {index_jsonl}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        npz_path, rec = self.samples[idx]
        data = np.load(npz_path)
        x = torch.from_numpy(data["input_patch"].astype(np.float32))
        y = torch.from_numpy(data["gt_mask_patch"].astype(np.float32))
        return x, y, rec


def evaluate(model, loader, device) -> dict:
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_n = 0
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = bce_dice_loss(logits, y)
            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            total_iou += compute_mask_iou_from_logits(logits, y) * bs
            total_n += bs
    if total_n <= 0:
        return {"loss": 0.0, "iou": 0.0, "samples": 0}
    return {
        "loss": total_loss / total_n,
        "iou": total_iou / total_n,
        "samples": total_n,
    }


def train(
    train_index: Path,
    val_index: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
    model_variant: str,
    base_channels: int,
) -> None:
    _set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device_obj = torch.device(device)
    model_variant = resolve_refiner_variant(model_variant)
    base_channels = int(base_channels) if int(base_channels) > 0 else default_base_channels_for_variant(model_variant)

    train_ds = RefinementPatchDataset(train_index)
    val_ds = RefinementPatchDataset(val_index)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_refiner_model(model_variant=model_variant, in_channels=5, base_channels=base_channels).to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_iou = -1.0
    log_path = out_dir / "train_log.jsonl"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_iou = 0.0
        running_n = 0

        for x, y, _ in train_loader:
            x = x.to(device_obj)
            y = y.to(device_obj)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = bce_dice_loss(logits, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            running_iou += compute_mask_iou_from_logits(logits.detach(), y) * bs
            running_n += bs

        train_metrics = {
            "loss": running_loss / max(1, running_n),
            "iou": running_iou / max(1, running_n),
            "samples": running_n,
        }
        val_metrics = evaluate(model, val_loader, device_obj)

        payload = {
            "epoch": epoch,
            "model_variant": model_variant,
            "base_channels": base_channels,
            "train": train_metrics,
            "val": val_metrics,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

        latest_ckpt = out_dir / "refiner_latest.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "model_variant": model_variant,
                "base_channels": base_channels,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            },
            latest_ckpt,
        )
        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "model_variant": model_variant,
                    "base_channels": base_channels,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                },
                out_dir / "refiner_best.pth",
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ROI boundary refinement model.")
    parser.add_argument("--train-index", type=Path, required=True, help="Train dataset index.jsonl")
    parser.add_argument("--val-index", type=Path, required=True, help="Val dataset index.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Training output directory")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-variant", type=str, default="v1", help="Refiner model variant: v1, v2, or v3")
    parser.add_argument("--base-channels", type=int, default=0, help="Override base channels; 0 uses variant default")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(
        train_index=args.train_index,
        val_index=args.val_index,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        model_variant=args.model_variant,
        base_channels=args.base_channels,
    )


if __name__ == "__main__":
    main()
