import argparse
import csv
import json
import math
import os
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.misc.boundary_head import BoundaryQualityHead


def _debug_report(hypothesis_id: str, location: str, msg: str, data: dict | None = None) -> None:
    # #region debug-point reporter
    payload = {
        "sessionId": "boundary-head-degradation",
        "runId": "pre-fix",
        "hypothesisId": hypothesis_id,
        "location": location,
        "msg": msg,
        "data": data or {},
    }
    env_path = PROJECT_ROOT.parent / ".dbg" / "boundary-head-degradation.env"
    url = "http://127.0.0.1:7777/event"
    session_id = "boundary-head-degradation"
    try:
        if env_path.exists():
            content = env_path.read_text(encoding="utf-8")
            for line in content.splitlines():
                if line.startswith("DEBUG_SERVER_URL="):
                    url = line.split("=", 1)[1].strip() or url
                elif line.startswith("DEBUG_SESSION_ID="):
                    session_id = line.split("=", 1)[1].strip() or session_id
        payload["sessionId"] = session_id
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=2).read()
    except Exception:
        pass
    # #endregion


class BoundaryPatchDataset(Dataset):
    """
    简单的 patch 数据集：
    - csv 中每一行记录一个 patch 文件路径和对应标签（0/1）
    - patch 文件为 npz，键名为 'patch'，形状 [C, H, W]
    """

    def __init__(self, csv_path: str):
        super().__init__()
        self.records = []
        base_dir = Path(csv_path).parent
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = int(row["label"])
                if label not in (0, 1):
                    continue
                patch_rel = row["patch_path"]
                patch_path = (base_dir / patch_rel).resolve()
                self.records.append((patch_path, label))
        if not self.records:
            raise RuntimeError(f"no valid labeled patches (label in {{0,1}}) found in {csv_path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        data = np.load(path)["patch"].astype(np.float32)
        x = torch.from_numpy(data)
        y = torch.tensor([float(label)], dtype=torch.float32)
        return x, y


def _safe_div(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_boundary_head(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    prob_thr: float,
):
    model.eval()
    running_loss = 0.0
    n_samples = 0
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logit = model(x)
            loss = criterion(logit, y)
            probs = torch.sigmoid(logit)
            bs = x.size(0)
            running_loss += loss.item() * bs
            n_samples += bs
            all_probs.append(probs.detach().cpu().numpy().reshape(-1))
            all_labels.append(y.detach().cpu().numpy().reshape(-1))

    if n_samples <= 0:
        return {
            "loss": 0.0,
            "samples": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
        }

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0).astype(np.int64)
    preds = (probs >= prob_thr).astype(np.int64)

    # #region debug-point B:val-prob-distribution
    neg_probs = probs[labels == 0]
    pos_probs = probs[labels == 1]
    _debug_report(
        "B",
        "train_boundary_head.py:evaluate_boundary_head",
        "[DEBUG] validation probability distribution",
        {
            "prob_thr": float(prob_thr),
            "samples": int(labels.size),
            "prob_min": float(np.min(probs)),
            "prob_mean": float(np.mean(probs)),
            "prob_max": float(np.max(probs)),
            "neg_prob_min": float(np.min(neg_probs)) if neg_probs.size else None,
            "neg_prob_mean": float(np.mean(neg_probs)) if neg_probs.size else None,
            "neg_prob_max": float(np.max(neg_probs)) if neg_probs.size else None,
            "pos_prob_min": float(np.min(pos_probs)) if pos_probs.size else None,
            "pos_prob_mean": float(np.mean(pos_probs)) if pos_probs.size else None,
            "pos_prob_max": float(np.max(pos_probs)) if pos_probs.size else None,
        },
    )
    # #endregion

    # #region debug-point C:threshold-scan
    scan = []
    for thr in (0.3, 0.5, 0.7, 0.9):
        thr_preds = (probs >= thr).astype(np.int64)
        thr_tp = int(np.sum((thr_preds == 1) & (labels == 1)))
        thr_fp = int(np.sum((thr_preds == 1) & (labels == 0)))
        thr_fn = int(np.sum((thr_preds == 0) & (labels == 1)))
        thr_precision = _safe_div(thr_tp, thr_tp + thr_fp)
        thr_recall = _safe_div(thr_tp, thr_tp + thr_fn)
        thr_f1 = _safe_div(2.0 * thr_precision * thr_recall, thr_precision + thr_recall)
        scan.append(
            {
                "thr": float(thr),
                "positive_rate": float(np.mean(thr_preds)),
                "precision": float(thr_precision),
                "recall": float(thr_recall),
                "f1": float(thr_f1),
            }
        )
    _debug_report(
        "C",
        "train_boundary_head.py:evaluate_boundary_head",
        "[DEBUG] validation threshold scan",
        {"prob_thr": float(prob_thr), "scan": scan},
    )
    # #endregion

    tp = int(np.sum((preds == 1) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    specificity = _safe_div(tn, tn + fp)
    balanced_accuracy = 0.5 * (recall + specificity)
    avg_loss = running_loss / max(1, n_samples)
    return {
        "loss": float(avg_loss),
        "samples": int(n_samples),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
    }


def train_boundary_head(
    train_csv: str,
    val_csv: str,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-4,
    device: str = "cuda",
    out_ckpt: str = "boundary_head_best.pth",
    prob_thr: float = 0.5,
    seed: int = 42,
    sampler_mode: str = "shuffle",
):
    _set_seed(seed)
    device = torch.device(device)
    train_dataset = BoundaryPatchDataset(train_csv)
    val_dataset = BoundaryPatchDataset(val_csv)

    labels = [label for _, label in train_dataset.records]
    count_0 = sum(1 for v in labels if v == 0)
    count_1 = sum(1 for v in labels if v == 1)
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    sampler_name = "shuffle"
    if sampler_mode == "weighted":
        weights = []
        for label in labels:
            if label == 0:
                weights.append(1.0 / max(1, count_0))
            else:
                weights.append(1.0 / max(1, count_1))
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=train_generator,
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
        sampler_name = "WeightedRandomSampler"
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=train_generator,
        )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    val_labels = [label for _, label in val_dataset.records]
    val_count_0 = sum(1 for v in val_labels if v == 0)
    val_count_1 = sum(1 for v in val_labels if v == 1)
    print(f"[train_data] labels: class0={count_0}, class1={count_1}, sampler={sampler_name}")
    print(f"[val_data] labels: class0={val_count_0}, class1={val_count_1}, sampler=sequential")
    # #region debug-point A:data-balance
    _debug_report(
        "A",
        "train_boundary_head.py:train_boundary_head",
        "[DEBUG] dataset balance and sampler setup",
        {
            "train_class0": int(count_0),
            "train_class1": int(count_1),
            "val_class0": int(val_count_0),
            "val_class1": int(val_count_1),
            "sampler": sampler_name,
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "lr": float(lr),
            "prob_thr": float(prob_thr),
            "seed": int(seed),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        },
    )
    # #endregion

    model = BoundaryQualityHead().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    out_path = Path(out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = out_path
    last_path = out_path.with_name(f"{out_path.stem}_last{out_path.suffix}")
    metrics_path = out_path.with_name(f"{out_path.stem}_metrics.json")
    best_val_f1 = -math.inf
    best_balanced_accuracy = -math.inf
    history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logit = model(x)
            loss = criterion(logit, y)
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            running_loss += loss.item() * bs
            n_samples += bs
        train_loss = running_loss / max(1, n_samples)
        val_metrics = evaluate_boundary_head(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            prob_thr=prob_thr,
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": val_metrics["loss"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_accuracy": val_metrics["accuracy"],
                "val_specificity": val_metrics["specificity"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            }
        )
        print(
            f"[epoch {epoch + 1}/{epochs}] "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, "
            f"val_f1={val_metrics['f1']:.4f}, "
            f"val_precision={val_metrics['precision']:.4f}, "
            f"val_recall={val_metrics['recall']:.4f}, "
            f"val_acc={val_metrics['accuracy']:.4f}, "
            f"val_bacc={val_metrics['balanced_accuracy']:.4f}"
        )
        # #region debug-point D:epoch-summary
        _debug_report(
            "D",
            "train_boundary_head.py:train_boundary_head",
            "[DEBUG] epoch summary",
            {
                "epoch": int(epoch + 1),
                "epochs": int(epochs),
                "train_loss": float(train_loss),
                "val_loss": float(val_metrics["loss"]),
                "val_precision": float(val_metrics["precision"]),
                "val_recall": float(val_metrics["recall"]),
                "val_f1": float(val_metrics["f1"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_specificity": float(val_metrics["specificity"]),
                "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                "best_val_f1_before_update": float(best_val_f1),
                "best_balanced_accuracy_before_update": float(best_balanced_accuracy),
            },
        )
        # #endregion
        torch.save(model.state_dict(), last_path)
        better_checkpoint = (
            val_metrics["balanced_accuracy"] > best_balanced_accuracy
            or (
                math.isclose(val_metrics["balanced_accuracy"], best_balanced_accuracy, rel_tol=0.0, abs_tol=1e-12)
                and val_metrics["f1"] > best_val_f1
            )
        )
        if better_checkpoint:
            best_val_f1 = val_metrics["f1"]
            best_balanced_accuracy = val_metrics["balanced_accuracy"]
            torch.save(model.state_dict(), best_path)
            print(
                f"[best] updated checkpoint at epoch {epoch + 1}: {best_path} "
                f"(bacc={best_balanced_accuracy:.4f}, f1={best_val_f1:.4f})"
            )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_csv": str(Path(train_csv).resolve()),
                "val_csv": str(Path(val_csv).resolve()),
                "prob_thr": prob_thr,
                "seed": seed,
                "best_val_f1": best_val_f1,
                "best_balanced_accuracy": best_balanced_accuracy,
                "history": history,
            },
            f,
            ensure_ascii=True,
            indent=2,
        )
    print(f"saved best boundary head checkpoint to {best_path}")
    print(f"saved last boundary head checkpoint to {last_path}")
    print(f"saved training metrics to {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description="使用 train/val patch 数据训练 BoundaryQualityHead，并按 val F1 保存最优权重。"
    )
    parser.add_argument("--train-csv", type=str, required=True, help="训练集 patches.csv，label 已人工修改为 0/1")
    parser.add_argument("--val-csv", type=str, required=True, help="验证集 patches.csv，label 已人工修改为 0/1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-ckpt", type=str, default="boundary_head_best.pth")
    parser.add_argument("--prob-thr", type=float, default=0.5, help="验证阶段把 sigmoid 概率转成 0/1 的阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，保证训练过程可复现")
    parser.add_argument(
        "--sampler-mode",
        type=str,
        default="shuffle",
        choices=["shuffle", "weighted"],
        help="训练集采样方式。训练集本身接近平衡时，推荐使用 shuffle。",
    )

    args = parser.parse_args()
    train_boundary_head(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        out_ckpt=args.out_ckpt,
        prob_thr=args.prob_thr,
        seed=args.seed,
        sampler_mode=args.sampler_mode,
    )


if __name__ == "__main__":
    main()
