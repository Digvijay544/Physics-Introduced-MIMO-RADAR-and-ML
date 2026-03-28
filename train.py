"""
train.py  (v3 — Multi-Label 3D RDA Edition)
────────────────────────────────────────────────────────────────────────────
Changes from v2
───────────────
1.  Switched from Softmax (1 winner) to Sigmoid (Independent probabilities).
2.  Switched loss function from CrossEntropyLoss to BCEWithLogitsLoss.
3.  Labels are now expected to be Multi-Hot float arrays (e.g. [1.0, 0.0, 1.0, 0.0]).
4.  Accuracy is now calculated element-wise across all classes.
5.  Removed Confusion Matrix plot (as standard CMs don't work for multi-label).
6.  Demo at the end now tests multi-target overlapping scenarios.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import classification_report

from config import CLASSES, NUM_CLASSES, RD_ROWS, RD_COLS
from data_generator import build_dataset
from model import get_model


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class RDMapDataset(Dataset):
    """
    PyTorch Dataset wrapping numpy RD map arrays.

    X       : (N, 16, 64, 512)  float32 (Full 3D MIMO data)
    y       : (N, 4)            float32 (Multi-hot labels for BCEWithLogitsLoss)
    augment : apply flips + noise + brightness jitter
    """
    def __init__(self, X, y, augment=False):
        self.X       = torch.from_numpy(X).float()
        self.y       = torch.from_numpy(y).float()
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]

        if self.augment:
            # Flip range axis (50 % chance)
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[-1])

            # Flip Doppler axis (50 % chance)
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[-2])

            # Brightness jitter
            scale = 0.75 + 0.5 * torch.rand(1)
            x = (x * scale).clamp(0, 1)

            # Additive Gaussian noise
            x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)

        return x, y


def make_loaders(X, y, val_frac=0.15, test_frac=0.15,
                 batch_size=32, num_workers=0, seed=42, use_cuda=False):
    N     = len(y)
    n_val = int(N * val_frac)
    n_tst = int(N * test_frac)
    n_trn = N - n_val - n_tst

    gen = torch.Generator().manual_seed(seed)
    trn_data, val_data, tst_data = random_split(
        RDMapDataset(X, y, augment=False),
        [n_trn, n_val, n_tst],
        generator=gen
    )

    trn_aug = RDMapDataset(
        X[list(trn_data.indices)],
        y[list(trn_data.indices)],
        augment=True
    )

    pin = use_cuda

    loaders = {
        "train": DataLoader(trn_aug,  batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=pin),
        "val":   DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin),
        "test":  DataLoader(tst_data, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin),
    }

    print(f"  Train: {len(trn_aug):4d}  |  Val: {len(val_data):4d}  |  Test: {len(tst_data):4d}")
    return loaders


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total_elements = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        total_loss += loss.item() * len(y_batch)
        
        # 🔥 MULTI-LABEL ACCURACY: Threshold sigmoid at 0.5
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == y_batch).sum().item() 
        total_elements += (len(y_batch) * NUM_CLASSES)
        
    return total_loss / (total_elements / NUM_CLASSES), correct / total_elements


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total_elements = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == y_batch).sum().item()
        total_elements += (len(y_batch) * NUM_CLASSES)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
        
    return total_loss / (total_elements / NUM_CLASSES), correct / total_elements, np.array(all_preds), np.array(all_labels)


def train(model, loaders, args, device):
    # 🔥 CHANGE: Binary Cross Entropy for Multi-Label
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_acc   = 0.0
    patience_count = 0
    history = {"train_loss": [], "val_loss": [], "train_acc":  [], "val_acc":  []}

    print(f"\n{'Epoch':>5}  {'Tr Loss':>8}  {'Tr Acc':>7}  "
          f"{'Va Loss':>8}  {'Va Acc':>7}  {'LR':>9}  {'Time':>6}  {'Pat':>4}")
    print("─" * 72)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        if args.model == "resnet" and epoch == args.warmup_epochs + 1:
            model.unfreeze_all()
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * 0.1
            print(f"  [Epoch {epoch}] Backbone unfrozen — fine-tuning LR={args.lr*0.1:.2e}")

        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        if va_acc > best_val_acc:
            best_val_acc   = va_acc
            patience_count = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_acc":     va_acc,
                "args":        vars(args),
            }, "best_model.pth")
            marker = " *"
        else:
            patience_count += 1
            marker = ""

        print(f"{epoch:5d}  {tr_loss:8.4f}  {tr_acc:6.1%}  "
              f"{va_loss:8.4f}  {va_acc:6.1%}  {lr_now:9.2e}  "
              f"{elapsed:5.1f}s  {patience_count:3d}{marker}")

        if patience_count >= args.patience:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break

    print(f"\nBest val accuracy: {best_val_acc:.2%}  (saved best_model.pth)\n")
    return history


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    ax1.plot(epochs, history["train_loss"], label="Train loss")
    ax1.plot(epochs, history["val_loss"],   label="Val loss", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    tr_arr = np.array(history["train_acc"]) * 100
    va_arr = np.array(history["val_acc"])   * 100
    ax2.plot(epochs, tr_arr, label="Train acc")
    ax2.plot(epochs, va_arr, label="Val acc", linestyle="--")
    ax2.fill_between(epochs, tr_arr, va_arr,
                     where=(tr_arr > va_arr), alpha=0.12,
                     color="red", label="Overfit gap")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Element-wise Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f%%"))
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120, bbox_inches="tight")
    print("Saved training_curves.png")
    plt.show()


def run_test_evaluation(model, loaders, device):
    ckpt = torch.load("best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded best checkpoint — epoch {ckpt['epoch']}  val acc={ckpt['val_acc']:.2%}\n")

    criterion = nn.BCEWithLogitsLoss()
    tst_loss, tst_acc, preds, labels = evaluate(model, loaders["test"], criterion, device)
    
    print(f"Test loss : {tst_loss:.4f}")
    print(f"Test acc  : {tst_acc:.2%}\n")
    
    # Sklearn's classification_report natively handles multi-hot arrays!
    print(classification_report(labels, preds, target_names=CLASSES, digits=3, zero_division=0))
    return preds, labels


# ─────────────────────────────────────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────────────────────────────────────

def predict_single(model, rd_map, device):
    model.eval()
    if rd_map.ndim == 3:
        rd_map = rd_map[np.newaxis, :, :, :]

    tensor = torch.from_numpy(rd_map.astype(np.float32)).to(device)
    with torch.no_grad():
        # 🔥 MULTI-LABEL: Use Sigmoid instead of Softmax
        probs = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()

    # ─── INDUSTRY UPGRADE: CLASS-SPECIFIC THRESHOLDS ───
    # We use a lower threshold for "Human" to increase sensitivity, 
    # as human reflections are often much fainter than vehicles.
    THRESHOLDS = {
        "Human": 0.35, 
        "Vehicle": 0.50, 
        "Drone": 0.50, 
        "Others": 0.50
    }

    # Use the dictionary to check each probability against its specific class threshold
    detected = [CLASSES[i] for i, p in enumerate(probs) if p > THRESHOLDS[CLASSES[i]]]
    
    if not detected:
        detected = ["None"]

    return detected, probs, dict(zip(CLASSES, probs.tolist()))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Multi-Label RD-map CNN classifier")
    p.add_argument("--model",         type=str,   default="cnn", choices=["cnn", "resnet"])
    p.add_argument("--n_per_class",   type=int,   default=500, help="Base multiplier for dataset size")
    p.add_argument("--epochs",        type=int,   default=60)
    p.add_argument("--batch_size",    type=int,   default=32)
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--warmup_epochs", type=int,   default=5)
    p.add_argument("--dropout",       type=float, default=0.5)
    p.add_argument("--patience",      type=int,   default=15)
    p.add_argument("--snr_min",       type=float, default=8.0)
    p.add_argument("--snr_max",       type=float, default=20.0)
    p.add_argument("--save_data",     type=str,   default=None)
    p.add_argument("--load_data",     type=str,   default=None)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--num_workers",   type=int,   default=0)
    return p.parse_args()


def main():
    args      = parse_args()
    use_cuda  = torch.cuda.is_available()
    device    = torch.device("cuda" if use_cuda else "cpu")
    print(f"\nDevice: {device}")
    torch.manual_seed(args.seed)

    # ── Data ──────────────────────────────────────────────────────────────────
    if args.load_data:
        path = Path(args.load_data)
        if not path.exists():
            print(f"\nERROR: --load_data file not found: {args.load_data}")
            sys.exit(1)
        print(f"Loading multi-label dataset from {args.load_data} ...")
        npz  = np.load(path)
        X, y = npz["X"], npz["y"]
    else:
        X, y = build_dataset(
            n_per_class=args.n_per_class,
            snr_range=(args.snr_min, args.snr_max),
            seed=args.seed
        )
        if args.save_data:
            np.savez_compressed(args.save_data, X=X, y=y)
            print(f"Dataset saved to {args.save_data}")

    print(f"Dataset: X={X.shape}  y={y.shape}")
    
    # Print occurrences per class
    counts = y.sum(axis=0)
    print("\nClass Occurrences in Dataset:")
    for i, c in enumerate(CLASSES):
        print(f"  {c:10s}: {int(counts[i])} scenes")
    print()

    loaders = make_loaders(X, y,
                           batch_size=args.batch_size,
                           num_workers=args.num_workers,
                           seed=args.seed,
                           use_cuda=use_cuda)

    # ── Model ─────────────────────────────────────────────────────────────────
    model    = get_model(args.model, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel : {args.model.upper()}  |  params: {n_params:,}  |  "
          f"dropout: {args.dropout}  |  patience: {args.patience}")

    if args.model == "resnet":
        model.freeze_backbone()

    # ── Train ─────────────────────────────────────────────────────────────────
    history = train(model, loaders, args, device)
    plot_training_curves(history)

    # ── Test ──────────────────────────────────────────────────────────────────
    print("=" * 65)
    print("TEST SET EVALUATION")
    print("=" * 65)
    run_test_evaluation(model, loaders, device)

    # ── Demo: test overlapping scenarios ───────────────────────────────────────
    print("\n── Demo: Classify Overlapping Targets ──")
    from data_generator import generate_multi_rd_map
    ckpt = torch.load("best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    scenarios = [
        # ── Singles (4) ──
        ["Human"], 
        ["Vehicle"], 
        ["Drone"], 
        ["Others"],

        # ── Pairs (6) ──
        ["Human", "Vehicle"], 
        ["Human", "Drone"], 
        ["Human", "Others"], 
        ["Vehicle", "Drone"], 
        ["Vehicle", "Others"], 
        ["Drone", "Others"],

        # ── Triples (4) ──
        ["Human", "Vehicle", "Drone"],
        ["Human", "Vehicle", "Others"],
        ["Human", "Drone", "Others"],
        ["Vehicle", "Drone", "Others"],

        # ── The Ultimate Chaos (1) ──
        ["Human", "Vehicle", "Drone", "Others"]
    ]

    for present_classes in scenarios:
        rd_demo, _ = generate_multi_rd_map(present_classes, snr_db=14, seed=123)
        detected, probs_arr, probs_dict = predict_single(model, rd_demo, device)
        
        true_str = " + ".join(present_classes)
        pred_str = " + ".join(detected)
        
        tick = "OK" if set(present_classes) == set(detected) else "WRONG"
        prob_str = "  ".join(f"{c[0]}:{p:.0%}" for c, p in probs_dict.items())
        
        print(f"  [{tick:5s}]  True: {true_str:25s} | Pred: {pred_str:25s}")
        print(f"           Probs: {prob_str}\n")


if __name__ == "__main__":
    main()