"""Retrain the fusion model so it stops using face brightness as a shortcut.

Problem found in testing: the current model mostly maps "darker face" -> "High load",
so on a live webcam it reacts to lighting, not to the person.

What this script changes (the model architecture stays the same as Bharat's
AffectAwareFusionModel, video only, ~309k parameters):

  1. Exposure normalisation inside the model: every clip is standardised by its own
     mean and standard deviation (computed over frames that contain a face), so overall
     brightness and contrast can no longer change the prediction. Frames where no face
     was found (black) are ignored instead of looking like "very dark".
  2. Photometric augmentation during training: random brightness, contrast, gamma and
     colour shifts, plus horizontal flips and small shifts, applied the same way to all
     frames of a clip.
  3. Class balance: about 70 % of the training clips are labelled High, so by default
     (--balance sampler) Low clips are drawn more often, making every batch roughly 50/50
     for each target. --balance weights uses pos_weight in the loss instead, --balance none
     trains on the raw mix. The best epoch is chosen on the validation subjects by balanced
     accuracy, and each decision threshold is the one with the best balanced accuracy
     (equal weight to recognising High and Low), not F1 of High, which favours saying High.
  4. A brightness test at the end: the same validation clips at 50 %, 100 % and 150 %
     brightness, for the old model and the new one (a table for the report).

Input: the compact shards from preprocessing/make_compact_shards.py
(folders train/ and val/ with shard_*.pt; video (N,3,8,64,64) uint8, labels (N,3)).

Run from the repo root:
  python models/train_robust.py --dummy                                   # 1-minute self-test
  python models/train_robust.py --data D:\\dev\\data\\shards_compact --epochs 10

It trains from random weights by default (in tests this learned faster than starting from
Bharat's weights, which were learned on un-normalised input); --init results_fusion/best_fusion.pt
starts from his weights instead. Either way the old model, if present in results_fusion/ or
backend/, is used for the before/after brightness table.
On success it writes backend/multimodal_model.pt + backend/multimodal_model.json
(the previous model is kept as backend/multimodal_model_previous.pt), so the backend
picks the new model up after a restart.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TARGETS = ["mental_demand", "effort", "temporal_demand"]
NAMES = ["Mental Demand", "Effort", "Temporal Demand"]

# ----------------------------------------------------------------------------- model

try:  # Bharat's class, unchanged, when his file is in the repo
    from models.fusion_model import AffectAwareFusionModel  # noqa: E402
except Exception:  # same architecture, so his saved weights still load into it
    def _b3(i, o):
        return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU())

    class AffectAwareFusionModel(nn.Module):
        def __init__(self, use_audio=False):
            super().__init__()
            self.use_audio = False
            self.video_net = nn.Sequential(
                _b3(3, 16), nn.MaxPool3d(2), _b3(16, 32), nn.MaxPool3d(2),
                _b3(32, 64), nn.MaxPool3d(2), _b3(64, 128), nn.AdaptiveAvgPool3d(1), nn.Flatten())
            self.fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 3))

        def forward(self, video, audio=None):
            return self.fc(self.video_net(video))


class ExposureNormalised(nn.Module):
    """Takes what the backend sends, (x/255 - 0.5)/0.5 with shape (B,3,T,H,W), and
    standardises each clip by its own statistics before the network sees it."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, video, audio):
        x = video * 0.5 + 0.5                                    # back to 0..1
        valid = (x.amax(dim=(1, 3, 4), keepdim=True) > 0.02).float()   # (B,1,T,1,1): frame has a face
        n = (valid.sum(dim=(2,), keepdim=True) * x.shape[3] * x.shape[4]).clamp(min=1.0)
        mean = (x * valid).sum(dim=(2, 3, 4), keepdim=True) / n        # per clip, per channel
        var = (((x - mean) ** 2) * valid).sum(dim=(2, 3, 4), keepdim=True) / n
        x = (x - mean) / (var.sqrt() + 1e-3) * valid             # missing frames -> 0 (the mean)
        return self.net(x, audio)


# ----------------------------------------------------------------------------- data

def load_split(folder: str, max_clips: int = 0):
    paths = sorted(glob.glob(os.path.join(folder, "shard_*.pt")))
    if not paths:
        raise FileNotFoundError(f"No shard_*.pt files in {folder}")
    vids, labs, n = [], [], 0
    for p in paths:
        s = torch.load(p, map_location="cpu", weights_only=False)
        v = torch.as_tensor(s["video"])
        if v.shape[1] not in (1, 3) and v.shape[2] in (1, 3):     # (N,T,C,H,W) -> (N,C,T,H,W)
            v = v.permute(0, 2, 1, 3, 4)
        if v.dtype != torch.uint8:                                 # float shards -> uint8 to save memory
            v = (v.float().clamp(0, 1) * 255).round().to(torch.uint8) if v.max() <= 1.0 else v.clamp(0, 255).to(torch.uint8)
        vids.append(v.contiguous())
        labs.append(torch.as_tensor(s["labels"]).long())
        n += len(labs[-1])
        if max_clips and n >= max_clips:
            break
    video, labels = torch.cat(vids), torch.cat(labs)
    if max_clips:
        video, labels = video[:max_clips], labels[:max_clips]
    return video, labels


def make_dummy(n: int, seed: int):
    """Random clips where the label depends on a pattern, NOT on brightness, and
    brightness is deliberately correlated with the label (the trap the old model fell into)."""
    g = torch.Generator().manual_seed(seed)
    labels = (torch.rand(n, 3, generator=g) < 0.5).long()
    video = torch.rand(n, 3, 8, 64, 64, generator=g) * 0.3 + 0.35
    video[:, :, :, 20:44, 20:44] += 0.25 * (labels[:, 0].float() * 2 - 1).view(-1, 1, 1, 1, 1) * \
        torch.linspace(-1, 1, 24).view(1, 1, 1, 1, 24)                    # real cue: a gradient
    video = video * (1.0 - 0.3 * labels[:, 0].float()).view(-1, 1, 1, 1, 1)  # shortcut: High = darker
    return (video.clamp(0, 1) * 255).to(torch.uint8), labels


class Clips(Dataset):
    def __init__(self, video, labels, augment: bool):
        self.video, self.labels, self.augment = video, labels, augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.video[i].float() / 255.0                          # (3,T,H,W) in 0..1
        if self.augment:
            x = photometric(x)
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            dy, dx = torch.randint(-4, 5, (2,)).tolist()          # small shift, same for all frames
            x = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
        return (x - 0.5) / 0.5, self.labels[i]                    # same scale the backend sends


def photometric(x):
    """Random exposure / contrast / gamma / colour change for one clip (all frames alike)."""
    gain = torch.empty(1).uniform_(0.35, 1.6)
    contrast = torch.empty(1).uniform_(0.6, 1.4)
    gamma = torch.empty(1).uniform_(0.6, 1.6)
    colour = torch.empty(3, 1, 1, 1).uniform_(0.85, 1.15)
    m = x.mean()
    x = ((x - m) * contrast + m) * gain * colour
    return x.clamp(1e-4, 1).pow(gamma)


# ----------------------------------------------------------------------------- training helpers

def pos_weights(labels):
    w = []
    for j, name in enumerate(NAMES):
        col = labels[:, j]
        hi, lo = int((col == 1).sum()), int((col == 0).sum())
        w.append(lo / hi if hi else 1.0)
        print(f"  {name:16s} High={hi:6d}  Low={lo:6d}  pos_weight={w[-1]:.2f}")
    return torch.tensor(w)


def masked_bce(logits, y, pw):
    mask = (y >= 0).float()
    loss = F.binary_cross_entropy_with_logits(logits, y.clamp(min=0).float(), pos_weight=pw, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(model, video_u8, batch=64, gain=1.0):
    model.eval()
    out = []
    for i in range(0, len(video_u8), batch):
        x = (video_u8[i:i + batch].float() / 255.0 * gain).clamp(0, 1)
        out.append(torch.sigmoid(model((x - 0.5) / 0.5, torch.zeros(len(x), 1, 80, 200))))
    return torch.cat(out).numpy()


def f1(y, p):
    tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def balanced_acc(y, p):
    r1 = ((p == 1) & (y == 1)).sum() / max(1, (y == 1).sum())
    r0 = ((p == 0) & (y == 0)).sum() / max(1, (y == 0).sum())
    return float((r1 + r0) / 2)


def balanced_sampler(labels, iters: int = 50):
    """One weight per clip so that, for every target, High and Low clips are drawn about
    equally often. Iterative proportional fitting ("raking"): repeatedly rescale the High
    and Low clips of each target so each gets half of the total weight."""
    lab = labels.numpy()
    w = np.ones(len(lab))
    for _ in range(iters):
        for j in range(lab.shape[1]):
            m = lab[:, j] >= 0
            hi, lo = m & (lab[:, j] == 1), m & (lab[:, j] == 0)
            if not hi.any() or not lo.any():
                continue
            total = w[m].sum()
            w[hi] *= 0.5 * total / w[hi].sum()
            w[lo] *= 0.5 * total / w[lo].sum()
        w = np.clip(w / w.mean(), 0.05, 20.0)  # no single clip dominates
    # what one epoch will look like
    for j, name in enumerate(NAMES):
        m = lab[:, j] >= 0
        if m.any():
            share = (w[m] * (lab[m, j] == 1)).sum() / w[m].sum()
            print(f"  {name:16s} share of High in sampled batches: {share:.0%} (raw {np.mean(lab[m, j] == 1):.0%})")
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(lab), replacement=True)


MIN_PER_CLASS = 10  # fewer validation clips than this in a class -> keep the neutral threshold 0.5


def evaluate(probs, labels, ths=None):
    """Tunes a threshold per target (best balanced accuracy) unless given; returns metrics."""
    labels = labels.numpy() if torch.is_tensor(labels) else labels
    res, used = [], []
    for j in range(3):
        m = labels[:, j] >= 0
        y, pr = labels[m, j], probs[m, j]
        if ths is None:
            if min((y == 1).sum(), (y == 0).sum()) < MIN_PER_CLASS:
                t = 0.5  # validation cannot tell us anything for this target
            else:
                grid = np.unique(np.quantile(pr, np.linspace(0.02, 0.98, 49)))
                t = max(grid, key=lambda t: balanced_acc(y, (pr >= t).astype(int)))
        else:
            t = ths[j]
        p = (pr >= t).astype(int)
        res.append(dict(thr=float(t), acc=float((p == y).mean()) if len(y) else 0.0,
                        pred_high=float(p.mean()) if len(y) else 0.0, true_high=float(y.mean()) if len(y) else 0.0,
                        bal_acc=balanced_acc(y, p), f1=f1(y, p), n=int(m.sum())))
        used.append(float(t))
    return res, used


def brightness_table(models: dict, video, labels):
    print("\nBrightness test on the validation clips: mean P(High) when the same clips are")
    print("darkened / brightened (a robust model gives about the same numbers in each column)")
    print(f"{'model':10s} {'gain':>5s}   " + "   ".join(f"{n:>15s}" for n in NAMES))
    rows = {}
    for name, model in models.items():
        for gain in (0.5, 1.0, 1.5):
            p = predict(model, video, gain=gain).mean(axis=0)
            rows[(name, gain)] = p.tolist()
            print(f"{name:10s} {gain:5.1f}   " + "   ".join(f"{v:15.3f}" for v in p))
    return rows


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder containing train/ and val/ shard folders")
    ap.add_argument("--train-dir")
    ap.add_argument("--val-dir")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default 3e-4 when fine-tuning, 1e-3 from scratch")
    ap.add_argument("--balance", choices=["sampler", "weights", "none"], default="sampler",
                    help="how to handle the High-heavy labels (default: balanced sampling)")
    ap.add_argument("--patience", type=int, default=4, help="stop after this many epochs without improvement")
    ap.add_argument("--max-clips", type=int, default=0, help="limit clips per split for a quick try")
    ap.add_argument("--init", default="", help="start from these weights, e.g. results_fusion/best_fusion.pt")
    ap.add_argument("--compare", default="", help="old model for the brightness table (default: "
                    "results_fusion/best_fusion.pt or backend/multimodal_model.pt if present)")
    ap.add_argument("--out-dir", default=str(ROOT / "results_robust"))
    ap.add_argument("--export-dir", default=str(ROOT / "backend"))
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--dummy", action="store_true", help="self-test on synthetic data")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    np.random.seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| torch threads:", torch.get_num_threads())

    if args.dummy:
        tr_v, tr_y = make_dummy(512, 0)
        va_v, va_y = make_dummy(256, 1)
        args.epochs, args.no_export = min(args.epochs, 6), True
    else:
        train_dir = args.train_dir or (args.data and os.path.join(args.data, "train"))
        val_dir = args.val_dir or (args.data and os.path.join(args.data, "val"))
        if not train_dir or not val_dir:
            ap.error("give --data (folder with train/ and val/) or --train-dir and --val-dir, or --dummy")
        print("loading", train_dir)
        tr_v, tr_y = load_split(train_dir, args.max_clips)
        print("loading", val_dir)
        va_v, va_y = load_split(val_dir, args.max_clips)
    print(f"train clips {len(tr_y)} | val clips {len(va_y)} | clip shape {tuple(tr_v.shape[1:])}")
    if tuple(tr_v.shape[1:3]) != (3, 8):
        print("WARNING: expected clips of 3 channels x 8 frames (compact shards)")

    print("train labels:")
    pw = pos_weights(tr_y).to(device)
    print("validation labels:")
    pos_weights(va_y)
    if args.balance != "weights":
        pw = torch.ones(3, device=device)
    sampler = None
    if args.balance == "sampler":
        print("balanced sampling:")
        sampler = balanced_sampler(tr_y)

    def load_weights(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        state = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        m = AffectAwareFusionModel(use_audio=False)
        m.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        return m.eval()

    net = AffectAwareFusionModel(use_audio=False)
    if args.init:
        net.load_state_dict(load_weights(args.init).state_dict())
        print("starting from", args.init)
    else:
        print("starting from random weights")
    lr = args.lr or (3e-4 if args.init else 1e-3)

    old = None  # the current model, exactly as the backend runs it, for the before/after table
    if not args.dummy:
        for cand in [args.compare, str(ROOT / "results_fusion" / "best_fusion.pt"),
                     str(Path(args.export_dir) / "multimodal_model.pt")]:
            if cand and os.path.isfile(cand):
                try:
                    old = torch.jit.load(cand, map_location="cpu").eval() if cand.endswith(".pt") and \
                        "multimodal_model" in cand else load_weights(cand)
                    print("old model for comparison:", cand)
                    break
                except Exception as exc:
                    print("could not load", cand, "for comparison:", exc)

    class Plain(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, v, a):
            return self.m(v, a)

    model = ExposureNormalised(net).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    loader = DataLoader(Clips(tr_v, tr_y, augment=True), batch_size=args.batch_size,
                        shuffle=sampler is None, sampler=sampler, num_workers=0)

    if old is not None:
        res, _ = evaluate(predict(Plain(old), va_v), va_y)
        print("old model on validation: " + " | ".join(
            f"{n} F1 {r['f1']:.3f} bal.acc {r['bal_acc']:.3f}" for n, r in zip(NAMES, res)))

    best, best_state, best_ths, stale = -1.0, None, [0.5] * 3, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = masked_bce(model(x, torch.zeros(len(x), 1, 80, 200, device=device)), y, pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, count = total + loss.item() * len(y), count + len(y)
        sched.step()
        model.cpu()
        res, ths = evaluate(predict(model, va_v), va_y)
        model.to(device)
        score = float(np.mean([r["bal_acc"] for r in res]))
        flag = ""
        if score > best:
            best, best_ths, stale, flag = score, ths, 0, "  <- best"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(f"epoch {epoch:2d}  loss {total / count:.4f}  val balanced acc {score:.3f}  "
              f"F1 {np.mean([r['f1'] for r in res]):.3f}  ({time.time() - t0:.0f}s){flag}")
        if stale >= args.patience:
            print("no improvement for", args.patience, "epochs - stopping")
            break

    model.load_state_dict(best_state)
    model.cpu().eval()
    probs = predict(model, va_v)
    res, _ = evaluate(probs, va_y, best_ths)
    print("\n================ NEW MODEL on validation subjects ================")
    for n, r in zip(NAMES, res):
        print(f"{n:16s} thr {r['thr']:.2f}  acc {r['acc']:.3f}  balanced acc {r['bal_acc']:.3f}  F1 {r['f1']:.3f}  "
              f"predicted High {r['pred_high']:.0%} (truly High {r['true_high']:.0%}, n={r['n']})")
    print("(balanced accuracy: 0.5 = guessing; thresholds tuned on validation, so slightly optimistic)")

    models = {"new": model}
    if old is not None:
        models = {"old": Plain(old), "new": model}
    table = brightness_table(models, va_v, va_y)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({"state_dict": {k.removeprefix("net."): v for k, v in model.state_dict().items()},
                "exposure_normalised": True, "use_audio": False, "thresholds": best_ths},
               os.path.join(args.out_dir, "best_robust.pt"))
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"validation": dict(zip(TARGETS, res)), "thresholds": dict(zip(TARGETS, best_ths)),
                   "brightness_test": {f"{k[0]} x{k[1]}": dict(zip(TARGETS, v)) for k, v in table.items()},
                   "train_clips": len(tr_y), "val_clips": len(va_y)}, f, indent=2)
    print("\nsaved", os.path.join(args.out_dir, "best_robust.pt"), "and results.json")

    if args.no_export:
        return
    export = Path(args.export_dir)
    target = export / "multimodal_model.pt"
    if target.exists():
        shutil.copy2(target, export / "multimodal_model_previous.pt")
        print("previous model kept as", export / "multimodal_model_previous.pt")
    torch.jit.trace(model, (torch.zeros(1, 3, 8, 64, 64), torch.zeros(1, 1, 80, 200))).save(str(target))
    cfg_path = export / "multimodal_model.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    weak = [n for n, r in zip(NAMES, res) if r["bal_acc"] < 0.53]
    if weak:
        print("NOTE: no better than guessing on validation for:", ", ".join(weak))
    safe = [min(max(t, 0.02), 0.98) for t in best_ths]  # avoid extreme shifts in the backend
    cfg.update({"input_format": "compact", "uses_audio": False,
                "thresholds": dict(zip(TARGETS, [round(t, 3) for t in safe])), "apply_thresholds": True})
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print("exported", target, "- restart the backend to use it")


if __name__ == "__main__":
    main()
