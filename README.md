# Affect-Aware Dynamic UI

A Teams-style video-meeting interface that estimates a participant's **cognitive load** from face video (and audio, when available) and adapts the UI to it: **Normal**, **High Temporal Demand**, or **Focus Mode** (for example, collapsing the chat panel).

The load estimator is a multimodal model trained on the [AVCAffe](https://github.com/) dataset. It predicts three binary labels per clip:

| Output | Meaning |
|---|---|
| Mental Demand | High / Low |
| Effort | High / Low |
| Temporal Demand | High / Low |

A clip is labelled **High** when its NASA-TLX style score is at or above the threshold used by the shard generator (`10.5`). Missing labels are stored as `-1` and ignored during training.

## Team

| Member | Role |
|---|---|
| Siddharth | Dataset and preprocessing |
| Rhythima | Multimodal fusion model |
| Bharat | Baseline models and model comparison |
| Sanya | Teams-style UI, FastAPI backend, integration, repo |

## How it works

```
webcam / mic ──► preprocessing ──► fusion model ──► 3 High/Low scores ──► UI mode
                                   (video + audio)       (per-label thresholds)
```

1. **Preprocessing** turns each clip into a face-crop video tensor and, when available, a log-mel audio tensor.
2. **The fusion model** (`models/fusion_model.py`) runs a 3D-conv branch over the video and a 2D-conv branch over the audio, concatenates the two feature vectors, and outputs 3 logits.
3. **Per-label thresholds** (tuned on validation data) turn probabilities into High/Low.
4. **The backend** (`backend/`, FastAPI) receives live webcam frames from the browser every 2.5 s, crops the face, builds the same 8-frame 64×64 clip the model was trained on, and runs the model. It calibrates to each user's resting face, smooths the scores, and pushes the resulting state to the UI over a WebSocket.
5. **The frontend** (`frontend/`, React + Tailwind) applies an adaptation policy per state. A manual toggle works without the model and serves as the backup demo.

### Adaptation policy

| Predicted state | UI mode | Side panels | Top-bar controls | Notifications | Video layout |
|---|---|---|---|---|---|
| Normal Load | Normal | Shown, chat open | All | Shown | Gallery |
| High Temporal Demand | Quiet mode | Rail shown, chat collapsed | All | Held | Gallery |
| High Mental Demand | Focus mode | Hidden | Camera, Mic, Share, Leave | Held | Speaker spotlight |
| High Effort | Deep focus | Hidden | Camera, Mic, Share, Leave | Held | Active speaker only |

Held notifications are summarised when the load returns to Normal. The policy lives in one table, `frontend/src/config.js`.

### Model

`AffectAwareFusionModel` has four conv blocks per branch (Conv, BatchNorm, ReLU, pooling) and a small fusion head.

| Variant | Inputs | Parameters |
|---|---|---|
| With audio | video `(B,3,T,H,W)` + audio `(B,1,F,T)` | 423,235 |
| Video only | video `(B,3,T,H,W)` | 309,219 |

It works for any frame size and for `T >= 8` frames, and it builds the video-only variant automatically when the shards contain no audio.

The original placeholder had 2,627 parameters, and its loss stayed at about 0.69 (random guessing). It only learned each label's most common answer.

## Repository layout

```
backend/            FastAPI server, live-input preprocessing, the exported model
                    (multimodal_model.pt) and its settings (multimodal_model.json)
frontend/           React + Tailwind Teams-style UI
models/
  fusion_model.py       the fusion model
  train_multimodal.py   training, evaluation, threshold tuning, export
  train_robust.py       lighting-robust, class-balanced retraining (the model the demo uses)
  baseline_rf.py        Random Forest baseline
  baseline_video_mlp.py video MLP baseline
  export_baseline_results.py
preprocessing/      compact shard generator and AVCAffe preprocessing
src/preprocessing/  dataset readers, audio/video features, audits
scripts/            tensor export, fine-tuning and data download scripts
notebooks/          baseline training notebook
results_fusion/     saved checkpoint and tuned thresholds
reports/            result files
docs/               PREPROCESSING.md and other notes
```

> `preprocessing/` and `src/preprocessing/` contain overlapping code. `dev` keeps the `src/preprocessing/` versions for the three files that existed in both (`manifest.py`, `video_features.py`, `windows.py`).

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Use a GPU build of PyTorch for training. The scripts pick CUDA automatically when it is available.

## Running the demo

Two terminals, from the repo root:

```powershell
# 1. backend  (http://127.0.0.1:8000/health shows "mode": "model" when the model loaded)
uvicorn backend.app:app --reload --port 8000

# 2. frontend (http://localhost:3000)
cd frontend
npm install
npm run dev
```

In the **Adaptation controls** panel (drag it by its title bar; `D` hides it) choose **Auto (model)** and **Start live sensing**. Keep a relaxed, neutral face for about 10 s while it calibrates, then the bars show change from your own resting face. **Manual** mode (keys `1`-`4`) switches states without the model. Backend tests: `python -m pytest backend/tests -q`.

### Live settings (`backend/multimodal_model.json`)

Restart the backend after editing; each new live session recalibrates.

| Key | What it does |
|---|---|
| `input_format`, `uses_audio` | Input the model expects (`compact`: 8 frames, 64×64, video only) |
| `thresholds`, `apply_thresholds` | Tuned per-label cut-offs, shown as 50 %. Written by `train_robust.py`. With calibration on they cancel out |
| `calibration_windows` | Readings that form the resting baseline (default 4, about 10 s) |
| `calibration_rest_level` | What the resting face reads as (default 0.25) |
| `calibration_gain` | How strongly changes from the resting face are magnified (default 2) |
| `enter_high`, `exit_high` | Bar level that switches into a focus mode, and back to Normal |

Pipeline per reading: model → thresholds → personal calibration → smoothing (moving average) → enter/exit hysteresis → the target with the highest High score picks the UI mode. If the face detector loses the face for a few frames (tilted head, hand on face), the last face position from the past 10 s is reused instead of dropping the reading.

## Data

Training reads cached tensor shards: `shard_*.pt` files in a `train/` folder and a `val/` folder. Each shard is a dict with:

| Key | Shape | Notes |
|---|---|---|
| `video` | `(N,C,T,H,W)` (or `(N,T,C,H,W)`) | uint8 or float |
| `labels` | `(N,3)` | 1 = High, 0 = Low, -1 = missing |
| `audio` | `(N,1,F,T)` or `(N,F,T)` | optional |

The compact shards from `preprocessing/make_compact_shards.py` are video only: 8 frames at 64×64. The shards are not stored in git. Ask Siddharth where they are.

## Training

Run everything from the repo root.

**1. Test the pipeline on random data** (no shards needed). The numbers are meaningless, because the data is random:
```powershell
python models/train_multimodal.py --dummy
python models/train_multimodal.py --dummy --dummy-audio
```

**2. Sanity check on real data.** It trains on 64 clips for 50 epochs. The loss must fall clearly below its starting value (the script prints PASS or FAIL):
```powershell
python models/train_multimodal.py --train-dir "PATH\TO\train" --val-dir "PATH\TO\val" --sanity
```

**3. Full training:**
```powershell
python models/train_multimodal.py --train-dir "PATH\TO\train" --val-dir "PATH\TO\val" --epochs 15
```

**4. Export for the backend**, only after the model clearly beats the majority-class baseline:
```powershell
python models/train_multimodal.py --train-dir "PATH\TO\train" --val-dir "PATH\TO\val" --epochs 15 --export backend/multimodal_model.pt
```

What training does:
- Class weights (`pos_weight = Low / High`) are computed from the **training** labels, so the rarer class is not ignored.
- Missing labels (`-1`) are masked out of the loss.
- The High/Low threshold is tuned **per label** on the validation set, and the best epoch is chosen by validation macro-F1.
- The script prints a table comparing the model against a majority-class baseline, and saves `checkpoints/best_fusion.pt` and `thresholds.json`.

If memory runs out, add `--max-clips 3000`.

### Lighting-robust, class-balanced retraining (`models/train_robust.py`)

Testing the first exported model on a live webcam showed it mostly predicted "High" for darker faces: the same clip went from 2 % to 70 % P(High) just by darkening it. `train_robust.py` keeps the same architecture (309,219 parameters, video only) and changes the training:

- **Exposure normalisation inside the model:** each clip is standardised by its own mean and standard deviation, so overall brightness and contrast cannot change the prediction. Frames without a face are ignored.
- **Photometric augmentation:** random brightness, contrast, gamma and colour shifts, flips and small shifts.
- **Class balance:** about 71 % of training clips are High. Weighted random sampling (iterative proportional fitting across the three labels) makes every batch about 50/50 High/Low for each label.
- **Thresholds and model selection by balanced accuracy** on the held-out participants, not F1 of High (which rewards always saying High).
- A **brightness test** at the end (same validation clips at 50 %, 100 %, 150 % brightness, old vs new model) and export to `backend/multimodal_model.pt` + `.json` (the previous model is kept as `multimodal_model_previous.pt`).

```powershell
python models/train_robust.py --dummy                                    # 1-minute self-test
python models/train_robust.py --data D:\dev\data\shards_scaled --epochs 20  # folder with train/ and val/
```

Results are saved in `results_robust/results.json`.

## Results

| Model | Macro F1 (val) | Notes |
|---|---|---|
| Majority class | TODO | baseline to beat |
| Random Forest | TODO | `models/baseline_rf.py` |
| Video MLP | TODO | `models/baseline_video_mlp.py` |
| Fusion model | TODO | `models/train_multimodal.py` |

**Robust fusion model** (`models/train_robust.py`, `shards_scaled`: 3,908 train / 592 val clips, participant-disjoint):

| Label | Balanced accuracy (val) | Predicted High / truly High |
|---|---|---|
| Mental Demand | 0.743 | 52 % / 61 % |
| Effort | 0.797 | 60 % / 67 % |
| Temporal Demand | not measurable | the validation split has no High clips |

Brightness test (mean P(High), Mental Demand, same validation clips): earlier model 0.69 / 0.37 / 0.53 at 50 / 100 / 150 % brightness; robust model 0.29 / 0.28 / 0.30.

Even the dataset authors' 40-70M-parameter models reached only about 60-65% on these tasks, so the goal is to clearly beat the majority-class baseline, not to reach high accuracy. Thresholds are tuned on the validation set, so the reported numbers are slightly optimistic.

## Git workflow

```
feature/*  →  dev  →  main
```

- Work on a `feature/*` branch and open a pull request into `dev`.
- `main` holds only stable, demo-ready code.
- Do not commit `.pt` checkpoints or shards unless the team has agreed to. `backend/multimodal_model.pt` and `results_fusion/` are the agreed exceptions.

## Status and known issues

- `backend/multimodal_model.pt` is the robust model from `train_robust.py`, trained on `shards_scaled` (a subset of AVCAffe), not the full dataset.
- Temporal Demand cannot be evaluated on the current validation split (no High clips).
- Live webcam crops differ from the dataset's crops, which is why the UI calibrates to each user. The model's response to expressions is modest; `calibration_gain` magnifies it, along with noise.
- If the compact shards have no audio, the video-only variant is used.
- Input shapes must match between the backend and the model. Check them whenever the model changes.
- If trained-from-scratch results stay near the majority baseline, the fallback plan is frozen pretrained features (`r3d_18` or similar) plus classical classifiers.