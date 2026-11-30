"""Loads the trained model, runs predictions, and smooths them into a UI state.

MODEL CONTRACT WITH MEMBER 2
----------------------------
The model takes Member 1's tensors and is called as  model(video, audio):

    video  (B, 3, 16, 112, 112)  float32   (ClipReader output, batched)
    audio  (B, 1, 80, 200)       float32

Preferred: export it as TorchScript, so the backend needs no copy of the class:

    model.eval()
    traced = torch.jit.trace(model, (torch.zeros(1, 3, 16, 112, 112), torch.zeros(1, 1, 80, 200)))
    traced.save("backend/multimodal_model.pt")

Also accepted (newer PyTorch, where TorchScript is deprecated):

    ep = torch.export.export(model, (torch.zeros(1, 3, 16, 112, 112), torch.zeros(1, 1, 80, 200)))
    torch.export.save(ep, "backend/multimodal_model.pt2")

Alternative: a plain state_dict saved as backend/multimodal_model_checkpoint.pth
plus the environment variable AFFECT_MODEL_CLASS="package.module:ClassName"
(the class must be constructible with no arguments).

Accepted outputs, in Member 1's label order (dataset.DEFAULT_TARGETS):
    (B, 3)      one logit per target (multi-label)  -> sigmoid
    (B, 3, 2)   two-class logits per target          -> softmax, class 1 = High
    (B, 2)      one target only (Mental Demand)      -> softmax, class 1 = High
    (B, 1)      one target only, single logit        -> sigmoid
    a tuple/list of 3 heads, each (B, 2) or (B, 1)

With no model file the server runs in MOCK mode so the UI can be demoed.

INPUT FORMAT (backend/multimodal_model.json, optional, next to the model file)
-----------------------------------------------------------------------------
Describes what the model was trained on, so live webcam data is prepared the same way:

    {"input_format": "full"}      Member 1's windows: video (3,16,112,112) + audio (1,80,200)
                                  (the default when the file is missing)
    {"input_format": "compact"}   compact shards (preprocessing/make_compact_shards.py):
                                  video (3,8,64,64) RGB face crops, x/255 then (x - 0.5) / 0.5,
                                  no audio (an all-zero audio tensor is passed and ignored)

Optional keys: "frames", "size", "uses_audio", "window_seconds" (how much time the frames of
one input should span; compact shards spread 8 frames over a whole ~6.7 s clip), and
"thresholds" + "apply_thresholds": true to shift P(High) so that each tuned threshold maps
to 0.5. The environment variable AFFECT_INPUT_FORMAT overrides "input_format".
"enter_high" / "exit_high" (default 0.5 / 0.4) set when the UI switches a target to High and back.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent
NORMAL = "Normal Load"

# Same order as Member 1's dataset.DEFAULT_TARGETS ("mental_demand_bin", "effort_bin", "temporal_demand_bin")
TARGET_ORDER = ("mental_demand", "effort", "temporal_demand")

STATE_FOR = {
    "mental_demand": "High Mental Demand",
    "effort": "High Effort",
    "temporal_demand": "High Temporal Demand",
}
ALL_STATES = [NORMAL, "High Temporal Demand", "High Mental Demand", "High Effort"]


def state_triggers_focus(state: str) -> bool:
    return state != NORMAL


# --------------------------------------------------------------------------- input format

FORMAT_DEFAULTS = {
    "full": {"frames": 16, "size": 112, "uses_audio": True, "window_seconds": 2.0},
    # AVCAffe: 108 h over 58,112 clips = about 6.7 s per clip; compact shards sample 8 frames across a clip
    "compact": {"frames": 8, "size": 64, "uses_audio": False, "window_seconds": 6.7},
}


def load_model_config(model_dir: Path | None = None) -> dict:
    model_dir = Path(model_dir or os.getenv("AFFECT_MODEL_DIR", BACKEND_DIR))
    raw = {}
    path = model_dir / "multimodal_model.json"
    if path.exists():
        try:
            raw = json.loads(path.read_text())
        except ValueError as exc:
            log.error("Ignoring %s: %s", path, exc)
    fmt = os.getenv("AFFECT_INPUT_FORMAT") or raw.get("input_format", "full")
    if fmt not in FORMAT_DEFAULTS:
        log.error("Unknown input_format %r - using 'full'", fmt)
        fmt = "full"
    cfg = {"input_format": fmt, **FORMAT_DEFAULTS[fmt]}
    for key in ("frames", "size", "window_seconds"):
        if key in raw:
            cfg[key] = type(cfg[key])(raw[key])
    if "uses_audio" in raw:
        cfg["uses_audio"] = bool(raw["uses_audio"])
    th = raw.get("thresholds")
    cfg["thresholds"] = {t: float(th[t]) for t in TARGET_ORDER if t in th} if isinstance(th, dict) else None
    cfg["apply_thresholds"] = bool(raw.get("apply_thresholds", False)) and bool(cfg["thresholds"])
    # When the UI switches: a target becomes High once its smoothed P(High) passes "enter_high",
    # and drops back only below "exit_high" (the gap stops the UI flickering).
    cfg["calibration_windows"] = max(1, int(raw.get("calibration_windows", Calibration.windows)))
    cfg["calibration_gain"] = min(max(float(raw.get("calibration_gain", Calibration.gain)), 0.5), 5.0)
    cfg["calibration_rest_level"] = min(max(float(raw.get("calibration_rest_level", Calibration.rest_level)), 0.01), 0.99)
    cfg["enter_high"] = float(raw.get("enter_high", StateSmoother.enter))
    cfg["exit_high"] = float(raw.get("exit_high", min(StateSmoother.exit, cfg["enter_high"])))
    if cfg["exit_high"] > cfg["enter_high"]:
        log.error("exit_high is above enter_high - using exit_high = enter_high")
        cfg["exit_high"] = cfg["enter_high"]
    return cfg


def apply_thresholds(probs: dict[str, float], thresholds: dict[str, float]) -> dict[str, float]:
    """Shift each P(High) so that its tuned threshold lands on 0.5 (same ranking, new midpoint)."""
    out = {}
    for t, p in probs.items():
        th = thresholds.get(t)
        if th is None:
            out[t] = p
            continue
        p_, th_ = min(max(p, 1e-6), 1 - 1e-6), min(max(th, 1e-6), 1 - 1e-6)
        z = math.log(p_ / (1 - p_)) - math.log(th_ / (1 - th_))
        out[t] = 1 / (1 + math.exp(-z))
    return out


# --------------------------------------------------------------------------- output decoding

def decode_output(out) -> dict[str, float]:
    """Turn the model's raw output into P(High) per target, for the first item in the batch."""
    import torch

    if isinstance(out, (tuple, list)):
        if len(out) != len(TARGET_ORDER):
            raise ValueError(f"Model returned {len(out)} heads; expected {len(TARGET_ORDER)} or a single tensor")
        return {t: decode_output(head)["mental_demand"] for t, head in zip(TARGET_ORDER, out)}

    out = out.detach().float()
    shape = tuple(out.shape)
    if out.dim() == 3 and shape[1:] == (3, 2):
        p = torch.softmax(out[0], dim=-1)[:, 1]
        return {t: float(p[i]) for i, t in enumerate(TARGET_ORDER)}
    if out.dim() == 2 and shape[1] == 3:
        p = torch.sigmoid(out[0])
        return {t: float(p[i]) for i, t in enumerate(TARGET_ORDER)}
    if out.dim() == 2 and shape[1] == 2:
        return {"mental_demand": float(torch.softmax(out[0], dim=-1)[1])}
    if out.dim() == 2 and shape[1] == 1 or out.dim() == 1:
        return {"mental_demand": float(torch.sigmoid(out.reshape(-1)[0]))}
    raise ValueError(f"Unsupported model output shape {shape}; see the contract in backend/inference.py")


# --------------------------------------------------------------------------- predictors

class ModelPredictor:
    source = "model"

    def __init__(self, model, path: Path):
        self.model = model
        self.path = path

    @property
    def dimensions(self) -> list[str]:
        return list(TARGET_ORDER)

    def describe(self) -> dict:
        return {"model_file": self.path.name}

    def predict(self, video: np.ndarray, audio: np.ndarray) -> dict[str, float]:
        import torch

        with torch.no_grad():
            out = self.model(torch.from_numpy(video), torch.from_numpy(audio))
        return decode_output(out)


class MockPredictor:
    """Stand-in until the trained model exists: a slow random walk per target,
    mostly low with occasional spikes, so the UI visibly reacts in Auto mode."""

    source = "mock"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.levels = {t: 0.2 for t in TARGET_ORDER}

    @property
    def dimensions(self) -> list[str]:
        return list(TARGET_ORDER)

    def describe(self) -> dict:
        return {"model_file": None}

    def predict(self, video=None, audio=None) -> dict[str, float]:
        for t, level in self.levels.items():
            drift = self.rng.gauss(0, 0.12) + (0.2 - level) * 0.15
            if self.rng.random() < 0.06:
                drift += 0.5
            self.levels[t] = min(1.0, max(0.0, level + drift))
        return dict(self.levels)


def _load_model(model_dir: Path):
    """Returns (model, path) or (None, None). Raises with a readable message on a bad file."""
    import torch

    def usable(path: Path) -> bool:
        if not path.exists():
            return False
        if path.stat().st_size == 0:  # e.g. an empty placeholder committed to git
            log.warning("Ignoring %s: the file is empty", path.name)
            return False
        return True

    exported = model_dir / "multimodal_model.pt2"  # torch.export format (newer PyTorch)
    if usable(exported):
        model = torch.export.load(str(exported)).module()
        return model, exported

    scripted = model_dir / "multimodal_model.pt"
    if usable(scripted):
        model = torch.jit.load(str(scripted), map_location="cpu")
        model.eval()
        return model, scripted

    state_file = model_dir / "multimodal_model_checkpoint.pth"
    if usable(state_file):
        target = os.getenv("AFFECT_MODEL_CLASS")
        if not target:
            raise RuntimeError(
                "Found multimodal_model_checkpoint.pth (a state_dict) but no model class. Either save the model "
                "as TorchScript (backend/multimodal_model.pt) or set AFFECT_MODEL_CLASS=package.module:ClassName"
            )
        module_name, class_name = target.split(":")
        model = getattr(importlib.import_module(module_name), class_name)()
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        if isinstance(state, dict):  # full training checkpoints wrap the weights
            for key in ("model_state_dict", "state_dict"):
                if isinstance(state.get(key), dict):
                    state = state[key]
                    break
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        model.eval()
        return model, state_file
    return None, None


def build_predictor(model_dir: Path | None = None, force_mock: bool = False):
    """Returns (predictor, load_error_or_None)."""
    model_dir = Path(model_dir or os.getenv("AFFECT_MODEL_DIR", BACKEND_DIR))
    if force_mock or os.getenv("AFFECT_FORCE_MOCK") == "1":
        return MockPredictor(), None
    try:
        model, path = _load_model(model_dir)
    except Exception as exc:
        log.error("Could not load the model: %s", exc)
        return MockPredictor(), f"{type(exc).__name__}: {exc}"
    if model is None:
        log.warning("No model in %s - running in MOCK mode", model_dir)
        return MockPredictor(), None
    log.info("Loaded model from %s", path)
    return ModelPredictor(model, path), None


# --------------------------------------------------------------------------- smoothing

@dataclass
class StateSmoother:
    """Stops the UI flickering on noisy predictions: an exponential moving average
    per target, plus hysteresis (enter High above `enter`, leave below `exit`)."""

    alpha: float = 0.5
    enter: float = 0.5
    exit: float = 0.4
    smoothed: dict[str, float] = field(default_factory=dict)
    high: dict[str, bool] = field(default_factory=dict)

    def update(self, probs: dict[str, float]) -> str:
        for t, p in probs.items():
            s = self.alpha * p + (1 - self.alpha) * self.smoothed.get(t, p)
            self.smoothed[t] = s
            self.high[t] = s >= self.exit if self.high.get(t, False) else s > self.enter
        active = [t for t, is_high in self.high.items() if is_high]
        if not active:
            return NORMAL
        return STATE_FOR[max(active, key=lambda t: self.smoothed[t])]

    def reset(self):
        self.smoothed.clear()
        self.high.clear()


# --------------------------------------------------------------------------- personal calibration

def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass
class Calibration:
    """Per-person baseline. The first `windows` predictions of a live session (the user
    keeps a relaxed, neutral face) are averaged in logit space; afterwards every
    prediction is shifted so that this resting face reads `rest_level` (e.g. 25 %).
    The model's ranking is unchanged; its zero point moves to this person, camera and
    room, and `gain` (> 1) magnifies changes away from that resting face."""

    windows: int = 4
    rest_level: float = 0.25
    gain: float = 2.0   # sensitivity: how strongly a change from the resting face shows on the bars
    active: bool = False
    samples: list = field(default_factory=list)
    offset: dict | None = None

    def start(self):
        self.active, self.samples, self.offset = True, [], None

    def clear(self):
        self.active, self.samples, self.offset = False, [], None

    def status(self) -> dict:
        return {"active": self.active, "done": len(self.samples), "needed": self.windows,
                "calibrated": self.offset is not None}

    def process(self, probs: dict[str, float]) -> dict[str, float] | None:
        """Returns calibrated probabilities, or None while the baseline is being collected."""
        if self.active:
            self.samples.append({t: _logit(p) for t, p in probs.items()})
            if len(self.samples) < self.windows:
                return None
            self.offset = {t: float(np.mean([s[t] for s in self.samples if t in s])) for t in probs}
            self.active = False
        if self.offset is None:
            return probs
        rest = _logit(self.rest_level)
        return {t: 1 / (1 + math.exp(-(self.gain * (_logit(p) - self.offset.get(t, 0.0)) + rest)))
                for t, p in probs.items()}


# --------------------------------------------------------------------------- engine

class InferenceEngine:
    def __init__(self, predictor, load_error: str | None = None, smoother: StateSmoother | None = None,
                 config: dict | None = None):
        self.predictor = predictor
        self.load_error = load_error
        self.smoother = smoother or StateSmoother()
        self.config = config or {"input_format": "full", **FORMAT_DEFAULTS["full"],
                                 "thresholds": None, "apply_thresholds": False}
        self.calibration = Calibration(windows=self.config.get("calibration_windows", Calibration.windows),
                                       rest_level=self.config.get("calibration_rest_level", Calibration.rest_level),
                                       gain=self.config.get("calibration_gain", Calibration.gain))

    @classmethod
    def from_env(cls) -> "InferenceEngine":
        config = load_model_config()
        smoother = StateSmoother(enter=config["enter_high"], exit=config["exit_high"])
        return cls(*build_predictor(), smoother=smoother, config=config)

    @property
    def compact(self) -> bool:
        return self.config["input_format"] == "compact"

    @property
    def mode(self) -> str:
        return self.predictor.source

    def run(self, video: np.ndarray | None, audio: np.ndarray | None) -> dict:
        if self.mode == "model":
            if video is None or audio is None:
                raise ValueError("The trained model needs both a video and an audio window")
            probs = self.predictor.predict(video, audio)
            if self.config.get("apply_thresholds"):
                probs = apply_thresholds(probs, self.config["thresholds"])
        else:
            probs = self.predictor.predict()
        calibrated = self.calibration.process(probs)
        if calibrated is None:  # still collecting the resting-face baseline: UI stays in Normal
            zero = {t: 0.0 for t in probs}
            return {"cognitive_state": NORMAL, "trigger_focus_mode": False, "source": self.mode,
                    "probabilities": zero, "smoothed": zero, "calibration": self.calibration.status(),
                    "note": "Calibrating: keep a relaxed, neutral face", "timestamp": time.time()}
        probs = calibrated
        state = self.smoother.update(probs)
        return {
            "calibration": self.calibration.status(),
            "cognitive_state": state,
            "trigger_focus_mode": state_triggers_focus(state),
            "source": self.mode,
            "probabilities": {t: round(p, 4) for t, p in probs.items()},
            "smoothed": {t: round(p, 4) for t, p in self.smoother.smoothed.items()},
            "timestamp": time.time(),
        }
