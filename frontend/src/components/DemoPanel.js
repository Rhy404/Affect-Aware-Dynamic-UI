import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Camera, CircleDot, GripHorizontal, Hand, Radio, Wifi, WifiOff, X } from "lucide-react";
import { DIMENSION_LABELS, STATES, STATE_NAMES, TONE } from "../config";

function Bar({ label, value, threshold = 0.5 }) {
  const pct = Math.round((value ?? 0) * 100);
  const line = Math.round(threshold * 100);
  return (
    <div>
      <div className="mb-0.5 flex justify-between text-[11px] text-zinc-400">
        <span>{label}</span>
        <span className="tabular-nums">{value == null ? "–" : `${pct}%`}</span>
      </div>
      <div className="relative h-1.5 overflow-hidden rounded-full bg-shell-700">
        <div className={`h-full rounded-full transition-all duration-500 ${pct > line ? "bg-rose-400" : pct > line - 15 ? "bg-amber-400" : "bg-emerald-400"}`} style={{ width: `${pct}%` }} />
        <span className="absolute inset-y-0 w-px bg-zinc-400/60" style={{ left: `${line}%` }} title={`High threshold (${line}%)`} />
      </div>
    </div>
  );
}

const POS_KEY = "affect-ui.demoPanelOffset";

function loadOffset() {
  try {
    const v = JSON.parse(localStorage.getItem(POS_KEY));
    if (v && Number.isFinite(v.x) && Number.isFinite(v.y)) return v;
  } catch {
    /* storage unavailable */
  }
  return { x: 0, y: 0 };
}

/**
 * Drag the panel by its title bar. The offset is kept from its default corner
 * (bottom-left), clamped so the panel stays on screen, and remembered in this browser.
 * Double-click the title bar to put it back.
 */
function useDraggable() {
  const ref = useRef(null);
  const [offset, setOffset] = useState(loadOffset);
  const drag = useRef(null);

  const clamp = useCallback((x, y, start) => {
    const el = ref.current;
    if (!el) return { x, y };
    // where the panel would be without any offset
    const baseLeft = start.rect.left - start.offset.x;
    const baseTop = start.rect.top - start.offset.y;
    const minX = -baseLeft + 4;
    const maxX = window.innerWidth - baseLeft - start.rect.width - 4;
    const minY = -baseTop + 4;
    const maxY = window.innerHeight - baseTop - 40; // keep the title bar reachable
    return { x: Math.min(Math.max(x, minX), maxX), y: Math.min(Math.max(y, minY), maxY) };
  }, []);

  const onPointerDown = (e) => {
    if (e.button !== 0 || e.target.closest("button")) return;
    e.preventDefault();
    drag.current = { px: e.clientX, py: e.clientY, offset, rect: ref.current.getBoundingClientRect() };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e) => {
    const d = drag.current;
    if (!d) return;
    setOffset(clamp(d.offset.x + e.clientX - d.px, d.offset.y + e.clientY - d.py, d));
  };
  const onPointerUp = (e) => {
    if (!drag.current) return;
    drag.current = null;
    e.currentTarget.releasePointerCapture?.(e.pointerId);
  };
  const reset = () => setOffset({ x: 0, y: 0 });

  useEffect(() => {
    try {
      localStorage.setItem(POS_KEY, JSON.stringify(offset));
    } catch {
      /* storage unavailable */
    }
  }, [offset]);

  // If the window shrinks, pull the panel back on screen
  useEffect(() => {
    const onResize = () => {
      const el = ref.current;
      if (!el) return;
      setOffset((o) => clamp(o.x, o.y, { rect: el.getBoundingClientRect(), offset: o }));
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [clamp]);

  return {
    ref,
    style: { translate: `${offset.x}px ${offset.y}px` },
    handleProps: { onPointerDown, onPointerMove, onPointerUp, onPointerCancel: onPointerUp, onDoubleClick: reset },
  };
}

/**
 * The demo control panel (Plan section D):
 *  - Manual: override buttons for each state (Option B, the reliable backup)
 *  - Auto:   live webcam + mic sensing through the trained model (Option A)
 */
export default function DemoPanel({
  open, onClose, controlMode, onControlMode, cognitiveState, onManualState,
  backend, live, liveEnabled, onToggleLive, onRecalibrate, lastPrediction,
}) {
  const draggable = useDraggable();
  if (!open) return null;
  const { online, wsConnected, health } = backend;
  const probs = lastPrediction?.smoothed && Object.keys(lastPrediction.smoothed).length ? lastPrediction.smoothed : lastPrediction?.probabilities;

  return (
    <section
      ref={draggable.ref}
      style={draggable.style}
      aria-label="Adaptation control panel"
      className="absolute bottom-4 left-4 z-30 w-[300px] animate-toast-in rounded-xl border border-shell-700 bg-shell-900/95 p-4 text-sm shadow-2xl shadow-black/50 backdrop-blur"
    >
      <div
        {...draggable.handleProps}
        title="Drag to move · double-click to reset"
        className="-mx-2 -mt-2 mb-3 flex cursor-grab touch-none select-none items-center justify-between rounded-md px-2 pt-2 active:cursor-grabbing"
      >
        <h2 className="flex items-center gap-1.5 font-semibold">
          <GripHorizontal size={14} className="text-zinc-500" />
          Adaptation controls
        </h2>
        <button onClick={onClose} aria-label="Close controls" className="rounded p-1 text-zinc-400 hover:bg-shell-700 hover:text-white">
          <X size={14} />
        </button>
      </div>

      {/* Backend status */}
      <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md bg-shell-800 px-3 py-2 text-[11px] text-zinc-300">
        <span className="flex items-center gap-1.5">
          {online ? <Wifi size={12} className="text-emerald-400" /> : <WifiOff size={12} className="text-rose-400" />}
          Backend {online ? "online" : "offline"}
        </span>
        {online && (
          <span className={health?.mode === "model" ? "text-emerald-300" : "text-amber-300"}>
            {health?.mode === "model"
              ? `Trained model loaded${health?.input?.input_format === "compact" ? " (compact, video only)" : ""}`
              : "Mock model (no trained model yet)"}
          </span>
        )}
        {online && <span className="text-zinc-500">WS {wsConnected ? "live" : "reconnecting"}</span>}
      </div>

      {/* Mode switch */}
      <div className="mb-3 grid grid-cols-2 rounded-md bg-shell-800 p-0.5 text-xs" role="radiogroup" aria-label="Control mode">
        {[
          ["manual", "Manual", Hand],
          ["auto", "Auto (model)", Radio],
        ].map(([id, label, Icon]) => (
          <button
            key={id}
            role="radio"
            aria-checked={controlMode === id}
            onClick={() => onControlMode(id)}
            className={`flex items-center justify-center gap-1.5 rounded py-1.5 transition-colors ${controlMode === id ? "bg-brand-600 text-white" : "text-zinc-400 hover:text-zinc-100"}`}
          >
            <Icon size={13} /> {label}
          </button>
        ))}
      </div>

      {controlMode === "manual" ? (
        <div className="space-y-1.5">
          {STATE_NAMES.map((name) => {
            const s = STATES[name];
            const active = name === cognitiveState;
            return (
              <button
                key={name}
                onClick={() => onManualState(name)}
                className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left ring-1 transition-colors ${
                  active ? TONE[s.tone].btn : "ring-shell-700 text-zinc-300 hover:bg-shell-800"
                }`}
              >
                <kbd className="rounded bg-shell-700 px-1.5 text-[10px] text-zinc-300">{s.key}</kbd>
                <span className="flex-1">
                  <span className="block text-[13px] font-medium">{name}</span>
                  <span className="block text-[11px] opacity-70">{s.mode}</span>
                </span>
                {active && <CircleDot size={14} />}
              </button>
            );
          })}
          <p className="pt-1 text-[11px] text-zinc-500">Shortcuts: 1–4 change state · D toggles this panel</p>
        </div>
      ) : (
        <div className="space-y-3">
          <button
            onClick={onToggleLive}
            disabled={!online}
            className={`flex w-full items-center justify-center gap-2 rounded-md py-2 text-[13px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              liveEnabled ? "bg-rose-600 text-white hover:bg-rose-500" : "bg-brand-600 text-white hover:bg-brand-500"
            }`}
          >
            <Camera size={14} />
            {liveEnabled ? "Stop live sensing" : "Start live sensing (webcam + mic)"}
          </button>

          {live.status === "starting" && <p className="text-[11px] text-zinc-400">Requesting camera and microphone…</p>}
          {liveEnabled && lastPrediction?.calibration?.active && (
            <div className="rounded-md bg-brand-600/15 px-3 py-2 text-[11px] text-brand-200 ring-1 ring-brand-500/30">
              <p className="font-medium">Calibrating: keep a relaxed, neutral face</p>
              <div className="mt-1.5 flex gap-1">
                {Array.from({ length: lastPrediction.calibration.needed }, (_, i) => (
                  <span key={i} className={`h-1 flex-1 rounded-full ${i < lastPrediction.calibration.done ? "bg-brand-300" : "bg-shell-700"}`} />
                ))}
              </div>
            </div>
          )}
          {liveEnabled && lastPrediction?.calibration?.calibrated && !lastPrediction.calibration.active && (
            <div className="flex items-center justify-between text-[11px] text-zinc-400">
              <span>Calibrated to your resting face</span>
              <button onClick={onRecalibrate} className="rounded px-1.5 py-0.5 text-brand-300 hover:bg-shell-700 hover:text-brand-200">
                Recalibrate
              </button>
            </div>
          )}
          {live.error && (
            <p className="flex items-start gap-1.5 text-[11px] text-rose-300">
              <AlertTriangle size={12} className="mt-0.5 shrink-0" /> {live.error}
            </p>
          )}
          {health?.mode === "model" && health?.live_ready === false && (
            <p className="flex items-start gap-1.5 text-[11px] text-amber-300">
              <AlertTriangle size={12} className="mt-0.5 shrink-0" /> Backend can't find Member 1's preprocessing code, so live sensing can't feed the model. Set AFFECT_PREPROCESSING_DIR.
            </p>
          )}
          {health?.model_error && (
            <p className="flex items-start gap-1.5 text-[11px] text-rose-300">
              <AlertTriangle size={12} className="mt-0.5 shrink-0" /> Model file failed to load: {health.model_error}
            </p>
          )}

          <div className="space-y-2">
            {Object.entries(DIMENSION_LABELS).map(([dim, label]) => (
              <Bar key={dim} label={label} value={probs?.[dim]} threshold={health?.switch?.enter_high ?? 0.6} />
            ))}
          </div>
          <p className="text-[11px] text-zinc-500">
            {live.status === "running"
              ? `Sending ${live.framesPerWindow} frames over ${live.windowSeconds} s every 2.5 s${live.latencyMs != null ? ` · ${live.latencyMs} ms` : ""}${
                  live.lastResult?.skipped ? " · no face in frame, window skipped" : ""
                }`
              : "Auto mode also follows states pushed to POST /simulate."}
          </p>
        </div>
      )}
    </section>
  );
}
