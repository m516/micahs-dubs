import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  Play, Pause, Square, Upload, Download, Trash2, Zap, Music, Crosshair,
  Magnet, Loader2, Plus, Volume2, Activity, Settings, RefreshCw,
  Link as LinkIcon, X
} from 'lucide-react';
import { localEmissionProvider, localTranscriber } from '../speech/speechProvider.js';
import {
  WAV2VEC2_VOCAB, forcedAlign, tokenizeTranscript, tokenSpansToWords,
  snapWordsToOnsets, runAutoAlign, syllableStartsInRange,
  handleAnchorsInRange,
} from '../ctc/alignment.js';
import {
  computeSnapTrack, detectTempo, toMono, SUMMARY_BIN, computeSummary,
  makeMetronome, beatTimesInRange, WAV_FORMATS, encodeWAVAtDepth, buildTimeMap,
  phaseVocodeMono, decodeMediaFile, encodeWebMOpus,
} from '../audio/dsp.js';

/* ============================================================================
   Micah's Dubs — sequencer-based audio retiming
   ----------------------------------------------------------------------------
   This file holds the React UI: the AudioRetimer component plus the canvas /
   panel components it composes. The non-UI logic lives in sibling modules:

     ../audio/dsp.js        FFT, phase vocoder, tempo + cadence detection,
                            decoding, encoding, stretch time-map (pure DSP)
     ../ctc/alignment.js    CTC forced alignment + syllabification (pure)
     ../speech/             wav2vec2 + whisper workers (model inference)

   Algorithms verified in a Node prototype; see .experiments/.
   Element styles are named, role-based CSS classes in src/index.css.
   ============================================================================ */

/* ============================================================================
   FORMATTING / IDs
   ============================================================================ */

function formatTime(s) {
  if (!isFinite(s)) return '—:—';
  const sign = s < 0 ? '-' : '';
  s = Math.abs(s);
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  const ms = Math.floor((s - Math.floor(s)) * 1000);
  return `${sign}${m}:${sec.toString().padStart(2, '0')}.${ms.toString().padStart(3, '0')}`;
}

let _idCounter = 0;
function newId(prefix) { return `${prefix}_${Date.now().toString(36)}_${(_idCounter++).toString(36)}`; }

/* ============================================================================
   SNAP TRACK INFRASTRUCTURE
   ----------------------------------------------------------------------------
   A SnapTrack is `{ method, events: [{t, c}], fSyl }`. Multiple tracks coexist:
   the metronome generates one (via metronomeAsSnapTrack), each source can
   contribute one (envelope_peaks / onsets), and the background can contribute
   one in target-time coordinates. nearestSnapEvent finds the closest event
   across a list of tracks; used during drags to attract user input to a bar.

   The maxDistSec argument prevents snapping when the cursor is nowhere near a
   bar. Callers usually pass `1 / (2 * fSyl)` (half a syllable period) — that's
   a data-driven threshold, not a fixed magic number.
   ============================================================================ */

// Available snap methods + display labels. Adding a method here updates the
// dropdown automatically; the dispatcher in computeSnapTrack handles routing.
const SNAP_METHODS = [
  { id: 'none',            label: 'None' },
  { id: 'envelope_peaks',  label: 'Envelope peaks' },
  { id: 'onsets',          label: 'Spectral onsets' },
  { id: 'theta',           label: 'Theta resonator' },
  { id: 'words',           label: 'Word labels' },
  { id: 'syllables',       label: 'Syllable labels' },
];

function nearestSnapEvent(t, tracks, maxDistSec = Infinity) {
  let best = null;
  for (const tr of tracks) {
    if (!tr || !tr.events || tr.events.length === 0) continue;
    let lo = 0, hi = tr.events.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tr.events[mid].t < t) lo = mid + 1; else hi = mid;
    }
    for (const idx of [lo - 1, lo]) {
      if (idx < 0 || idx >= tr.events.length) continue;
      const ev = tr.events[idx];
      const d = Math.abs(ev.t - t);
      if (d > maxDistSec) continue;
      if (!best || d < best.d) best = { d, t: ev.t, ev, track: tr };
    }
  }
  return best;
}


/* ---------------- LYRIC OVERLAYS ----------------
   Each source can carry a transcript (typed, or filled by Whisper) that gets
   distributed into word-positioned labels in source coordinates. The user
   drags labels to fine-tune; labels snap to bars during drag. Word positions
   can also feed the 'Word labels' snap method and the transcript time-handle
   modes (word / syllable starts) — see wordHandleMode. */

function tokenizeLyrics(text) {
  if (!text) return [];
  return text.split(/[\s/]+/).map(s => s.trim()).filter(Boolean);
}

// Linear resampling for the CTC path. wav2vec2-base expects 16 kHz mono; we
// resample any source rate to 16 kHz before handing emissions to forcedAlign.
// Linear interp is fine here — the CTC model frontend's own conv stack does
// the heavy filtering. Caller passes the desired output rate (16000 for
// wav2vec2-base, 22050 for some models).
function resampleLinear(input, srcRate, dstRate) {
  if (Math.abs(srcRate - dstRate) < 1e-6) return input;
  const ratio = dstRate / srcRate;
  const outLen = Math.floor(input.length * ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i / ratio;
    const i0 = Math.floor(srcIdx), i1 = Math.min(input.length - 1, i0 + 1);
    const frac = srcIdx - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

function distributeWords(text, startSec, endSec, snapEvents = []) {
  const words = tokenizeLyrics(text);
  if (words.length === 0) return [];
  const dur = endSec - startSec;
  if (dur <= 0) return words.map(w => ({ t: startSec, text: w }));
  if (snapEvents && snapEvents.length >= words.length) {
    return words.map((w, i) => ({ t: snapEvents[i].t, text: w }));
  }
  return words.map((w, i) => ({
    t: startSec + (i + 0.5) * dur / words.length,
    text: w,
  }));
}

function reconcileWords(newText, oldWords, startSec, endSec, snapEvents) {
  const tokens = tokenizeLyrics(newText);
  if (tokens.length === 0) return [];
  if (oldWords && tokens.length === oldWords.length) {
    return tokens.map((t, i) => ({ t: oldWords[i].t, text: t }));
  }
  return distributeWords(newText, startSec, endSec, snapEvents);
}

const CLIP_COLORS = [
  '#fbbf24', '#22d3ee', '#a78bfa', '#34d399', '#fb7185',
  '#f472b6', '#facc15', '#60a5fa', '#fb923c', '#4ade80',
];

const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
function clipNameFor(index) {
  if (index < 26) return ALPHABET[index];
  return ALPHABET[Math.floor(index / 26) - 1] + ALPHABET[index % 26];
}

// The transcript words whose start falls inside a clip's source range — the
// clip's "labeled text". Empty when the source has no words there.
function clipLabeledText(clip, sources) {
  const src = (sources || []).find(s => s.id === clip.sourceId);
  if (!src || !src.words || src.words.length === 0) return '';
  const inside = src.words
    .filter(w => typeof w.t === 'number' && w.t >= clip.sourceStart && w.t <= clip.sourceEnd)
    .map(w => (w.text || '').trim())
    .filter(Boolean);
  if (inside.length === 0) return '';
  const joined = inside.join(' ');
  return joined.length > 28 ? joined.slice(0, 27).trimEnd() + '…' : joined;
}

// A clip's default (non-custom) name: its labeled text if any, else the
// A/B/C… index name. A user-typed name (clip.userNamed) overrides this.
function defaultClipName(clip, sources) {
  return clipLabeledText(clip, sources) || clipNameFor(clip.nameIndex ?? 0);
}

/* ============================================================================
   INVERSE TIME MAP
   ----------------------------------------------------------------------------
   buildTimeMap returns t → s (target time → source time). To place a handle
   on an existing stretch curve at a known source time, we need the inverse:
   given s, find t such that map(t) = s. We bisect over [0, dt], which is
   valid as long as the map is monotonically increasing — which PCHIP through
   sorted-by-sourceTime handles guarantees in the common case, and which we
   treat as the only sensible configuration here (non-monotonic stretches
   are creative-but-degenerate). Cost: ~40 evaluations, each O(handles).
   ============================================================================ */

function invertTimeMap(map, target, tMin, tMax) {
  let lo = tMin, hi = tMax;
  // 40 iterations of bisection halve the interval each time: tMax/2^40 ≈ 1e-12
  // of the duration, which is well below audio-sample precision at any rate.
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi);
    if (map(mid) < target) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}


/* ============================================================================
   COMPONENT — small reusable section header
   ============================================================================ */

function Section({ title, icon: Icon, right, children, help }) {
  // Panel: a panel-title header + content, no card box (micahs-colors style).
  // Panels stacked in a pane are separated by the pane's `divide-y` hairlines.
  // `help`, when given, is the panel's hover tooltip (no dedicated ? icon —
  // hovering the panel surfaces it).
  return (
    <section className="p-3 space-y-1.5" title={help || undefined}>
      <div className="flex items-center justify-between gap-2">
        <h3 className="panel-title">
          {Icon && <Icon size={13} />}
          {title}
        </h3>
        {right && <div className="flex-shrink-0">{right}</div>}
      </div>
      {children}
    </section>
  );
}

function Btn({ children, onClick, disabled, active, danger, className = '', title }) {
  // The shared button shape lives in the `.btn` class (index.css); the
  // state-dependent colours (active / danger / default) stay inline.
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`btn ${
        active ? 'bg-neutral-200 text-neutral-950 border-neutral-300'
          : danger ? 'bg-neutral-800 text-neutral-200 border-neutral-600 hover:bg-neutral-700'
          : 'bg-neutral-900 text-neutral-300 border-neutral-700 hover:bg-neutral-800 hover:text-neutral-100'
      } ${disabled ? 'opacity-40 cursor-not-allowed' : ''} ${className}`}
    >
      {children}
    </button>
  );
}

// Centred modal dialog — the micahs-colors palette-popup treatment: dark
// backdrop, a bordered box, Esc / backdrop / X to close. Wider than the
// micahs-colors palette popup (max-w-3xl) since it holds a scrubber copy.
function Modal({ title, onClose, children }) {
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  return (
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center bg-neutral-950/80 p-6"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[85vh] overflow-y-auto overflow-x-hidden bg-neutral-900 border border-neutral-700 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-3 py-2 border-b border-neutral-800 sticky top-0 bg-neutral-900">
          <h3 className="panel-title">{title}</h3>
          <button
            onClick={onClose}
            className="p-1 transition-colors text-neutral-400 hover:text-neutral-100 hover:bg-neutral-800/50"
            title="Close (Esc)"
          >
            <X size={14} />
          </button>
        </div>
        <div className="p-3 space-y-3">{children}</div>
      </div>
    </div>
  );
}


/* ============================================================================
   useViewport — non-passive wheel listener + middle-mouse-drag-to-zoom
   ----------------------------------------------------------------------------
   React's onWheel is passive by default, so e.preventDefault() silently fails
   and the page scrolls while you try to zoom. Attaching the listener manually
   with passive:false fixes this. The hook also wires middle-mouse-button drag:
   press middle button anywhere in the viewport, drag horizontally to zoom in
   (right) / out (left), with the press-x position used as the zoom pivot.
   Both wheel-zoom and middle-drag-zoom share one update function.
   ============================================================================ */

function useViewport(wrapperRef, view, setView, durationLimit) {
  // We stash the latest `view`, `setView`, and `durationLimit` in a ref so the
  // event listeners read up-to-date values without re-running the effect every
  // render. This matters during middle-button drag: each setView() would
  // otherwise re-run the effect, remove the active mousemove listener, and
  // kill the drag mid-flight.
  const stateRef = useRef({ view, setView, durationLimit });
  stateRef.current = { view, setView, durationLimit };

  useEffect(() => {
    const el = wrapperRef.current;
    if (!el) return;

    const zoomAt = (clientX, factor) => {
      const { view, setView, durationLimit } = stateRef.current;
      const r = el.getBoundingClientRect();
      const x = clientX - r.left;
      const span = view.end - view.start;
      // durationLimit === Infinity means endless scroll (sequencer mode).
      // We still clamp the *minimum* span to avoid pathological zooms, but
      // the maximum is unconstrained, and there's no right-edge to bump into.
      const maxSpan = isFinite(durationLimit) ? durationLimit : Infinity;
      const newSpan = Math.max(0.01, Math.min(maxSpan, span * factor));
      let newStart = pivot(x, r, view, newSpan);
      let newEnd = newStart + newSpan;
      if (newStart < 0) { newEnd -= newStart; newStart = 0; }
      if (isFinite(durationLimit) && newEnd > durationLimit) {
        newStart -= (newEnd - durationLimit); newEnd = durationLimit;
      }
      newStart = Math.max(0, newStart);
      setView({ start: newStart, end: newEnd });
    };
    // Pivot point computation factored out for clarity.
    const pivot = (x, r, view, newSpan) => {
      const span = view.end - view.start;
      const p = view.start + (x / r.width) * span;
      return p - (x / r.width) * newSpan;
    };
    const panBy = (deltaPxX, widthPx) => {
      const { view, setView, durationLimit } = stateRef.current;
      const span = view.end - view.start;
      const delta = (deltaPxX / widthPx) * span;
      const newStart = Math.max(0, view.start + delta);
      const newEnd = newStart + span;
      // Endless scroll: only clamp the left edge at 0; let the right edge run.
      if (!isFinite(durationLimit)) {
        setView({ start: newStart, end: newEnd });
        return;
      }
      setView({
        start: Math.max(0, Math.min(durationLimit - span, view.start + delta)),
        end:   Math.max(span, Math.min(durationLimit, view.end + delta)),
      });
    };

    const onWheel = (e) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      if (e.shiftKey || e.ctrlKey || e.metaKey) {
        panBy(e.deltaY, r.width);
      } else {
        zoomAt(e.clientX, e.deltaY > 0 ? 1.2 : 1 / 1.2);
      }
    };

    // Middle-button drag-to-pan. We translate horizontal pixel motion into
    // a view shift (1 pixel = (view-span / wrapperWidth) seconds). Vertical
    // motion is ignored. midDrag is local to this effect and survives across
    // renders because the effect itself does not depend on `view`.
    let midDrag = null;
    const onMouseDown = (e) => {
      if (e.button !== 1) return;
      e.preventDefault();
      midDrag = { lastX: e.clientX };
      window.addEventListener('mousemove', onMouseMove);
      window.addEventListener('mouseup', onMouseUp);
    };
    const onMouseMove = (e) => {
      if (!midDrag) return;
      const dx = e.clientX - midDrag.lastX;
      if (dx === 0) return;
      // Pan opposite to drag (grab-and-pull feel): dragging right pulls
      // content right, which in viewport coords is a leftward shift.
      const r = el.getBoundingClientRect();
      panBy(-dx, r.width);
      midDrag.lastX = e.clientX;
    };
    const onMouseUp = (e) => {
      if (e.button !== 1) return;
      midDrag = null;
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    };
    const onAuxClick = (e) => { if (e.button === 1) e.preventDefault(); };

    el.addEventListener('wheel', onWheel, { passive: false });
    el.addEventListener('mousedown', onMouseDown);
    el.addEventListener('auxclick', onAuxClick);
    return () => {
      el.removeEventListener('wheel', onWheel);
      el.removeEventListener('mousedown', onMouseDown);
      el.removeEventListener('auxclick', onAuxClick);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    };
    // Note: deliberately empty dep array. The handlers read live values from
    // stateRef on each invocation, so the effect only attaches/detaches when
    // the wrapper element itself changes (i.e. mount/unmount).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
}


/* ============================================================================
   WAVEFORM CANVAS — draws min/max summary, current playhead, optional selection
   ============================================================================ */

function WaveformCanvas({
  summary, color, height, view, setView, durationLimit, playheadSec, durationSec,
  selectionStart, selectionEnd, clips, selectedClipId, onClipClick,
  onMouseDown, onMouseMove, onMouseUp, onMouseLeave,
  // edit-on-source props (optional). When focusedClip is provided, the canvas
  // grows draggable boundary handles. Handles live on the clip (sourceTimes);
  // dragging t_i in the source view updates clip.sourceTimes via
  // onTimeHandleSourceDrag, which affects every instance of the clip.
  focusedClip,
  onClipBoundaryDrag,
  onTimeHandleSourceDrag, onRemoveTimeHandleFromClip,
  onEditEnd,
  // Gesture-model callbacks (input pane): a plain click inside a clip adds a
  // t_i handle at the click point (onAddHandleToClip) and previews it;
  // shift+click duplicates the clip.
  onAddHandleToClip, onDuplicateClip, onPlayClip,
  // Cadence snap track: { method, events: [{t, c}], fSyl }. When provided,
  // event times render as vertical bars (alpha = c). Source-coordinate drags
  // (clip boundaries, t_i lines) snap to the nearest bar within 1/(2·f_syl)
  // of the cursor.
  snapTrack,
  // Lyric overlay: [{ t, text }] in source coordinates. Renders as draggable
  // labels above the waveform. onWordDrag(idx, newT) commits position changes.
  words, onWordDrag, onWordClick,
  // When true, a chasing-lines border animates around the scrubber to signal
  // background work (transcription / auto-alignment) is in progress.
  processing,
}) {
  const canvasRef = useRef(null);
  const wrapperRef = useRef(null);
  const [pxWidth, setPxWidth] = useState(800);

  // Non-passive wheel + middle-mouse drag-to-zoom. Only attach when we have a
  // setView (some canvases are static read-only views like the rendered output).
  useViewport(wrapperRef, view, setView || (() => {}), setView ? durationLimit : 1);

  useEffect(() => {
    if (!wrapperRef.current) return;
    const ro = new ResizeObserver(entries => {
      for (const e of entries) setPxWidth(Math.floor(e.contentRect.width));
    });
    ro.observe(wrapperRef.current);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !summary) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = pxWidth * dpr;
    c.height = height * dpr;
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, pxWidth, height);

    // Background bands for clips
    if (clips) {
      for (const clip of clips) {
        const x0 = ((clip.sourceStart - view.start) / (view.end - view.start)) * pxWidth;
        const x1 = ((clip.sourceEnd - view.start) / (view.end - view.start)) * pxWidth;
        if (x1 < 0 || x0 > pxWidth) continue;
        ctx.fillStyle = clip.id === selectedClipId ? `${clip.color}33` : `${clip.color}1a`;
        ctx.fillRect(Math.max(0, x0), 0, Math.min(pxWidth, x1) - Math.max(0, x0), height);
        // Clip label
        ctx.fillStyle = clip.color;
        ctx.font = '11px var(--font-mono)';
        ctx.fillText(clip.name, Math.max(2, x0 + 4), 12);
        // Boundary lines
        ctx.strokeStyle = clip.color;
        ctx.lineWidth = clip.id === selectedClipId ? 2 : 1;
        ctx.beginPath();
        if (x0 >= 0 && x0 <= pxWidth) { ctx.moveTo(x0, 0); ctx.lineTo(x0, height); }
        if (x1 >= 0 && x1 <= pxWidth) { ctx.moveTo(x1, 0); ctx.lineTo(x1, height); }
        ctx.stroke();
      }
    }

    // Waveform
    ctx.fillStyle = color;
    const samplesPerPx = (view.end - view.start) * summary.length / durationSec / pxWidth;
    const startBin = (view.start / durationSec) * (summary.length / SUMMARY_BIN);
    for (let x = 0; x < pxWidth; x++) {
      const b0 = Math.floor(startBin + x * (samplesPerPx / SUMMARY_BIN));
      const b1 = Math.floor(startBin + (x + 1) * (samplesPerPx / SUMMARY_BIN));
      let lo = Infinity, hi = -Infinity;
      const bMax = summary.mins.length;
      for (let b = Math.max(0, b0); b <= Math.min(bMax - 1, b1); b++) {
        if (summary.mins[b] < lo) lo = summary.mins[b];
        if (summary.maxs[b] > hi) hi = summary.maxs[b];
      }
      if (lo === Infinity) continue;
      const y0 = (1 - hi) * height / 2;
      const y1 = (1 - lo) * height / 2;
      ctx.fillRect(x, y0, 1, Math.max(1, y1 - y0));
    }

    // Selection (in-progress clip drag)
    if (selectionStart !== null && selectionEnd !== null) {
      const x0 = ((selectionStart - view.start) / (view.end - view.start)) * pxWidth;
      const x1 = ((selectionEnd - view.start) / (view.end - view.start)) * pxWidth;
      ctx.fillStyle = '#fde68a33';
      ctx.fillRect(Math.min(x0, x1), 0, Math.abs(x1 - x0), height);
      ctx.strokeStyle = '#fde68a';
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.min(x0, x1), 0, Math.abs(x1 - x0), height);
    }

    // Snap bars: vertical lines at each event time. Alpha = confidence.
    // Drawn under the playhead but over the waveform; readable against the
    // dark backdrop without being visually dominant.
    if (snapTrack && snapTrack.events && snapTrack.events.length > 0) {
      const trackColor = '#fbbf24';   // amber — picks up the metronome family
      ctx.strokeStyle = trackColor;
      ctx.lineWidth = 1;
      for (const ev of snapTrack.events) {
        const x = ((ev.t - view.start) / (view.end - view.start)) * pxWidth;
        if (x < 0 || x > pxWidth) continue;
        ctx.globalAlpha = Math.max(0.15, Math.min(1, ev.c));
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Playhead
    if (playheadSec !== null && playheadSec !== undefined) {
      const x = ((playheadSec - view.start) / (view.end - view.start)) * pxWidth;
      if (x >= 0 && x <= pxWidth) {
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
    }
  }, [summary, color, height, view, playheadSec, durationSec, selectionStart, selectionEnd, clips, selectedClipId, pxWidth, snapTrack]);

  // Click hit-test for clips when not in a drag.
  const handleClick = (e) => {
    if (!onClipClick || !clips) return;

    // Shift+click and plain click are both handled at the clip-body level
    // (mousedown/mouseup, robust to mouse jitter). The wrapper's plain click
    // only fires for clicks OUTSIDE any clip — typically a "deselect" gesture.
    if (e.shiftKey) return;

    // Plain click: filter out overlay children. The time-handle knobs and
    // clip-body divs stopPropagation themselves; this is the belt-and-braces
    // guard for clicks that come from the wrapper itself or the canvas.
    if (e.target !== e.currentTarget && e.target.tagName !== 'CANVAS') return;

    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    const t = view.start + (x / r.width) * (view.end - view.start);
    for (const c of clips) {
      if (t >= c.sourceStart && t <= c.sourceEnd) {
        onClipClick(c.id);
        return;
      }
    }
    onClipClick(null);
  };

  // Time-to-pixel for overlay placement.
  const pxAtTime = (t) => ((t - view.start) / (view.end - view.start)) * pxWidth;
  const span = view.end - view.start;

  // Generic 1D drag wiring for handle DOM elements. Each handle owns its
  // own drag (mousedown on handle → window mousemove/mouseup) so we don't have
  // to thread state through the parent. The wrapper's onMouseDown is suppressed
  // by stopPropagation, so dragging a handle never starts a new clip selection.
  const startHandleDrag = (e, onMove, onEnd) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const startX = e.clientX, startY = e.clientY;
    const move = (ev) => onMove(ev.clientX - startX, ev.clientY - startY);
    const up = () => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', up);
      onEnd && onEnd();
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
  };

  // Clip-body click-vs-drag tracking. mousedown on a clip remembers the
  // intent; mouseup commits it to plain-click semantics IF nothing else
  // (HTML5 drag, sub-component) consumed the gesture. HTML5 dragstart
  // clears the ref so a drag-to-sequencer doesn't also fire an add-handle.
  // Window-level mouseup clears the ref if the user releases off the wrapper.
  const clipPressRef = useRef(null);
  useEffect(() => {
    const clear = () => { clipPressRef.current = null; };
    window.addEventListener('mouseup', clear);
    return () => window.removeEventListener('mouseup', clear);
  }, []);

  return (
    <div
      ref={wrapperRef}
      className="relative w-full bg-neutral-950 border border-neutral-800 overflow-hidden"
      style={{ height }}
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onMouseUp={onMouseUp}
      onMouseLeave={onMouseLeave}
      onClick={handleClick}
    >
      <canvas ref={canvasRef} style={{ width: '100%', height: '100%' }} />

      {/* Chasing-lines border while transcription / alignment runs. */}
      {processing && (
        <div className="scrubber-processing absolute inset-0 pointer-events-none" style={{ zIndex: 20 }} />
      )}

      {/* clip-body overlays — transparent divs over each visible clip.
          New gesture model: plain mousedown remembers "potential click"
          intent; mouseup commits it (plain → add handle to this clip's
          instances; shift → duplicate clip). HTML5 dragstart clears the
          intent so a drag-to-sequencer doesn't ALSO fire an add-handle. */}
      {clips && clips.map(clip => {
        const xA = pxAtTime(clip.sourceStart);
        const xB = pxAtTime(clip.sourceEnd);
        if (xB < 0 || xA > pxWidth) return null;
        const left = Math.max(0, xA);
        const right = Math.min(pxWidth, xB);
        return (
          <div
            key={`clipbody-${clip.id}`}
            draggable
            onDragStart={(e) => {
              // HTML5 drag starting — clear click-intent so the upcoming
              // mouseup (which won't actually fire on the clip-body but
              // will on the window) doesn't trigger add-handle.
              clipPressRef.current = null;
              e.stopPropagation();
              e.dataTransfer.setData('text/clip-id', clip.id);
              e.dataTransfer.effectAllowed = 'copy';
            }}
            onMouseDown={(e) => {
              if (e.button !== 0) return;
              // Always stop propagation so the wrapper's drag-create-clip
              // never fires from inside an existing clip.
              e.stopPropagation();
              // Record click intent — committed in onMouseUp below if no drag
              // intervenes. We don't decide between plain/shift here because
              // the user might press or release shift between down and up;
              // the commit reads e.shiftKey at mouseup.
              clipPressRef.current = { clipId: clip.id };
            }}
            onMouseUp={(e) => {
              const ref = clipPressRef.current;
              if (!ref || ref.clipId !== clip.id) return;
              clipPressRef.current = null;

              if (e.shiftKey) {
                // Shift+click → duplicate the clip
                if (onDuplicateClip) onDuplicateClip(clip.id);
                return;
              }
              // Plain click on an UNFOCUSED clip just focuses + previews it.
              // Once it's the focused clip, a click also drops a t_i handle at
              // the click point — so a stray click on another clip can't add a
              // handle, but deliberate clicks on the active clip do.
              const alreadyFocused = clip.id === selectedClipId;
              if (onClipClick) onClipClick(clip.id);
              if (alreadyFocused) {
                const wr = wrapperRef.current && wrapperRef.current.getBoundingClientRect();
                if (wr && onAddHandleToClip) {
                  const t = view.start + ((e.clientX - wr.left) / pxWidth) * span;
                  onAddHandleToClip(clip.id, t);
                }
              }
              if (onPlayClip) onPlayClip(clip.id);
            }}
            className="absolute top-0 bottom-0 cursor-pointer"
            style={{ left, width: right - left, zIndex: 3 }}
            title={`${clip.name} · click to focus · click again to add a t_i handle · shift+click to duplicate · drag out to add to sequencer`}
          />
        );
      })}

      {/* clip start/end boundary handles */}
      {focusedClip && onClipBoundaryDrag && (() => {
        const xS = pxAtTime(focusedClip.sourceStart);
        const xE = pxAtTime(focusedClip.sourceEnd);
        // Snap-to-nearest-bar helper. The threshold is 1/(2 f_syl) — half a
        // syllable period at the recording's measured cadence. If no event
        // is within that distance, the cursor position is used as-is. This
        // makes snap proportional to the recording instead of a fixed ms.
        const snapToBar = (t) => {
          if (!snapTrack || !snapTrack.fSyl) return t;
          const maxDist = 1 / (2 * snapTrack.fSyl);
          const hit = nearestSnapEvent(t, [snapTrack], maxDist);
          return hit ? hit.t : t;
        };
        const onDragStart = (which) => (e) => {
          const origS = focusedClip.sourceStart, origE = focusedClip.sourceEnd;
          startHandleDrag(e, (dx) => {
            const newT0 = view.start + ((which === 'start' ? xS : xE) + dx) / pxWidth * span;
            const newT  = snapToBar(newT0);
            if (which === 'start') onClipBoundaryDrag(focusedClip.id, 'start', Math.min(newT, origE - 0.01));
            else                    onClipBoundaryDrag(focusedClip.id, 'end',   Math.max(newT, origS + 0.01));
          }, onEditEnd);
        };
        return (
          <>
            {xS >= 0 && xS <= pxWidth && (
              <div
                onMouseDown={onDragStart('start')}
                className="absolute top-0 bottom-0 cursor-ew-resize"
                style={{ left: xS - 4, width: 8, zIndex: 5 }}
                title="Drag to move clip start"
              >
                <div className="absolute top-0 left-1/2 -translate-x-1/2 w-2 h-3" style={{ background: focusedClip.color }} />
                <div className="absolute inset-y-0 left-1/2 -translate-x-1/2 w-0.5" style={{ background: focusedClip.color }} />
              </div>
            )}
            {xE >= 0 && xE <= pxWidth && (
              <div
                onMouseDown={onDragStart('end')}
                className="absolute top-0 bottom-0 cursor-ew-resize"
                style={{ left: xE - 4, width: 8, zIndex: 5 }}
                title="Drag to move clip end"
              >
                <div className="absolute top-0 left-1/2 -translate-x-1/2 w-2 h-3" style={{ background: focusedClip.color }} />
                <div className="absolute inset-y-0 left-1/2 -translate-x-1/2 w-0.5" style={{ background: focusedClip.color }} />
              </div>
            )}
          </>
        );
      })()}

      {/* Time-handle SOURCE lines for the editable instance's stretch profile.
          Each handle is rendered here as a vertical line at clip.sourceTimes[k],
          with a knob at the top labelled by its position in the sorted source
          times. Dragging updates clip.sourceTimes — and so affects every
          instance of this clip in the sequencer. The matching lines in each
          instance's block (drawn by InstanceBlock) reflect targetTimes which
          are per-instance.

          With the clip-level handle model, focusedClip is the source of truth;
          editableInstance is no longer required for adding/showing handles —
          handles exist independent of whether any instance exists yet. */}
      {focusedClip && (focusedClip.sourceTimes || []).length > 0 && (() => {
        const sourceTimes = focusedClip.sourceTimes || [];
        // Build an array of {value, originalIdx} sorted ascending. The render
        // label is the sorted position (1, 2, 3 from earliest to latest).
        // Drags update clip.sourceTimes[originalIdx] — i.e., the index in the
        // canonical array, not the visual ordering.
        return sourceTimes.map((s, idx) => {
          const x = pxAtTime(s);
          if (x < -10 || x > pxWidth + 10) return null;
          // Sorted position for labeling (1-based)
          const sortedPos = sourceTimes.filter(v => v < s).length + 1;
          const onDown = (e) => {
            const origSrc = s;
            startHandleDrag(e, (dx) => {
              const newSrc0 = origSrc + (dx / pxWidth) * span;
              // Snap to nearest snap-track bar within half-period of f_syl.
              let newSrc = newSrc0;
              if (snapTrack && snapTrack.fSyl) {
                const hit = nearestSnapEvent(newSrc0, [snapTrack], 1 / (2 * snapTrack.fSyl));
                if (hit) newSrc = hit.t;
              }
              const clamped = Math.max(focusedClip.sourceStart, Math.min(focusedClip.sourceEnd, newSrc));
              if (onTimeHandleSourceDrag) onTimeHandleSourceDrag(focusedClip.id, idx, clamped);
            }, () => {
              if (onEditEnd) onEditEnd({ fromSourceTime: (focusedClip.sourceTimes || [])[idx] });
            });
          };
          const onDbl = (e) => {
            e.stopPropagation();
            if (onRemoveTimeHandleFromClip) onRemoveTimeHandleFromClip(focusedClip.id, idx);
            if (onEditEnd) onEditEnd();
          };
          // Auto (lyric-generated) handles render gray; hand-placed ones take
          // the clip colour. Both stay draggable.
          const isAuto = (focusedClip.handleOrigins || [])[idx] === 'auto';
          const color = isAuto ? '#737373' : focusedClip.color;
          return (
            <div
              key={`tih-${idx}`}
              className="absolute top-0 bottom-0 pointer-events-none"
              style={{ left: x - 0.5, width: 1, background: color, opacity: 0.85, zIndex: 6 }}
            >
              <div
                onMouseDown={onDown}
                onClick={(e) => e.stopPropagation()}
                onDoubleClick={onDbl}
                className="absolute -left-2.5 w-5 h-5 cursor-ew-resize pointer-events-auto flex items-center justify-center text-[10px] font-mono font-bold"
                style={{
                  top: -1,
                  background: color,
                  color: '#18181b',
                  border: '1px solid #fafafa',
                  boxShadow: '0 0 0 1px rgba(0,0,0,0.5)',
                }}
                title={`handle ${sortedPos} · t_i = ${s.toFixed(3)} s · drag to retime input (affects all instances of this clip) · dblclick to remove`}
              >
                {sortedPos}
              </div>
            </div>
          );
        });
      })()}

      {/* Word labels (lyrics overlay). Rendered along the BOTTOM of the canvas
          (below the time handles, which stay on top), anchored at word.t.
          Drag a label to move just that word; snap-to-bar applies if a snap
          track is present (uses the same 1/(2·f_syl) half-period threshold).
          Labels stopPropagation only on their own mousedown so the wrapper's
          clip-creation gesture is unaffected. */}
      {words && words.length > 0 && (() => {
        // Word labels stack vertically when they collide horizontally.
        // Greedy row-assignment: 3 rows, lowest-numbered first.
        const ROWS = 3, ROW_H = 14;
        const sorted = words.map((w, i) => ({ ...w, idx: i })).sort((a, b) => a.t - b.t);
        const lastX = new Array(ROWS).fill(-Infinity);
        const minGapPx = 4;
        const rowOf = new Array(sorted.length);
        for (let i = 0; i < sorted.length; i++) {
          const x = pxAtTime(sorted[i].t);
          let placed = false;
          for (let r = 0; r < ROWS; r++) {
            if (x > lastX[r] + minGapPx) { rowOf[i] = r; lastX[r] = x + sorted[i].text.length * 6; placed = true; break; }
          }
          if (!placed) {
            let best = 0;
            for (let r = 1; r < ROWS; r++) if (lastX[r] < lastX[best]) best = r;
            rowOf[i] = best;
            lastX[best] = x + sorted[i].text.length * 6;
          }
        }
        return sorted.map((w, i) => {
          const x = pxAtTime(w.t);
          if (x < -40 || x > pxWidth + 40) return null;
          const onDown = (e) => {
            startHandleDrag(e, (dx) => {
              const newT0 = w.t + (dx / pxWidth) * span;
              let newT = newT0;
              if (snapTrack && snapTrack.fSyl) {
                const hit = nearestSnapEvent(newT0, [snapTrack], 1 / (2 * snapTrack.fSyl));
                if (hit) newT = hit.t;
              }
              if (onWordDrag) onWordDrag(w.idx, newT);
            });
          };
          const onClickLabel = (e) => {
            e.stopPropagation();
            if (onWordClick) onWordClick(w.idx, w.t);
          };
          return (
            <div
              key={`word-${w.idx}`}
              onMouseDown={onDown}
              onClick={onClickLabel}
              className="absolute cursor-ew-resize pointer-events-auto font-mono text-[10px] text-neutral-200 select-none"
              style={{
                left: x,
                bottom: 2 + rowOf[i] * ROW_H,
                transform: 'translateX(-50%)',
                padding: '0 3px',
                background: 'rgba(23,23,23,0.85)',
                border: '1px solid rgba(115,115,115,0.3)',
                whiteSpace: 'nowrap',
                zIndex: 3,
              }}
              title={`"${w.text}" at ${w.t.toFixed(3)}s · drag to move · click to play from here`}
            >
              {w.text}
            </div>
          );
        });
      })()}
    </div>
  );
}


/* ============================================================================
   INSTANCE BLOCK — one item on the sequencer
   ----------------------------------------------------------------------------
   Renders the colored block, a per-pixel stretched-waveform canvas inside it,
   the resize handle on the right edge, and (when this instance is focused)
   per-handle vertical lines at each handle's target time. Each handle is
   a (sourceTime, targetTime) pair: the source-side line is drawn by the
   source WaveformCanvas; this block draws the target-side line. The two
   lines move independently — dragging here adjusts only the target time
   (snapped to the metronome grid if snap is on), and the corresponding
   source line is unaffected.
   ============================================================================ */

function InstanceBlock({
  inst, clip, src, instances, clips,
  blockLeft, blockWidth, blockHeight, blockTop = 4,
  isSelected, isFocused,
  onMouseDownBody, onMouseDownResize, onClick,
  onTimeHandleDrag, onRemoveTimeHandle, onEditEnd,
  // Optional: snap function (absolute target-seconds → snapped). When set,
  // dragging a handle in the sequencer rounds to the nearest sub-beat.
  snap,
  // New gesture-model callbacks (sequencer):
  //   onDuplicateInstance(instId) — shift+click
  //   onToggleSelectInstance(instId) — ctrl/cmd+click (multi-select toggle)
  //   onPlayInstance(instId) — fired alongside select for click-to-play
  onDuplicateInstance, onToggleSelectInstance, onPlayInstance,
}) {
  const isLinked = inst.stretch.type === 'linked';
  const isCustom = inst.stretch.type === 'custom';
  const canvasRef = useRef(null);

  // Pre-compute the stretched waveform summary at one min/max pair per pixel.
  // Cost: O(blockWidth × samplesPerPixel). At typical sizes (200 px, 30
  // samples/pixel) this is a few thousand reads — well under a frame.
  const summary = useMemo(() => {
    if (!src || !src.mono || blockWidth < 1) return null;
    const mono = src.mono;
    const sr = src.buffer.sampleRate;
    const map = buildTimeMap(inst, clip, instances, clips);
    const N = Math.max(1, Math.floor(blockWidth));
    const arr = new Array(N);
    for (let px = 0; px < N; px++) {
      const t0 = (px       / N) * inst.targetDuration;
      const t1 = ((px + 1) / N) * inst.targetDuration;
      const s0 = map(t0);
      const s1 = map(t1);
      const sStart = Math.max(0, Math.floor(Math.min(s0, s1) * sr));
      const sEnd   = Math.min(mono.length, Math.ceil(Math.max(s0, s1) * sr));
      let lo = 0, hi = 0;
      const step = Math.max(1, Math.floor((sEnd - sStart) / 24));
      for (let i = sStart; i < sEnd; i += step) {
        const v = mono[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      arr[px] = [lo, hi];
    }
    return arr;
  }, [inst, clip, instances, clips, src, blockWidth]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !summary) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(blockWidth);
    const h = Math.floor(blockHeight);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.fillStyle = `${clip.color}aa`;
    const mid = h / 2;
    for (let i = 0; i < summary.length; i++) {
      const [lo, hi] = summary[i];
      const y0 = mid - hi * mid;
      const y1 = mid - lo * mid;
      g.fillRect(i, y0, 1, Math.max(1, y1 - y0));
    }
  }, [summary, blockWidth, blockHeight, clip.color]);

  // Shared drag helper for handle elements.
  const startHandleDrag = (e, onMove, onEnd) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const startX = e.clientX, startY = e.clientY;
    const move = (ev) => onMove(ev.clientX - startX, ev.clientY - startY);
    const up = () => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', up);
      onEnd && onEnd();
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
  };

  const dt = inst.targetDuration;

  return (
    <div
      className="absolute cursor-grab active:cursor-grabbing"
      style={{
        top: `${blockTop}px`,
        left: `${blockLeft}px`,
        width: `${blockWidth}px`,
        height: `${blockHeight}px`,
        background: `${clip.color}22`,
        border: `${isSelected ? 2 : 1}px solid ${clip.color}`,
        // Note: overflow visible so t_s knobs past the right edge stay visible
        // when the user crops below the handle's targetTime. The waveform
        // canvas inside has its own width and clips at its own bounds.
        overflow: 'visible',
      }}
      onMouseDown={(e) => onMouseDownBody(e, inst)}
      onClick={(e) => {
        e.stopPropagation();
        // Shift+click: duplicate this instance (the universal "copy" gesture).
        if (e.shiftKey) {
          if (onDuplicateInstance) onDuplicateInstance(inst.id);
          return;
        }
        // Ctrl/Cmd+click: toggle in multi-selection.
        if (e.metaKey || e.ctrlKey) {
          if (onToggleSelectInstance) onToggleSelectInstance(inst.id);
          return;
        }
        // Plain click: select (replacing any prior selection) and play.
        if (onClick) onClick(inst.id);
        if (onPlayInstance) onPlayInstance(inst.id);
      }}
    >
      {/* Stretched waveform behind everything else. */}
      <canvas ref={canvasRef} className="absolute inset-0 pointer-events-none" />

      {/* Label + duration overlay */}
      <div className="absolute top-1 left-1 text-[10px] font-mono font-bold pointer-events-none" style={{ color: clip.color }}>
        {clip.name}
        {isLinked && <LinkIcon size={9} className="inline ml-1" />}
        {isCustom && <Activity size={9} className="inline ml-1" />}
      </div>
      <div className="absolute bottom-1 right-1 text-[9px] font-mono text-neutral-300 pointer-events-none" style={{ textShadow: '0 1px 0 rgba(0,0,0,0.6)' }}>
        {formatTime(dt)}
      </div>

      {/* Right-edge resize handle */}
      <div
        className="absolute top-0 bottom-0 right-0 cursor-ew-resize"
        style={{ width: 6, background: `${clip.color}66`, zIndex: 4 }}
        onMouseDown={(e) => onMouseDownResize(e, inst)}
        title="Drag to stretch / compress"
      />

      {/* Time-handle TARGET lines for the focused instance. With the clip-
          level handle model, the *positions* (clip.sourceTimes) come from
          the clip and are shared; each instance has its own targetTimes.
          Each handle is rendered here as a vertical line at targetTimes[k].
          Dragging updates only THIS instance's targetTimes — other instances
          of the same clip keep their own t_s independently. The target time
          is NOT clamped to [0, targetDuration] — handles past the end of a
          cropped item are allowed and visible past the right edge. */}
      {isFocused && isCustom && (() => {
        const sourceTimes = clip.sourceTimes || [];
        const targetTimes = inst.stretch.targetTimes || [];
        return sourceTimes.map((s, idx) => {
          if (idx >= targetTimes.length) return null;
          const t = targetTimes[idx];
          const x = (t / dt) * blockWidth;
          // Render even when x > blockWidth — we use overflow:visible-ish via
          // a wide hit area. But the clip already has overflow:hidden, so we
          // need to render outside. Use clip's parent positioning via translate.
          // Simpler: render as before, but allow x > blockWidth.
          const sortedPos = sourceTimes.filter(v => v < s).length + 1;
          const onDown = (e) => {
            const origT = t;
            startHandleDrag(e, (dx) => {
              let newT = origT + (dx / blockWidth) * dt;
              if (snap) {
                const absT = inst.targetStart + newT;
                newT = snap(absT) - inst.targetStart;
              }
              // No clamp — let handles live past the end of the item.
              if (onTimeHandleDrag) onTimeHandleDrag(inst.id, idx, undefined, newT);
            }, () => onEditEnd && onEditEnd(inst.id));
          };
          const onDbl = (e) => {
            e.stopPropagation();
            if (onRemoveTimeHandle) onRemoveTimeHandle(inst.id, idx);
            if (onEditEnd) onEditEnd(inst.id);
          };
          // Auto (lyric-generated) handles render gray; hand-placed take the clip colour.
          const color = (clip.handleOrigins || [])[idx] === 'auto' ? '#737373' : clip.color;
          // Knob z-index 5 within the block; pointer-events on the knob only
          // so the surrounding line (pointer-events: none) stays passive.
          return (
            <div
              key={`tsh-${idx}`}
              className="absolute top-0 bottom-0 pointer-events-none"
              style={{ left: x - 0.5, width: 1, background: color, opacity: 0.85, zIndex: 5 }}
            >
              <div
                onMouseDown={onDown}
                onClick={(e) => e.stopPropagation()}
                onDoubleClick={onDbl}
                className="absolute -left-2.5 w-5 h-5 cursor-ew-resize pointer-events-auto flex items-center justify-center text-[10px] font-mono font-bold"
                style={{
                  top: -1,
                  background: color,
                  color: '#18181b',
                  border: '1px solid #fafafa',
                  boxShadow: '0 0 0 1px rgba(0,0,0,0.5)',
                }}
                title={`handle ${sortedPos} · t_s = ${(inst.targetStart + t).toFixed(3)} s · drag to retime output · dblclick to remove`}
              >
                {sortedPos}
              </div>
            </div>
          );
        });
      })()}
    </div>
  );
}


/* ============================================================================
   SEQUENCER — timeline with beat grid, instance blocks
   ============================================================================ */

function Sequencer({
  view, setView, durationLimit, instances, clips, sources,
  selectedInstanceIds, selectedInstanceId, setSelectedInstanceId, setSelectedInstanceIds,
  metronome, metronomeSnap, playheadSec, onInstanceMove, onInstanceResize, onInstanceDuplicate,
  onDropClip, height = 120,
  onTimeHandleDrag, onAddTimeHandle, onRemoveTimeHandle, onEditEnd,
  // New gesture-model callbacks:
  onDuplicateInstance, onToggleSelectInstance, onPlayInstance,
  // Cadence snap track for the background (target-coord events). Composes
  // with the metronome during drag-snap. Pass null when no background or
  // when the background's snap method is 'none'.
  bgSnapTrack,
}) {
  const wrapperRef = useRef(null);
  const [pxWidth, setPxWidth] = useState(800);
  const [dragInfo, setDragInfo] = useState(null);
  // dragInfo: { instanceId, kind: 'move'|'resize', startX, originalStart, originalDuration, duplicated }
  // marquee: { x0, y0, x1, y1 } px rect drawn while group-selecting, else null
  const [marquee, setMarquee] = useState(null);

  useViewport(wrapperRef, view, setView || (() => {}), setView ? durationLimit : 1);

  useEffect(() => {
    if (!wrapperRef.current) return;
    const ro = new ResizeObserver(entries => {
      for (const e of entries) setPxWidth(Math.floor(e.contentRect.width));
    });
    ro.observe(wrapperRef.current);
    return () => ro.disconnect();
  }, []);

  const timeToPx = (t) => ((t - view.start) / (view.end - view.start)) * pxWidth;
  const pxToTime = (x) => view.start + (x / pxWidth) * (view.end - view.start);

  const snap = (t) => {
    // Compose two snap sources:
    //   1. Metronome grid (if enabled + snap on)
    //   2. Background cadence track (if a SnapTrack was passed in)
    // Take whichever is closer. Each contributor uses a principled threshold:
    //   - Metronome: ±half a sub-beat (no drift, by construction)
    //   - bgSnapTrack: ±1/(2·f_syl) (half a syllable period)
    // If neither contributes, return t unchanged.
    let best = null;
    if (metronomeSnap && metronome.bpm > 0) {
      const sub = Math.max(1, metronome.subdivisions || 1);
      const period = (60 / metronome.bpm) / sub;
      const snapped = metronome.offsetSec + Math.round((t - metronome.offsetSec) / period) * period;
      const d = Math.abs(snapped - t);
      if (d <= period / 2) best = { d, t: snapped };
    }
    if (bgSnapTrack && bgSnapTrack.fSyl) {
      const hit = nearestSnapEvent(t, [bgSnapTrack], 1 / (2 * bgSnapTrack.fSyl));
      if (hit && (!best || hit.d < best.d)) best = { d: hit.d, t: hit.t };
    }
    return best ? best.t : t;
  };

  // The beat grid is shown when the metronome is rendered into the output OR
  // when the sequencer is snapping to it — so the user can always see what
  // they're snapping to.
  const showGrid = metronome.on || metronomeSnap;

  // Beat lines: one per full beat (used for the strong grid lines).
  const beats = useMemo(() => {
    if (!showGrid || metronome.bpm <= 0) return [];
    return beatTimesInRange(metronome.bpm, metronome.offsetSec, view.start, view.end);
  }, [metronome, view, showGrid]);

  // Subdivision lines: extra faint lines between beats when subdivisions > 1.
  const subBeats = useMemo(() => {
    const sub = metronome.subdivisions || 1;
    if (!showGrid || metronome.bpm <= 0 || sub <= 1) return [];
    const allSteps = beatTimesInRange(metronome.bpm * sub, metronome.offsetSec, view.start, view.end);
    // Drop the full-beat positions (those are in `beats`); keep only off-beat steps.
    return allSteps.filter(b => b.index % sub !== 0);
  }, [metronome, view, showGrid]);

  // Mouse handling for instance manipulation.
  const onInstanceMouseDown = (e, inst, kind) => {
    if (e.button !== 0) return; // middle handled by useViewport; right reserved
    e.stopPropagation();
    // Selection rule: if the clicked instance is already part of a multi-
    // selection, keep the selection intact so the drag moves the whole group.
    // Otherwise select just this one (replacing any prior selection).
    const alreadySelected = selectedInstanceIds && selectedInstanceIds.includes(inst.id);
    if (!alreadySelected) setSelectedInstanceId(inst.id);
    // Shift+drag on the body duplicates: we capture the modifier at press time
    // and (on first mousemove past a small threshold) ask the parent to create
    // a duplicate instance, then continue the drag on that duplicate. This way
    // the original stays in place and the user manipulates the copy.
    // Multi-select move: if more than one instance is selected and this drag
    // started on one of them, the drag moves the whole selection by the same
    // delta. Capture each selected instance's originalStart at press time so
    // we can compute new positions from the same anchor on every mousemove.
    const selSet = (selectedInstanceIds && selectedInstanceIds.length > 1 && selectedInstanceIds.includes(inst.id))
      ? selectedInstanceIds : null;
    const originalStarts = selSet
      ? new Map(selSet.map(id => {
          const i2 = instances.find(x => x.id === id);
          return [id, i2 ? i2.targetStart : 0];
        }))
      : null;
    setDragInfo({
      instanceId: inst.id,
      kind,
      startX: e.clientX,
      originalStart: inst.targetStart,
      originalDuration: inst.targetDuration,
      duplicateOnDrag: kind === 'move' && e.shiftKey && !!onInstanceDuplicate,
      duplicated: false,
      multiSelection: selSet,         // ids being moved together (or null)
      originalStarts,                 // Map<id, targetStart at press> (or null)
    });
  };

  useEffect(() => {
    if (!dragInfo) return;
    let movedAtAll = false;
    const onMove = (e) => {
      const dx = e.clientX - dragInfo.startX;
      const dt = (dx / pxWidth) * (view.end - view.start);
      if (dx !== 0) movedAtAll = true;
      // First-move duplication: clone the instance once the user has moved
      // far enough to make their intent clear (>4 px).
      let activeId = dragInfo.instanceId;
      if (dragInfo.duplicateOnDrag && !dragInfo.duplicated && Math.abs(dx) > 4) {
        const dup = onInstanceDuplicate(dragInfo.instanceId);
        if (dup) {
          activeId = dup.id;
          setSelectedInstanceId(dup.id);
          setDragInfo(d => ({
            ...d,
            instanceId: dup.id,
            originalStart: dup.targetStart,
            originalDuration: dup.targetDuration,
            duplicated: true,
          }));
        } else {
          // Duplication refused (no parent handler) — fall back to plain move.
        }
      }
      if (dragInfo.kind === 'move') {
        if (dragInfo.multiSelection && dragInfo.originalStarts && !dragInfo.duplicated) {
          // Move every selected instance by the same delta from its anchor.
          for (const [id, origStart] of dragInfo.originalStarts) {
            const newStart = Math.max(0, snap(origStart + dt));
            onInstanceMove(id, newStart);
          }
        } else {
          const newStart = Math.max(0, snap(dragInfo.originalStart + dt));
          onInstanceMove(activeId, newStart);
        }
      } else if (dragInfo.kind === 'resize') {
        let newEnd = dragInfo.originalStart + dragInfo.originalDuration + dt;
        newEnd = Math.max(dragInfo.originalStart + 0.05, snap(newEnd));
        onInstanceResize(activeId, newEnd - dragInfo.originalStart);
      }
    };
    const onUp = () => {
      const wasResize = dragInfo.kind === 'resize';
      const id = dragInfo.instanceId;
      setDragInfo(null);
      // Preview after edit. Move-drags don't change audio (just timing), but
      // we still preview so the user hears the placement land in context.
      // Resize-drags change the stretch ratio, so previewing is informative.
      if (movedAtAll && onEditEnd && (wasResize || dragInfo.kind === 'move')) {
        onEditEnd(id);
      }
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dragInfo, view, pxWidth, metronome, snap, onInstanceMove, onInstanceResize, onInstanceDuplicate, setSelectedInstanceId, onEditEnd]);

  // Drop support: allow dropping a clip from the palette onto the sequencer.
  const onDragOver = (e) => { e.preventDefault(); };
  const onDrop = (e) => {
    e.preventDefault();
    const clipId = e.dataTransfer.getData('text/clip-id');
    if (!clipId) return;
    const r = wrapperRef.current.getBoundingClientRect();
    const x = e.clientX - r.left;
    const t = pxToTime(x);
    onDropClip(clipId, Math.max(0, snap(t)));
  };

  // Lane assignment — overlapping instances are stacked onto separate rows so
  // they never share on-screen pixels. Greedy interval colouring: walk the
  // instances start-sorted, drop each into the lowest lane whose previous
  // item has already ended.
  //
  // Lanes are FROZEN while a drag is in progress (laneRef) and only recomputed
  // once the drag settles — so a dragged item never jumps across rows mid-drag.
  const LANE_H = 46;
  const laneRef = useRef({ laneOf: {}, laneCount: 1 });
  if (!dragInfo) {
    const sorted = [...instances].sort((a, b) => a.targetStart - b.targetStart);
    const laneEnds = [];
    const lanes = {};
    for (const inst of sorted) {
      const start = inst.targetStart;
      const end = inst.targetStart + inst.targetDuration;
      let lane = laneEnds.findIndex(e => e <= start + 1e-6);
      if (lane === -1) lane = laneEnds.length;
      laneEnds[lane] = end;
      lanes[inst.id] = lane;
    }
    laneRef.current = { laneOf: lanes, laneCount: Math.max(1, laneEnds.length) };
  }
  const { laneOf, laneCount } = laneRef.current;
  const laneAreaHeight = 8 + laneCount * LANE_H;

  // Marquee group-select. A plain left-drag on empty sequencer space draws a
  // rubber-band rectangle; on release every instance block it touches becomes
  // the selection. Holding Shift/Ctrl/Cmd adds to the existing selection. A
  // plain click (no drag) on empty space clears the selection. Instance
  // blocks stopPropagation their own mousedown, so this only fires on the
  // empty background.
  const onWrapperMouseDown = (e) => {
    if (e.button !== 0) return;   // middle = pan (useViewport); right reserved
    const r = wrapperRef.current.getBoundingClientRect();
    const x0 = e.clientX - r.left, y0 = e.clientY - r.top;
    const additive = e.shiftKey || e.metaKey || e.ctrlKey;
    const base = additive ? (selectedInstanceIds || []) : [];
    const sx = e.clientX, sy = e.clientY;
    let moved = false;
    setMarquee({ x0, y0, x1: x0, y1: y0 });
    const move = (ev) => {
      if (Math.abs(ev.clientX - sx) > 3 || Math.abs(ev.clientY - sy) > 3) moved = true;
      setMarquee({ x0, y0, x1: ev.clientX - r.left, y1: ev.clientY - r.top });
    };
    const up = (ev) => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', up);
      setMarquee(null);
      if (!moved) { if (!additive) setSelectedInstanceIds([]); return; }
      const x1 = ev.clientX - r.left, y1 = ev.clientY - r.top;
      const minX = Math.min(x0, x1), maxX = Math.max(x0, x1);
      const minY = Math.min(y0, y1), maxY = Math.max(y0, y1);
      const hit = [];
      for (const inst of instances) {
        const bx0 = timeToPx(inst.targetStart);
        const bx1 = timeToPx(inst.targetStart + inst.targetDuration);
        const bt = 4 + (laneOf[inst.id] || 0) * LANE_H;
        const bb = bt + (LANE_H - 8);
        if (bx1 >= minX && bx0 <= maxX && bb >= minY && bt <= maxY) hit.push(inst.id);
      }
      setSelectedInstanceIds(additive ? Array.from(new Set([...base, ...hit])) : hit);
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
  };

  return (
    <div
      ref={wrapperRef}
      className="relative w-full bg-neutral-950 border border-neutral-800 overflow-hidden"
      style={{ height: Math.max(height, laneAreaHeight) }}
      onMouseDown={onWrapperMouseDown}
      onDragOver={onDragOver}
      onDrop={onDrop}
    >
      {/* Subdivision lines — drawn first so the stronger beat lines paint over them at the join. */}
      {subBeats.map(b => (
        <div
          key={`sb${b.index}`}
          className="absolute top-2 bottom-2 pointer-events-none"
          style={{
            left: `${timeToPx(b.time)}px`,
            width: '1px',
            background: '#27272a',
          }}
        />
      ))}

      {/* Beat grid */}
      {beats.map(b => (
        <div
          key={`b${b.index}`}
          className="absolute top-0 bottom-0 pointer-events-none"
          style={{
            left: `${timeToPx(b.time)}px`,
            width: '1px',
            background: b.index % 4 === 0 ? '#52525b' : '#3f3f46',
          }}
        >
          {b.index % 4 === 0 && (
            <div className="absolute top-0 left-1 text-[9px] font-mono text-neutral-500">
              {Math.floor(b.index / 4) + 1}
            </div>
          )}
        </div>
      ))}

      {/* Instance blocks */}
      {instances.map(inst => {
        const clip = clips.find(c => c.id === inst.clipId);
        if (!clip) return null;
        const src = sources && sources.find(s => s.id === clip.sourceId);
        const x0 = timeToPx(inst.targetStart);
        const x1 = timeToPx(inst.targetStart + inst.targetDuration);
        if (x1 < -50 || x0 > pxWidth + 50) return null;
        const blockLeft = x0;
        const blockWidth = Math.max(8, x1 - x0);
        const lane = laneOf[inst.id] || 0;
        const blockTop = 4 + lane * LANE_H;
        const blockHeight = LANE_H - 8;
        return (
          <InstanceBlock
            key={inst.id}
            inst={inst}
            clip={clip}
            src={src}
            instances={instances}
            clips={clips}
            blockLeft={blockLeft}
            blockWidth={blockWidth}
            blockHeight={blockHeight}
            blockTop={blockTop}
            isSelected={selectedInstanceIds ? selectedInstanceIds.includes(inst.id) : inst.id === selectedInstanceId}
            isFocused={inst.id === selectedInstanceId}
            onMouseDownBody={(e, i) => onInstanceMouseDown(e, i, 'move')}
            onMouseDownResize={(e, i) => onInstanceMouseDown(e, i, 'resize')}
            onClick={(id) => setSelectedInstanceId(id)}
            onTimeHandleDrag={onTimeHandleDrag}
            onAddTimeHandle={onAddTimeHandle}
            onRemoveTimeHandle={onRemoveTimeHandle}
            onEditEnd={onEditEnd}
            snap={snap}
            onDuplicateInstance={onDuplicateInstance}
            onToggleSelectInstance={onToggleSelectInstance}
            onPlayInstance={onPlayInstance}
          />
        );
      })}

      {/* Marquee group-select rectangle */}
      {marquee && (
        <div
          className="absolute pointer-events-none border border-neutral-300 bg-neutral-300/10"
          style={{
            left: Math.min(marquee.x0, marquee.x1),
            top: Math.min(marquee.y0, marquee.y1),
            width: Math.abs(marquee.x1 - marquee.x0),
            height: Math.abs(marquee.y1 - marquee.y0),
            zIndex: 8,
          }}
        />
      )}

      {/* Playhead */}
      {playheadSec !== null && (
        <div
          className="absolute top-0 bottom-0 pointer-events-none"
          style={{ left: `${timeToPx(playheadSec)}px`, width: '1px', background: '#ef4444' }}
        />
      )}
    </div>
  );
}


/* ============================================================================
   RULER — time-axis ticks
   ============================================================================ */

function Ruler({ view }) {
  const wrapperRef = useRef(null);
  const [pxWidth, setPxWidth] = useState(800);
  useEffect(() => {
    if (!wrapperRef.current) return;
    const ro = new ResizeObserver(entries => {
      for (const e of entries) setPxWidth(Math.floor(e.contentRect.width));
    });
    ro.observe(wrapperRef.current);
    return () => ro.disconnect();
  }, []);
  const span = view.end - view.start;
  const targetTicks = Math.max(2, Math.floor(pxWidth / 80));
  const niceStep = (() => {
    const raw = span / targetTicks;
    const e10 = Math.pow(10, Math.floor(Math.log10(raw)));
    const m = raw / e10;
    let nice = 1;
    if (m < 1.5) nice = 1;
    else if (m < 3) nice = 2;
    else if (m < 7) nice = 5;
    else nice = 10;
    return nice * e10;
  })();
  const first = Math.ceil(view.start / niceStep) * niceStep;
  const ticks = [];
  for (let t = first; t <= view.end; t += niceStep) ticks.push(t);
  return (
    <div ref={wrapperRef} className="relative w-full h-5 text-neutral-500" style={{ fontFamily: 'var(--font-mono)' }}>
      {ticks.map((t, i) => (
        <div key={i} className="absolute top-0 text-[10px]" style={{ left: `${((t - view.start) / span) * pxWidth}px` }}>
          <div className="h-2 w-px bg-neutral-700"></div>
          <div className="ml-1">{formatTime(t)}</div>
        </div>
      ))}
    </div>
  );
}


/* ============================================================================
   CLIP PALETTE — list of defined clips, draggable to sequencer
   ============================================================================ */

function ClipPalette({ clips, selectedClipId, onSelect, onRename, onDelete, sources, onPreview, previewingClipId }) {
  return (
    <div className="space-y-1">
      {clips.length === 0 && (
        <div className="text-xs text-neutral-500 italic p-2">
          No clips yet. Drag a region on a source waveform to define one.
        </div>
      )}
      {clips.map(clip => {
        const src = sources && sources.find(s => s.id === clip.sourceId);
        return (
        <div
          key={clip.id}
          draggable
          onDragStart={(e) => {
            e.dataTransfer.setData('text/clip-id', clip.id);
            e.dataTransfer.effectAllowed = 'copy';
          }}
          onClick={() => { onSelect(clip.id); if (onPreview) onPreview(clip.id); }}
          className={`flex flex-col gap-1 p-2 cursor-grab active:cursor-grabbing border ${
            clip.id === selectedClipId ? 'border-neutral-300' : 'border-neutral-800'
          }`}
          style={{ background: `${clip.color}1a` }}
        >
          {/* Name row — the bold clip name fills the row; delete is pinned right. */}
          <div className="flex items-center gap-2">
            <div className="w-2 h-5 flex-shrink-0" style={{ background: clip.color }} />
            <input
              type="text"
              value={clip.name}
              onChange={(e) => onRename(clip.id, e.target.value)}
              onClick={(e) => e.stopPropagation()}
              className="bg-transparent text-sm font-bold border-none outline-hidden flex-1 min-w-0"
              style={{ color: clip.color }}
            />
            <button
              onClick={(e) => { e.stopPropagation(); onPreview(clip.id); }}
              title="Preview clip"
              className="p-1 flex-shrink-0 transition-colors text-neutral-400 hover:text-neutral-100 hover:bg-neutral-800/50"
            >
              {previewingClipId === clip.id ? <Pause size={12} /> : <Play size={12} />}
            </button>
            <button
              onClick={(e) => { e.stopPropagation(); onDelete(clip.id); }}
              title="Delete clip"
              className="p-1 flex-shrink-0 transition-colors text-neutral-400 hover:text-neutral-100 hover:bg-neutral-800/50"
            >
              <Trash2 size={12} />
            </button>
          </div>
          {/* Clip volume lives in the Mixer (a slider here can't be dragged —
              the gesture drags the whole clip card). */}
          {/* Tucked-away meta — source name, source span, handle count. */}
          <div className="field-help truncate">
            {src && <span style={{ color: src.color }}>{src.name} · </span>}
            {formatTime(clip.sourceStart)}→{formatTime(clip.sourceEnd)}
            {(clip.sourceTimes && clip.sourceTimes.length > 0) ? ` · ${clip.sourceTimes.length} handle${clip.sourceTimes.length === 1 ? '' : 's'}` : ''}
          </div>
        </div>
        );
      })}
    </div>
  );
}


/* ============================================================================
   FILE DROP — wraps children, captures audio file drop events
   ============================================================================ */

function FileDropZone({ onFile, children, className }) {
  const [hover, setHover] = useState(false);
  return (
    <div
      onDragEnter={(e) => { e.preventDefault(); setHover(true); }}
      onDragOver={(e) => { e.preventDefault(); }}
      onDragLeave={(e) => { e.preventDefault(); setHover(false); }}
      onDrop={(e) => {
        e.preventDefault();
        setHover(false);
        const f = e.dataTransfer.files?.[0];
        if (f) onFile(f);
      }}
      className={`relative ${className || ''}`}
    >
      {children}
      {hover && (
        <div className="absolute inset-0 border-2 border-dashed border-neutral-300 bg-neutral-500/10 pointer-events-none" />
      )}
    </div>
  );
}


/* ============================================================================
   MAIN COMPONENT
   ============================================================================ */

export default function AudioRetimer() {
  // Audio context
  const audioCtxRef = useRef(null);
  const getAudioCtx = () => {
    if (!audioCtxRef.current) audioCtxRef.current = new (window.AudioContext || window.webkitAudioContext)();
    return audioCtxRef.current;
  };

  // Buffers — multi-source model. Each entry: { id, name, buffer, mono, summary, color }
  const [sources, setSources] = useState([]);
  const [background, setBackground] = useState(null); // AudioBuffer
  const [backgroundMono, setBackgroundMono] = useState(null);
  const [backgroundSummary, setBackgroundSummary] = useState(null);
  const [rendered, setRendered] = useState(null);   // Float32Array
  const [renderedSummary, setRenderedSummary] = useState(null);
  const [renderedDuration, setRenderedDuration] = useState(0);

  // Source palette colors — used to tint each source's header
  const SOURCE_COLORS = ['#e5e5e5', '#a3a3a3', '#d4d4d4', '#737373', '#bdbdbd', '#8c8c8c'];

  // Palette — clips gain a sourceId field referring to a sources[] entry
  const [clips, setClips] = useState([]); // {id, name, sourceId, sourceStart, sourceEnd, color}
  const [selectedClipId, setSelectedClipId] = useState(null);
  const [clipDragSelection, setClipDragSelection] = useState(null); // {sourceId, start, end} during drag

  // Sequencer instances. Multi-selection: `selectedInstanceIds` is the
  // source of truth (an array, treated as a set with order). The trailing
  // element is the "focused" instance — the one whose handles show up on
  // the source scrubber and whose preview plays on click. Setters wrap two
  // intents: replace (plain click) and toggle (ctrl/cmd+click). `setSelectedInstanceId`
  // is preserved as a thin wrapper for older call sites that only want a
  // single-select replace.
  const [instances, setInstances] = useState([]); // {id, clipId, targetStart, targetDuration, stretch}
  const [selectedInstanceIds, setSelectedInstanceIds] = useState([]);

  // Always-current mirrors of the core collections. Async work (preview
  // vocoding, debounced auto-align) that finishes one or more renders after it
  // was scheduled must read the LATEST state, not the stale value captured by
  // the closure it was created in. Assigned every render — see usage in
  // previewInstance / autoAlignSource.
  const sourcesRef = useRef(sources);   sourcesRef.current = sources;
  const clipsRef = useRef(clips);       clipsRef.current = clips;
  const instancesRef = useRef(instances); instancesRef.current = instances;
  const selectedInstanceId = selectedInstanceIds.length > 0
    ? selectedInstanceIds[selectedInstanceIds.length - 1]
    : null;
  const setSelectedInstanceId = (id) => {
    if (id === null || id === undefined) setSelectedInstanceIds([]);
    else setSelectedInstanceIds([id]);
  };
  const toggleSelectedInstanceId = (id) => {
    setSelectedInstanceIds(curr =>
      curr.includes(id) ? curr.filter(x => x !== id) : [...curr, id]
    );
  };

  // Metronome
  const [metronome, setMetronome] = useState({
    bpm: 120, offsetSec: 0, on: false, mute: false, gain: 0.4, subdivisions: 1,
  });

  // Tempo detection — { candidates, forSourceId | 'background' }
  const [tempoCandidates, setTempoCandidates] = useState([]);
  const [tempoSource, setTempoSource] = useState(null);

  // Views — one source view per source, keyed by sourceId. Sequencer view independent.
  const [sourceViews, setSourceViews] = useState({}); // { [sourceId]: { start, end } }
  const [seqView, setSeqView] = useState({ start: 0, end: 8 });

  // Playback
  const [playing, setPlaying] = useState(null); // null | 'sequence' | 'clip:<id>' | 'metronome' | 'background' | 'source:<id>' | 'inst:<id>'
  const [playheadSec, setPlayheadSec] = useState(0);
  const playbackRef = useRef(null);

  // Phase vocoder knobs
  const [vocoderSettings, setVocoderSettings] = useState({ fftSize: 2048, overlap: 4 });

  // Render
  const [rendering, setRendering] = useState(false);
  const [renderProgress, setRenderProgress] = useState(0);
  // Auto-render: when on, re-render as the sequence/clips/metronome/vocoder
  // change. Implemented via a signature of the rendering inputs — see the
  // useEffect below for details.
  // Auto-render is on by default — the output re-renders in the background
  // whenever volumes, the sequencer, or any output-affecting setting changes
  // (see the effect below; its deps cover sources/clips/instances/metronome/
  // vocoder/background gain). The toggle remains as an escape hatch.
  const [autoRender, setAutoRender] = useState(true);
  const lastRenderedSigRef = useRef(null);

  // Background gain — applies both to playback and (when opted in) the render.
  const [backgroundGain, setBackgroundGain] = useState(0.5);
  const [outputGain, setOutputGain] = useState(0.8);
  // When true, the background track is mixed into the rendered output (not
  // just played alongside it). Off by default — the background is usually a
  // reference, not part of the dub.
  const [includeBackgroundInRender, setIncludeBackgroundInRender] = useState(false);
  // Snap method for the background track. Per-source methods live on the
  // source objects (in `sources[i].snapMethod`) so they survive source add/
  // remove without extra bookkeeping. 'metronome' is a virtual method: it
  // snaps the sequencer to the metronome grid rather than to audio analysis.
  const [bgSnapMethod, setBgSnapMethod] = useState('metronome');
  const [bgSnapQ, setBgSnapQ] = useState(3.0);   // theta resonator quality factor

  // Snap tracks are derived from audio + method choice. computeSnapTrack is
  // pure DSP and fast (well under a second on a few seconds of audio), so we
  // re-derive on every relevant change rather than caching aggressively. If a
  // future method becomes expensive (e.g. CTC inference), it should be moved
  // to a Web Worker per the user's research doc.
  const snapTracksBySourceId = useMemo(() => {
    const out = {};
    for (const s of sources) {
      out[s.id] = computeSnapTrack(s.mono, s.buffer.sampleRate, s.snapMethod || 'none', {
        Q: s.snapQ ?? 3.0,
        words: s.words,
        syllableTimes: syllableStartsInRange(s.words, 0, s.buffer.duration),
      });
    }
    return out;
  }, [sources]);

  const bgSnapTrack = useMemo(() => {
    if (!backgroundMono || !background) return null;
    // 'none' and 'metronome' aren't audio-analysis methods — no track.
    if (bgSnapMethod === 'none' || bgSnapMethod === 'metronome') return null;
    return computeSnapTrack(backgroundMono, background.sampleRate, bgSnapMethod, { Q: bgSnapQ });
  }, [backgroundMono, background, bgSnapMethod, bgSnapQ]);

  // Metronome-grid snapping is on when the background snap method is set to
  // 'metronome'. This replaces the old standalone metronome.snap checkbox.
  const metronomeSnap = bgSnapMethod === 'metronome';

  // Media loading (video fallback may take real time)
  const [mediaLoading, setMediaLoading] = useState(null);
  const [mediaError, setMediaError] = useState(null);

  // Helpers / derived values --------------------------------------------------

  // Orphan-instance safety net. Anytime the clips array changes, drop any
  // instance whose clipId no longer points to a real clip. This belts the
  // existing per-action cleanup (clip delete, source delete) against any
  // edge case where an instance survives a clip it depended on — for
  // example a future feature that recreates clips with new ids. Also
  // prunes selectedInstanceIds of dead references in the same pass.
  useEffect(() => {
    const live = new Set(clips.map(c => c.id));
    let didDrop = false;
    setInstances(arr => {
      const filtered = arr.filter(i => live.has(i.clipId));
      if (filtered.length !== arr.length) didDrop = true;
      return didDrop ? filtered : arr;
    });
    setSelectedInstanceIds(arr => {
      const filtered = arr.filter(() => {
        // we can't see the freshly-filtered instances inside the same effect,
        // but the next render will. for now just keep ids whose clip is live.
        // a stricter check happens on the next pass once setInstances lands.
        return true;
      });
      return arr.length === filtered.length ? arr : filtered;
    });
  }, [clips]);

  // Look up the source object (with buffer/mono/summary) for a given clip.
  // If clip.sourceId is missing (legacy), fall back to the first source.
  const srcOfClip = (clip) => {
    if (!clip) return null;
    if (clip.sourceId) return sources.find(s => s.id === clip.sourceId) || sources[0] || null;
    return sources[0] || null;
  };

  // "Primary" source — for code that hasn't been migrated yet, points at the
  // source of the focused clip, else the first source. This is a transitional
  // alias; once everything looks up per-clip it can be removed.
  const primarySource = useMemo(() => {
    if (selectedClipId) {
      const c = clips.find(cc => cc.id === selectedClipId);
      const s = srcOfClip(c);
      if (s) return s;
    }
    return sources[0] || null;
  }, [sources, clips, selectedClipId]);

  const source        = primarySource ? primarySource.buffer  : null;

  const backgroundDuration = background ? background.duration : 0;
  const sourceDuration = source ? source.duration : 0;

  // Sequence duration: end of latest instance, with a small pad.
  const sequenceDuration = useMemo(() => {
    if (instances.length === 0) return 8;
    return Math.max(...instances.map(i => i.targetStart + i.targetDuration)) + 0.5;
  }, [instances]);

  // Initialise source views — one per source. Triggered when sources change.
  useEffect(() => {
    setSourceViews(prev => {
      const next = { ...prev };
      let changed = false;
      for (const s of sources) {
        if (!next[s.id]) { next[s.id] = { start: 0, end: s.buffer.duration }; changed = true; }
      }
      // Drop views for removed sources
      for (const id of Object.keys(next)) {
        if (!sources.some(s => s.id === id)) { delete next[id]; changed = true; }
      }
      return changed ? next : prev;
    });
  }, [sources]);

  // Sequencer view fitting. On the first instances appearing, fit the whole
  // sequence from 0. Afterwards, if the sequence grows past the right edge
  // (e.g. while dragging an instance toward/past the window boundary), PAN to
  // follow it at constant zoom — rather than zooming out by stretching the
  // span. (The manual "fit" button re-fits the whole sequence on demand.)
  const seqFittedRef = useRef(false);
  useEffect(() => {
    if (instances.length === 0) { seqFittedRef.current = false; return; }
    const firstFit = !seqFittedRef.current;
    seqFittedRef.current = true;
    setSeqView(v => {
      if (firstFit) return { start: 0, end: Math.max(8, sequenceDuration) };
      if (sequenceDuration <= v.end) return v;          // still within view
      const span = v.end - v.start;                     // pan right, keep zoom
      return { start: sequenceDuration - span, end: sequenceDuration };
    });
  }, [instances.length, sequenceDuration]);

  const setSourceViewFor = (sourceId) => (updater) => {
    setSourceViews(prev => ({
      ...prev,
      [sourceId]: typeof updater === 'function' ? updater(prev[sourceId] || { start: 0, end: 1 }) : updater,
    }));
  };

  /* ---------------- File loading ---------------- */

  const loadAudioFile = async (file, target) => {
    const ctx = getAudioCtx();
    setMediaError(null);
    setMediaLoading({ target, mode: 'fast', progress: 0, fileName: file.name });
    let buffer;
    try {
      const r = await decodeMediaFile(file, ctx, (p) => {
        setMediaLoading(m => m && { ...m, mode: 'slow', progress: p });
      });
      buffer = r.buffer;
    } catch (err) {
      setMediaLoading(null);
      setMediaError({ target, message: err && err.message ? err.message : String(err) });
      return;
    }
    const mono = toMono(buffer);
    const summary = computeSummary(mono);
    if (target === 'source') {
      // Strip extension from filename for default name
      const baseName = file.name.replace(/\.[^/.]+$/, '') || `source ${sources.length + 1}`;
      const sId = newId('src');
      const color = SOURCE_COLORS[sources.length % SOURCE_COLORS.length];
      setSources(prev => [...prev, { id: sId, name: baseName, buffer, mono, summary, color, volume: 1, snapMethod: 'none', transcript: '', words: [], mode: 'speech' }]);
      setRendered(null);
      setRenderedSummary(null);
    } else {
      setBackground(buffer);
      setBackgroundMono(mono);
      setBackgroundSummary(summary);
    }
    setMediaLoading(null);
  };

  const removeSource = (sourceId) => {
    setSources(prev => prev.filter(s => s.id !== sourceId));
    // Remove dependent clips and instances
    const orphanClipIds = clips.filter(c => c.sourceId === sourceId).map(c => c.id);
    setClips(cs => cs.filter(c => c.sourceId !== sourceId));
    setInstances(arr => arr.filter(i => !orphanClipIds.includes(i.clipId)));
    if (orphanClipIds.includes(selectedClipId)) setSelectedClipId(null);
  };

  const renameSource = (sourceId, name) => {
    setSources(prev => prev.map(s => s.id === sourceId ? { ...s, name } : s));
  };

  // Transcript editing. Reconciles word positions:
  //   - same token count: positions preserved (typo-fixing)
  //   - different count:  redistribute over source duration, pairing to snap
  //                       events if a track exists
  // Debounce timers for the after-edit auto-align, keyed by source id.
  const alignDebounceRef = useRef({});
  // Per-source flag: true when the transcript has been edited but the
  // alignment on screen does NOT yet reflect that edit. Set on every edit,
  // cleared when an alignment pass *begins* covering the current text. If it's
  // still set when a pass finishes, the user typed mid-run and we re-align.
  const transcriptDirtyRef = useRef({});
  // Per-source flag: an autoAlignSource pass is currently in flight. A ref (not
  // autoAlignStatus state) so the debounce timer reads it without stale closure.
  const autoAlignRunningRef = useRef({});

  // Debounced auto-align. Each keystroke restarts a 1.5s timer; when it
  // settles, the LATEST transcript (read live from sourcesRef) is aligned.
  // If a pass is already running we don't start a second — transcriptDirtyRef
  // stays set and the running pass re-aligns itself on completion.
  const scheduleAutoAlign = (sourceId) => {
    clearTimeout(alignDebounceRef.current[sourceId]);
    alignDebounceRef.current[sourceId] = setTimeout(() => {
      const src = sourcesRef.current.find(s => s.id === sourceId);
      if (!src || !src.transcript.trim()) return;
      if (autoAlignRunningRef.current[sourceId]) return;
      autoAlignSource(sourceId);
    }, 1500);
  };

  const setSourceTranscript = (sourceId, newText) => {
    setSources(prev => prev.map(s => {
      if (s.id !== sourceId) return s;
      const snapTrack = snapTracksBySourceId[sourceId];
      const events = snapTrack ? snapTrack.events : [];
      const words = reconcileWords(newText, s.words, 0, s.buffer.duration, events);
      return { ...s, transcript: newText, words };
    }));
    // The displayed alignment no longer matches the transcript — mark it
    // dirty so a pass in flight knows to re-align, then (re)arm the debounce.
    transcriptDirtyRef.current[sourceId] = true;
    scheduleAutoAlign(sourceId);
  };

  // Drag a single word to a new time. Used by word labels in the source view.
  const setSourceWordTime = (sourceId, wordIdx, newT) => {
    setSources(prev => prev.map(s => {
      if (s.id !== sourceId) return s;
      const clamped = Math.max(0, Math.min(s.buffer.duration, newT));
      const words = s.words.map((w, i) => i === wordIdx ? { ...w, t: clamped } : w);
      return { ...s, words };
    }));
  };


  // Auto-align using CTC forced alignment. The CTC emission tensor comes from
  // a provider with signature (mono16k, sampleRate, onProgress) =>
  // Promise<{emissions, frameRate}>:
  //
  //  1. Built-in provider (default): localEmissionProvider runs the vendored
  //     wav2vec2-base-960h model in a Web Worker — fully self-hosted, no CDN
  //     and no hosting-page setup required.
  //
  //  2. window.__retimerEmissionProvider, if a host page registers one, takes
  //     precedence — e.g. to swap in a different model or a server-side API.
  //
  // The algorithmic core (forcedAlign, tokenize, snapWordsToOnsets,
  // runAutoAlign) is also exposed for devtools testing via `window.__retimerCtc`.
  const [autoAlignStatus, setAutoAlignStatus] = useState({});

  // Each source is in 'speech' mode (transcript + auto syllable handles) or
  // 'music' mode (no transcript UI, no generated handles). Switching modes
  // regenerates ('speech') or drops ('music') the auto handles, keeping any
  // hand-placed ones. Generated handles are always at syllable starts.
  const setSourceMode = (id, mode) => {
    setSources(arr => arr.map(s => (s.id === id ? { ...s, mode } : s)));
    const src = sources.find(s => s.id === id);
    // Passing [] words drops the auto handles (and keeps user handles).
    applyWordHandlesToSource(id, mode === 'music' ? [] : (src ? src.words : []), 'syllable');
  };

  // (Re)generate the word/syllable time handles for every clip of a source.
  // Each clip keeps its 'user' handles (placed by hand) and has its 'auto'
  // handles replaced by fresh anchors from the current words — so editing or
  // re-aligning the lyrics updates the generated handles without disturbing
  // ones the user set. Instances are reseeded to a linear curve over the
  // merged handle set. Clips with no handles fall back to a linear curve.
  const applyWordHandlesToSource = (sourceId, words, granularity) => {
    const affected = clips.filter(c => c.sourceId === sourceId);
    if (affected.length === 0) return;
    const eps = 1e-3;
    const merged = {};
    for (const c of affected) {
      const st = c.sourceTimes || [];
      // Legacy clips with no origin array are treated as all hand-placed.
      const og = c.handleOrigins || st.map(() => 'user');
      const userTimes = st.filter((_, i) => og[i] === 'user');
      const autoTimes = handleAnchorsInRange(words, c.sourceStart, c.sourceEnd, granularity)
        .filter(t => !userTimes.some(u => Math.abs(u - t) < eps)); // don't shadow a user handle
      const tagged = [
        ...userTimes.map(t => ({ t, o: 'user' })),
        ...autoTimes.map(t => ({ t, o: 'auto' })),
      ].sort((a, b) => a.t - b.t);
      merged[c.id] = { sourceTimes: tagged.map(x => x.t), handleOrigins: tagged.map(x => x.o) };
    }
    setClips(cs => cs.map(c => (c.id in merged ? { ...c, ...merged[c.id] } : c)));
    setInstances(arr => arr.map(inst => {
      const c = affected.find(x => x.id === inst.clipId);
      if (!c) return inst;
      const st = merged[c.id].sourceTimes;
      const ds = c.sourceEnd - c.sourceStart;
      if (ds <= 0 || st.length === 0) return { ...inst, stretch: { type: 'linear' } };
      const mode = inst.mode || 'scale';
      const dt = inst.targetDuration;
      const targetTimes = st.map(s => mode === 'crop'
        ? (s - c.sourceStart)
        : ((s - c.sourceStart) / ds) * dt);
      return { ...inst, stretch: { type: 'custom', targetTimes } };
    }));
  };

  // Settings popup — the id of the source whose settings modal is open (null
  // = closed). The modal carries everything but the scrubber for that source.
  const [settingsSource, setSettingsSource] = useState(null);
  // Output settings popup (render options, export format, vocoder settings).
  const [settingsOutput, setSettingsOutput] = useState(false);
  // Background-track settings popup.
  const [settingsBackground, setSettingsBackground] = useState(false);

  // The full interactive input scrubber (ruler + waveform) for a source.
  // Rendered both in the source panel and — duplicated exactly — in the
  // settings popup, so the same ~scrubber works in either place.
  const renderSourceScrubber = (src) => {
    const view = sourceViews[src.id] || { start: 0, end: src.buffer.duration };
    const handlers = makeSourceHandlers(src);
    const sourceClips = clips.filter(c => c.sourceId === src.id);
    const playMode = `source:${src.id}`;
    const focusedClip = (() => {
      const c = clips.find(cc => cc.id === selectedClipId);
      return c && c.sourceId === src.id ? c : null;
    })();
    const editableInstance = (() => {
      const selInst = instances.find(i => i.id === selectedInstanceId);
      if (selInst) {
        const c = clips.find(cc => cc.id === selInst.clipId);
        if (c && c.sourceId === src.id && c.id === selectedClipId) return selInst;
      }
      if (selectedClipId) {
        const instOfClip = instances.find(i => i.clipId === selectedClipId);
        if (instOfClip) {
          const c = clips.find(cc => cc.id === instOfClip.clipId);
          if (c && c.sourceId === src.id) return instOfClip;
        }
      }
      return null;
    })();
    return (
      <>
        <Ruler view={view} durationSec={src.buffer.duration} />
        <WaveformCanvas
          summary={src.summary} color={src.color} height={120}
          processing={!!autoAlignStatus[src.id] && autoAlignStatus[src.id].state === 'running'}
          view={view} setView={setSourceViewFor(src.id)}
          durationLimit={src.buffer.duration} durationSec={src.buffer.duration}
          playheadSec={playing === playMode ? playheadSec : null}
          selectionStart={clipDragSelection?.sourceId === src.id ? clipDragSelection.start : null}
          selectionEnd={clipDragSelection?.sourceId === src.id ? clipDragSelection.end : null}
          clips={sourceClips} selectedClipId={selectedClipId} onClipClick={setSelectedClipId}
          onMouseDown={handlers.onMouseDown} onMouseMove={handlers.onMouseMove}
          onMouseUp={handlers.onMouseUp} onMouseLeave={handlers.onMouseLeave}
          focusedClip={focusedClip} editableInstance={editableInstance}
          onClipBoundaryDrag={onClipBoundaryDrag} onTimeHandleDrag={onTimeHandleDrag}
          onAddTimeHandle={onAddTimeHandle} onRemoveTimeHandle={onRemoveTimeHandle}
          onTimeHandleSourceDrag={onTimeHandleSourceDrag} onRemoveTimeHandleFromClip={onRemoveTimeHandleFromClip}
          onEditEnd={onSourceEditEnd} onAddHandleToClip={onAddTimeHandleToClip}
          onDuplicateClip={duplicateClipInPlace} onPlayClip={previewClip}
          snapTrack={snapTracksBySourceId[src.id]} words={src.words}
          onWordDrag={(idx, newT) => setSourceWordTime(src.id, idx, newT)}
        />
      </>
    );
  };

  // Per-source settings popup body: a copy of the scrubber, then everything
  // that used to clutter the panel header — stats, snap, mode, transcript,
  // delete. Other audio kinds' popups follow the same top-to-bottom order.
  const renderSourceSettings = (src) => {
    const mode = src.mode ?? 'speech';
    const snapTrack = snapTracksBySourceId[src.id];
    return (
      <div className="space-y-3">
        {renderSourceScrubber(src)}
        <div className="field-help">
          {formatTime(src.buffer.duration)} · {src.buffer.sampleRate} Hz · {src.buffer.numberOfChannels} ch
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="field-label">Snap</span>
          <select
            value={src.snapMethod || 'none'}
            onChange={(e) => setSources(arr => arr.map(s => s.id === src.id ? { ...s, snapMethod: e.target.value } : s))}
            className="field-select w-40"
          >
            {SNAP_METHODS.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </div>
        {src.snapMethod === 'theta' && (
          <div className="flex items-center justify-between gap-2">
            <span className="field-label">Resonator Q</span>
            <input
              type="range" min="1" max="12" step="0.5"
              value={src.snapQ ?? 3.0}
              onChange={(e) => setSources(arr => arr.map(s => s.id === src.id ? { ...s, snapQ: parseFloat(e.target.value) } : s))}
              className="field-range w-40"
            />
          </div>
        )}
        {snapTrack && snapTrack.fSyl && (
          <div className="field-help">f_syl = {snapTrack.fSyl.toFixed(2)} Hz · {snapTrack.events.length} bars</div>
        )}
        <div className="flex items-center gap-2">
          <span className="field-label">Mode</span>
          <div className="flex p-0.5 gap-0.5 border border-neutral-800 bg-neutral-950">
            {['speech', 'music'].map(m => (
              <button
                key={m}
                onClick={() => setSourceMode(src.id, m)}
                className={`segment-button px-2 ${mode === m
                  ? 'bg-neutral-200 text-neutral-950'
                  : 'text-neutral-400 hover:text-neutral-200'}`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>
        {mode === 'music' && (
          <Btn onClick={() => runTempoDetection(src.id)} title="Detect tempo from this source">
            <Zap size={12} className="inline mr-1" />detect tempo
          </Btn>
        )}
        {mode === 'speech' && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="field-label">Transcript</span>
              <button
                onClick={() => transcribeSource(src.id)}
                title="Re-transcribe this source from its audio"
                className="p-1 transition-colors text-neutral-400 hover:text-neutral-100 hover:bg-neutral-800/50"
              >
                <RefreshCw size={12} />
              </button>
            </div>
            <textarea
              value={src.transcript || ''}
              onChange={(e) => setSourceTranscript(src.id, e.target.value)}
              placeholder="Transcript — auto-filled on load, and re-aligned to the audio shortly after you stop editing."
              rows={3}
              className="field-input w-full resize-none leading-snug"
            />
            {autoAlignStatus[src.id] && (
              <div className="text-xs text-neutral-300">{autoAlignStatus[src.id].message}</div>
            )}
          </div>
        )}
        <div className="pt-2 border-t border-neutral-800">
          <Btn danger onClick={() => { removeSource(src.id); setSettingsSource(null); }}>
            <Trash2 size={12} className="inline mr-1" />delete source
          </Btn>
        </div>
      </div>
    );
  };

  // Background-track settings popup body — same top-to-bottom layout as the
  // source popup: scrubber copy, stats, snap, tempo, then delete.
  const renderBackgroundSettings = () => {
    if (!background) return null;
    return (
      <div className="space-y-3">
        <Ruler view={seqView} durationSec={Math.max(backgroundDuration, seqView.end)} />
        <WaveformCanvas
          summary={backgroundSummary} color="#a3a3a3" height={96}
          view={seqView} setView={setSeqView} durationLimit={Infinity}
          durationSec={backgroundDuration}
          playheadSec={playing === 'sequence' || playing === 'background' ? playheadSec : null}
          snapTrack={bgSnapTrack}
        />
        <div className="field-help">{formatTime(backgroundDuration)}</div>
        <label className="flex items-center gap-2 text-xs text-neutral-300">
          <input
            type="checkbox"
            className="accent-neutral-400"
            checked={includeBackgroundInRender}
            onChange={(e) => setIncludeBackgroundInRender(e.target.checked)}
          />
          Include in rendered output
        </label>
        <div className="flex items-center justify-between gap-2">
          <span className="field-label">Snap to</span>
          {/* The background snap dropdown drives what the sequencer snaps to.
              'Metronome' is a virtual method (the metronome grid); the rest
              derive a snap track from the background audio. */}
          <select
            value={bgSnapMethod}
            onChange={(e) => setBgSnapMethod(e.target.value)}
            className="field-select w-40"
          >
            {SNAP_METHODS.filter(m => m.id !== 'words' && m.id !== 'syllables').map(m => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
            <option value="metronome">Metronome</option>
          </select>
        </div>
        {bgSnapMethod === 'theta' && (
          <div className="flex items-center justify-between gap-2">
            <span className="field-label">Resonator Q</span>
            <input
              type="range" min="1" max="12" step="0.5"
              value={bgSnapQ}
              onChange={(e) => setBgSnapQ(parseFloat(e.target.value))}
              className="field-range w-40"
            />
          </div>
        )}
        {bgSnapTrack && bgSnapTrack.fSyl && (
          <div className="field-help">f_syl = {bgSnapTrack.fSyl.toFixed(2)} Hz · {bgSnapTrack.events.length} bars</div>
        )}
        <Btn onClick={() => runTempoDetection('background')} disabled={!backgroundMono}>
          <Zap size={12} className="inline mr-1" />detect tempo
        </Btn>
        <div className="pt-2 border-t border-neutral-800">
          <Btn danger onClick={() => {
            setBackground(null); setBackgroundMono(null); setBackgroundSummary(null);
            setSettingsBackground(false);
          }}>
            <Trash2 size={12} className="inline mr-1" />remove background
          </Btn>
        </div>
      </div>
    );
  };

  const autoAlignSource = async (sourceId) => {
    // Read the source live — this pass may have been queued a render or more
    // ago, so `sources` in the closure could be stale.
    const src = sourcesRef.current.find(s => s.id === sourceId);
    if (!src || !src.transcript) return;
    const provider = (typeof window !== 'undefined' && window.__retimerEmissionProvider)
      || localEmissionProvider;
    // This pass covers the transcript as it stands now: clear the dirty flag.
    // Any edit made while we run sets it again, and the finally re-aligns.
    transcriptDirtyRef.current[sourceId] = false;
    autoAlignRunningRef.current[sourceId] = true;
    setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'running', message: 'Preparing CTC model…' } }));
    try {
      // Resample to 16 kHz mono. wav2vec2-base expects 16 kHz.
      const mono = resampleLinear(src.mono, src.buffer.sampleRate, 16000);
      // Progress from the built-in provider: model download %, then inference.
      const onProgress = (p) => {
        const message = p.phase === 'download'
          ? `Loading model… ${Math.round(p.progress || 0)}%`
          : p.phase === 'infer' ? 'Running CTC alignment…'
          : 'Preparing CTC model…';
        setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'running', message } }));
      };
      const { emissions, frameRate } = await provider(mono, 16000, onProgress);
      // Use the source's snap track as the post-Viterbi cleanup target.
      const snapTrack = snapTracksBySourceId[sourceId];
      const { words: aligned, warnings } = runAutoAlign(emissions, frameRate || 50, src.transcript, snapTrack);
      // Map back to source.words shape: {t, text}. Keep aligned-end as a side
      // field for future use; the UI doesn't consume it yet.
      const words = aligned.map(w => ({ t: w.t, text: w.originalText || w.text, end: w.end, confidence: w.confidence }));
      setSources(prev => prev.map(s => s.id === sourceId ? { ...s, words } : s));
      // In speech mode, place syllable-start handles; music mode generates none.
      const speech = (src.mode ?? 'speech') !== 'music';
      if (speech) applyWordHandlesToSource(sourceId, words, 'syllable');
      const handleNote = speech ? ' · syllable handles placed' : '';
      setAutoAlignStatus(prev => ({
        ...prev,
        [sourceId]: {
          state: 'done',
          message: `Aligned ${words.length} word${words.length === 1 ? '' : 's'}${warnings.length ? ` · ${warnings.length} warning${warnings.length === 1 ? '' : 's'}` : ''}${handleNote}`,
        },
      }));
    } catch (err) {
      setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'error', message: `Auto-align failed: ${err.message}` } }));
    } finally {
      autoAlignRunningRef.current[sourceId] = false;
      // If the transcript was edited while this pass ran, the alignment just
      // produced is stale — queue another pass over the newer text.
      if (transcriptDirtyRef.current[sourceId]) scheduleAutoAlign(sourceId);
    }
  };

  // Automatic transcription: run Whisper on the source and fill in both the
  // transcript text and per-word timestamps. The user can then refine the
  // text and/or run Auto-align (CTC) for tighter word timing.
  const transcribeSource = async (sourceId) => {
    const src = sources.find(s => s.id === sourceId);
    if (!src) return;
    setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'running', message: 'Preparing transcription model…' } }));
    try {
      const mono = resampleLinear(src.mono, src.buffer.sampleRate, 16000);
      const onProgress = (p) => {
        const message = p.phase === 'download'
          ? `Loading model… ${Math.round(p.progress || 0)}%`
          : p.phase === 'infer' ? 'Transcribing…'
          : 'Preparing transcription model…';
        setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'running', message } }));
      };
      const { text, words } = await localTranscriber(mono, 16000, onProgress);
      if (!text) {
        setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'error', message: 'Transcription produced no text.' } }));
        return;
      }
      // Prefer Whisper's word timestamps; fall back to even distribution.
      const nextWords = (words && words.length)
        ? words.map(w => ({ t: w.t, text: w.text, end: w.end }))
        : distributeWords(text, 0, src.buffer.duration, []);
      setSources(prev => prev.map(s => s.id === sourceId ? { ...s, transcript: text, words: nextWords } : s));
      // In speech mode, place syllable-start handles; music mode generates none.
      const speech = (src.mode ?? 'speech') !== 'music';
      if (speech) applyWordHandlesToSource(sourceId, nextWords, 'syllable');
      const handleNote = speech ? ' · syllable handles placed' : '';
      setAutoAlignStatus(prev => ({
        ...prev,
        [sourceId]: { state: 'done', message: `Transcribed ${nextWords.length} word${nextWords.length === 1 ? '' : 's'}${handleNote}` },
      }));
    } catch (err) {
      setAutoAlignStatus(prev => ({ ...prev, [sourceId]: { state: 'error', message: `Transcription failed: ${err.message}` } }));
    }
  };

  // Auto-transcribe each source once, in the background, as soon as it loads —
  // the user can keep working with the sample while Whisper runs in its worker.
  // The ref guards against re-transcribing on later re-renders.
  const autoTranscribedRef = useRef(new Set());
  useEffect(() => {
    for (const s of sources) {
      if (!autoTranscribedRef.current.has(s.id) && !s.transcript) {
        autoTranscribedRef.current.add(s.id);
        transcribeSource(s.id);
        setSettingsSource(s.id);   // open the settings popup on load
      }
    }
  }, [sources]); // eslint-disable-line react-hooks/exhaustive-deps

  // Make the CTC pipeline available on window for dev/test/integration.
  // This isn't a security hole — it's exposing pure functions, no state.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    window.__retimerCtc = {
      forcedAlign,
      tokenizeTranscript,
      tokenSpansToWords,
      snapWordsToOnsets,
      runAutoAlign,
      WAV2VEC2_VOCAB,
    };
  }, []);

  /* ---------------- Source waveform clip selection ---------------- */

  const sourceDragStartRef = useRef(null);

  // Per-source mouse handlers. Each source's WaveformCanvas receives the
  // closure made for it; clips created via drag are tagged with that source's id.
  const makeSourceHandlers = (src) => {
    const sourceView = sourceViews[src.id] || { start: 0, end: src.buffer.duration };
    const duration = src.buffer.duration;
    return {
      onMouseDown: (e) => {
        if (e.button !== 0) return; // ignore middle/right; middle is handled by useViewport
        const r = e.currentTarget.getBoundingClientRect();
        const x = e.clientX - r.left;
        const t = sourceView.start + (x / r.width) * (sourceView.end - sourceView.start);
        if (e.shiftKey) return;
        sourceDragStartRef.current = { sourceId: src.id, t, x: e.clientX, r };
        setClipDragSelection({ sourceId: src.id, start: t, end: t });
      },
      onMouseMove: (e) => {
        if (!sourceDragStartRef.current || sourceDragStartRef.current.sourceId !== src.id) return;
        const r = sourceDragStartRef.current.r;
        const x = e.clientX - r.left;
        const t = sourceView.start + (x / r.width) * (sourceView.end - sourceView.start);
        setClipDragSelection({ sourceId: src.id, start: sourceDragStartRef.current.t, end: Math.max(0, Math.min(duration, t)) });
      },
      onMouseUp: () => {
        if (!sourceDragStartRef.current || sourceDragStartRef.current.sourceId !== src.id || !clipDragSelection) {
          sourceDragStartRef.current = null;
          setClipDragSelection(null);
          return;
        }
        const { start, end } = clipDragSelection;
        const a = Math.min(start, end), b = Math.max(start, end);
        sourceDragStartRef.current = null;
        setClipDragSelection(null);
        if (b - a > 0.05) {
          const id = newId('clip');
          const nameIndex = clips.length;
          const color = CLIP_COLORS[clips.length % CLIP_COLORS.length];
          // Seed the clip's syllable handles from the source's words (speech
          // mode only; no instances exist yet, so nothing else to reconcile).
          const sourceTimes = (src.mode ?? 'speech') !== 'music'
            ? handleAnchorsInRange(src.words, a, b, 'syllable') : [];
          // name starts as the default (labeled text, or A/B/C…); userNamed
          // flips true only when the user types a custom name.
          const name = defaultClipName({ sourceId: src.id, sourceStart: a, sourceEnd: b, nameIndex }, sources);
          const newClip = { id, name, nameIndex, userNamed: false, sourceId: src.id, sourceStart: a, sourceEnd: b, color, sourceTimes, handleOrigins: sourceTimes.map(() => 'auto'), volume: 1 };
          setClips(cs => [...cs, newClip]);
          setSelectedClipId(id);
          // Preview the clip the moment it's defined — pass the object since
          // `clips` state hasn't committed the new entry yet.
          previewClip(id, undefined, newClip);
        }
      },
      onMouseLeave: () => {
        if (sourceDragStartRef.current && sourceDragStartRef.current.sourceId === src.id) {
          sourceDragStartRef.current = null;
          setClipDragSelection(null);
        }
      },
    };
  };

  /* ---------------- Drop clip onto sequencer ---------------- */

  const onDropClipToSeq = (clipId, targetStart) => {
    const clip = clips.find(c => c.id === clipId);
    if (!clip) return;
    const natural = clip.sourceEnd - clip.sourceStart;
    // Seed stretch from clip.sourceTimes if any. The new instance starts as
    // 'custom' with targetTimes set so the curve is exactly linear — the
    // handles are present but the audio is unchanged compared to a plain
    // linear stretch. The user can then drag t_s on each handle to retime.
    const sourceTimes = clip.sourceTimes || [];
    const ds = natural;
    const dt = natural;
    const stretch = sourceTimes.length > 0
      ? { type: 'custom', targetTimes: sourceTimes.map(s => ((s - clip.sourceStart) / ds) * dt) }
      : { type: 'linear' };
    const inst = {
      id: newId('inst'),
      clipId,
      targetStart,
      targetDuration: natural,
      mode: 'scale',
      stretch,
      volume: 1,
    };
    setInstances(arr => [...arr, inst]);
    setSelectedInstanceId(inst.id);
  };

  const onInstanceMove = (id, newStart) => {
    setInstances(arr => arr.map(i => i.id === id ? { ...i, targetStart: newStart } : i));
  };
  const onInstanceResize = (id, newDuration) => {
    setInstances(arr => arr.map(i => i.id === id ? { ...i, targetDuration: newDuration } : i));
  };
  const onInstanceDelete = (id) => {
    setInstances(arr => arr.filter(i => i.id !== id));
    if (selectedInstanceId === id) setSelectedInstanceId(null);
  };
  // Variant used by shift-drag: clones in place (same targetStart) so the caller
  // can immediately move the duplicate. Returns the new instance so the drag
  // handler can rebase its drag baseline on the new id.
  const duplicateInstanceInPlace = (id) => {
    const inst = instances.find(i => i.id === id);
    if (!inst) return null;
    const newInst = {
      ...inst,
      id: newId('inst'),
      stretch: inst.stretch.type === 'linked' ? inst.stretch : { type: 'linked', refId: inst.id },
    };
    setInstances(arr => [...arr, newInst]);
    return newInst;
  };

  // Duplicate a clip — creates a new clip with the same source range, new id,
  // new name (next letter), and a fresh color. Used by shift+click on a clip
  // in the input scrubber. The duplicate doesn't auto-create an instance;
  // the user can drag it to the sequencer if they want one.
  const duplicateClipInPlace = (id) => {
    const c = clips.find(cc => cc.id === id);
    if (!c) return null;
    const nameIndex = clips.length;
    const newClip = {
      ...c,
      id: newId('clip'),
      nameIndex,
      userNamed: false,                         // a duplicate starts with a fresh default name
      name: defaultClipName({ ...c, nameIndex }, sources),
      color: CLIP_COLORS[clips.length % CLIP_COLORS.length],
      sourceTimes: [...(c.sourceTimes || [])],  // shallow-clone so future edits don't alias
      handleOrigins: [...(c.handleOrigins || [])],
    };
    setClips(arr => [...arr, newClip]);
    setSelectedClipId(newClip.id);
    return newClip;
  };

  // Keep non-custom clip names in sync with their labeled text: editing a
  // transcript, or dragging a clip's boundaries, re-derives the default name
  // (words inside the clip, else A/B/C…). Clips the user has explicitly
  // renamed (userNamed) are left alone. The `changed` guard returns the same
  // array reference when nothing moved, so this can't loop.
  useEffect(() => {
    setClips(cs => {
      let changed = false;
      const next = cs.map(c => {
        if (c.userNamed) return c;
        const desired = defaultClipName(c, sources);
        if (desired === c.name) return c;
        changed = true;
        return { ...c, name: desired };
      });
      return changed ? next : cs;
    });
  }, [sources, clips]);

  /* ---------------- Source-waveform edit handlers ----------------
     These run as the user drags clip boundaries and time handles directly on
     the source waveform. They mutate clip / instance state; "edit end" plays
     a preview so the user immediately hears the change. */

  const onClipBoundaryDrag = (clipId, side, newTime) => {
    setClips(cs => cs.map(c => {
      if (c.id !== clipId) return c;
      const clamped = Math.max(0, Math.min(sourceDuration || 0, newTime));
      if (side === 'start') return { ...c, sourceStart: Math.min(clamped, c.sourceEnd - 0.01) };
      else                  return { ...c, sourceEnd:   Math.max(clamped, c.sourceStart + 0.01) };
    }));
  };

  // Drag a t_s line in the sequencer block: updates ONE instance's targetTimes[idx].
  // Per the user's request, targetTime is NOT clamped to [0, targetDuration] — handles
  // are allowed to live past the end of a cropped sequence item; they shape the curve
  // even outside the audible window and come back into play if the instance is later
  // extended.
  const onTimeHandleTargetDrag = (instId, idx, newTargetTime) => {
    setInstances(arr => arr.map(i => {
      if (i.id !== instId || !i.stretch || i.stretch.type !== 'custom') return i;
      const targetTimes = [...(i.stretch.targetTimes || [])];
      targetTimes[idx] = newTargetTime;
      return { ...i, stretch: { type: 'custom', targetTimes } };
    }));
  };

  // Drag a t_i line in the source view: updates clip.sourceTimes[idx]. This is
  // shared across ALL instances of the clip — every instance's curve now uses
  // this new sourceTime as its k-th anchor.
  const onTimeHandleSourceDrag = (clipId, idx, newSourceTime) => {
    setClips(cs => cs.map(c => {
      if (c.id !== clipId) return c;
      const clamped = Math.max(c.sourceStart, Math.min(c.sourceEnd, newSourceTime));
      const sourceTimes = [...(c.sourceTimes || [])];
      sourceTimes[idx] = clamped;
      return { ...c, sourceTimes };
    }));
  };

  // Add a handle to a clip. The clip's sourceTimes gets a new entry (sorted
  // insertion). Each existing instance of the clip gets a parallel entry in
  // its targetTimes — placed on the instance's CURRENT curve via invertTimeMap,
  // so the addition is a no-op shape-wise. Instances later created from this
  // clip inherit the sourceTimes via the default-linear seeding in buildTimeMap.
  const onAddTimeHandleToClip = (clipId, sourceTime) => {
    const clip = clips.find(c => c.id === clipId);
    if (!clip) return;
    const ds = clip.sourceEnd - clip.sourceStart;
    if (ds <= 0) return;
    const clamped = Math.max(clip.sourceStart, Math.min(clip.sourceEnd, sourceTime));

    const oldSourceTimes = clip.sourceTimes || [];
    // Sorted insertion index
    let insertAt = oldSourceTimes.length;
    for (let i = 0; i < oldSourceTimes.length; i++) {
      if (oldSourceTimes[i] > clamped) { insertAt = i; break; }
    }
    const newSourceTimes = [...oldSourceTimes.slice(0, insertAt), clamped, ...oldSourceTimes.slice(insertAt)];

    setClips(cs => cs.map(c => {
      if (c.id !== clipId) return c;
      const og = c.handleOrigins || (c.sourceTimes || []).map(() => 'user');
      // A hand-placed handle — origin 'user', so lyric regeneration won't drop it.
      const handleOrigins = [...og.slice(0, insertAt), 'user', ...og.slice(insertAt)];
      return { ...c, sourceTimes: newSourceTimes, handleOrigins };
    }));

    setInstances(arr => arr.map(i => {
      if (i.clipId !== clipId) return i;
      const dt = i.targetDuration;
      // Compute the new entry's targetTime on the CURRENT curve (pre-add).
      // For linked or linear instances we promote to custom; otherwise we
      // invert the existing PCHIP.
      let newTargetTime;
      const mode = i.mode || 'scale';
      if (i.stretch && i.stretch.type === 'custom' && i.stretch.targetTimes && i.stretch.targetTimes.length === oldSourceTimes.length) {
        // Invert the *current* (pre-add) map for this instance.
        const currentMap = buildTimeMap(i, clip, arr, clips);
        const tCap = mode === 'crop' ? Math.min(dt, ds) : dt;
        newTargetTime = invertTimeMap(currentMap, clamped, 0, tCap);
        const oldTargetTimes = i.stretch.targetTimes;
        const newTargetTimes = [...oldTargetTimes.slice(0, insertAt), newTargetTime, ...oldTargetTimes.slice(insertAt)];
        return { ...i, stretch: { type: 'custom', targetTimes: newTargetTimes } };
      }
      // Linear / linked / missing custom: rebuild a fresh targetTimes from
      // clip.sourceTimes by linear projection. This is the natural "no-op"
      // when the prior curve was linear.
      const newTargetTimes = newSourceTimes.map(s => mode === 'crop'
        ? (s - clip.sourceStart)
        : ((s - clip.sourceStart) / ds) * dt);
      return { ...i, stretch: { type: 'custom', targetTimes: newTargetTimes } };
    }));
  };

  // Remove the k-th entry from clip.sourceTimes and the parallel entry from
  // every instance's targetTimes.
  const onRemoveTimeHandleFromClip = (clipId, idx) => {
    setClips(cs => cs.map(c => {
      if (c.id !== clipId) return c;
      const sourceTimes = (c.sourceTimes || []).filter((_, i) => i !== idx);
      const handleOrigins = (c.handleOrigins || []).filter((_, i) => i !== idx);
      return { ...c, sourceTimes, handleOrigins };
    }));
    setInstances(arr => arr.map(i => {
      if (i.clipId !== clipId || !i.stretch || i.stretch.type !== 'custom') return i;
      const targetTimes = (i.stretch.targetTimes || []).filter((_, j) => j !== idx);
      if (targetTimes.length === 0) {
        // Going back to "no anchors" — collapse to linear.
        return { ...i, stretch: { type: 'linear' } };
      }
      return { ...i, stretch: { type: 'custom', targetTimes } };
    }));
  };

  // Old per-instance handlers kept under their old names for back-compat
  // call sites; they delegate to the new clip-level functions when possible.
  const onTimeHandleDrag = (instId, idx, newSourceTime, newTargetTime) => {
    // Old API took (sourceTime, targetTime). The new model is split:
    // - sourceTime change → onTimeHandleSourceDrag (affects clip + all instances)
    // - targetTime change → onTimeHandleTargetDrag (affects this instance only)
    // We detect intent by what differs vs the current state.
    const inst = instances.find(i => i.id === instId);
    if (!inst) return;
    const clip = clips.find(c => c.id === inst.clipId);
    if (!clip) return;
    const oldSrc = (clip.sourceTimes || [])[idx];
    const oldTgt = inst.stretch && inst.stretch.type === 'custom'
      ? (inst.stretch.targetTimes || [])[idx]
      : undefined;
    if (newSourceTime !== undefined && newSourceTime !== oldSrc) onTimeHandleSourceDrag(clip.id, idx, newSourceTime);
    if (newTargetTime !== undefined && newTargetTime !== oldTgt) onTimeHandleTargetDrag(instId, idx, newTargetTime);
  };

  const onAddTimeHandle = (instId, sourceTime) => {
    // Legacy path: route through clip-level add.
    const inst = instances.find(i => i.id === instId);
    if (!inst) return;
    onAddTimeHandleToClip(inst.clipId, sourceTime);
  };

  const onRemoveTimeHandle = (instIdOrClipId, idxOrHandleId) => {
    // Legacy: identify whether arg is an instance id or a clip id.
    const inst = instances.find(i => i.id === instIdOrClipId);
    if (inst) {
      // Old call style — instId + handleId. handleId no longer exists; treat
      // idxOrHandleId as a numeric index into the parallel arrays.
      if (typeof idxOrHandleId === 'number') {
        onRemoveTimeHandleFromClip(inst.clipId, idxOrHandleId);
      }
      return;
    }
    // Otherwise treat as clipId + idx.
    onRemoveTimeHandleFromClip(instIdOrClipId, idxOrHandleId);
  };

  // Auto-focus the clip when an instance is selected — so the source view
  // immediately becomes its editor.
  useEffect(() => {
    if (!selectedInstanceId) return;
    const inst = instances.find(i => i.id === selectedInstanceId);
    if (inst && inst.clipId !== selectedClipId) setSelectedClipId(inst.clipId);
  }, [selectedInstanceId]); // eslint-disable-line react-hooks/exhaustive-deps

  /* ---------------- Instance preview (vocoded; the "play the sample") ----
     Renders ONE instance through the phase vocoder at low cost and plays it.
     This is what runs after each edit and on the spacebar shortcut when an
     instance is selected. Cheaper than a full sequence render because we run
     a single instance with smaller FFT, so it's snappy enough to feel live. */

  // Instance preview must always play the MOST RECENT request. Vocoding takes
  // long enough that a burst of edits can overlap: previewBusyRef serialises
  // them, previewPendingRef holds only the latest request that arrived while
  // busy, and the in-flight pass skips its own (now-stale) playback if a newer
  // request superseded it. State is read from the *Ref mirrors so a pass that
  // started one render ago still vocodes the current audio.
  const previewBusyRef = useRef(false);
  const previewPendingRef = useRef(null);
  const previewInstance = async (instId) => {
    if (previewBusyRef.current) {
      // A preview is mid-vocode — remember only the newest request; it runs
      // when the current pass finishes (older queued requests are discarded).
      previewPendingRef.current = instId;
      return;
    }
    previewBusyRef.current = true;
    try {
      const inst = instancesRef.current.find(i => i.id === instId);
      if (!inst) return;
      const clip = clipsRef.current.find(c => c.id === inst.clipId);
      if (!clip) return;
      const src = clip.sourceId
        ? sourcesRef.current.find(s => s.id === clip.sourceId) || sourcesRef.current[0]
        : sourcesRef.current[0];
      if (!src) return;
      const ctx = getAudioCtx();
      if (ctx.state === 'suspended') await ctx.resume();
      const sr = src.buffer.sampleRate;
      const mono = src.mono;
      const absMap = buildTimeMap(inst, clip, instancesRef.current, clipsRef.current);
      const clipStartSamp = Math.max(0, Math.floor(clip.sourceStart * sr));
      const clipEndSamp = Math.min(mono.length, Math.ceil(clip.sourceEnd * sr));
      const clipSlice = mono.subarray(clipStartSamp, clipEndSamp);
      const clipStartSec = clipStartSamp / sr;
      const relMap = (t) => absMap(t) - clipStartSec;
      const seg = await phaseVocodeMono(clipSlice, sr, relMap, inst.targetDuration, { fftSize: 1024, overlap: 4 });
      // A newer preview was requested while we vocoded — this audio is already
      // stale. Skip playing it; the pending request runs in `finally`.
      if (previewPendingRef.current !== null) return;
      stopPlayback();
      const buf = ctx.createBuffer(1, seg.length, sr);
      buf.getChannelData(0).set(seg);
      const bufSrc = ctx.createBufferSource();
      bufSrc.buffer = buf;
      const gain = ctx.createGain();
      gain.gain.value = (src.volume ?? 1) * (clip.volume ?? 1) * (inst.volume ?? 1);
      bufSrc.connect(gain).connect(ctx.destination);
      const startTime = ctx.currentTime;
      bufSrc.start(startTime);
      bufSrc.onended = () => { setPlaying(p => p === `inst:${instId}` ? null : p); };
      playbackRef.current = { sources: [bufSrc], gains: [gain], mode: `inst:${instId}`, audioStartTime: startTime, duration: inst.targetDuration, baseSec: 0 };
      setPlaying(`inst:${instId}`);
    } finally {
      previewBusyRef.current = false;
      // Run the most recent request that arrived while we were busy.
      if (previewPendingRef.current !== null) {
        const next = previewPendingRef.current;
        previewPendingRef.current = null;
        previewInstance(next);
      }
    }
  };

  // Edit-end callback fired by WaveformCanvas after a source-view edit:
  // clip boundary drag, source-side time-handle line drag, or add/remove via
  // shift+click. The user is looking at the input audio, so we preview the
  // raw clip slice — they should hear what they're trimming and which clip
  // they're working with. The sequencer's own onEditEnd separately calls
  // previewInstance (vocoded) when the user is editing on the output side.
  const onSourceEditEnd = useCallback((opts) => {
    // opts may carry { fromSourceTime } when the user dragged a t_i line.
    // Default (no opts, e.g. clip-boundary drag) plays the whole clip.
    if (selectedClipId) previewClip(selectedClipId, opts && opts.fromSourceTime);
  }, [selectedClipId, clips, sources]); // eslint-disable-line

  /* ---------------- Clip preview (plays standalone) ---------------- */

  // clipObj lets callers preview a clip that isn't in `clips` state yet — e.g.
  // a clip previewed in the same tick it's created (setClips hasn't committed).
  const previewClip = async (clipId, fromSourceTime, clipObj) => {
    const clip = clipObj || clips.find(c => c.id === clipId);
    if (!clip) return;
    const src = srcOfClip(clip);
    if (!src) return;
    if (playing === `clip:${clipId}`) {
      stopPlayback();
      return;
    }
    stopPlayback();
    const ctx = getAudioCtx();
    if (ctx.state === 'suspended') await ctx.resume();
    const buf = src.buffer;
    // Optional fromSourceTime: play only from that source-time onward, so the
    // user hears the section they're tuning when they drag a handle in the
    // input scrubber. Defaults to the start of the clip.
    const playStartSec = (fromSourceTime !== undefined && isFinite(fromSourceTime))
      ? Math.max(clip.sourceStart, Math.min(clip.sourceEnd, fromSourceTime))
      : clip.sourceStart;
    const startSample = Math.floor(playStartSec * buf.sampleRate);
    const endSample = Math.floor(clip.sourceEnd * buf.sampleRate);
    if (endSample <= startSample) return;
    const slice = ctx.createBuffer(buf.numberOfChannels, endSample - startSample, buf.sampleRate);
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const sd = buf.getChannelData(c);
      const dd = slice.getChannelData(c);
      for (let i = 0; i < dd.length; i++) dd[i] = sd[startSample + i];
    }
    const bufSrc = ctx.createBufferSource();
    bufSrc.buffer = slice;
    const gain = ctx.createGain();
    // Source × clip volume so preview matches what the rendered sequence will sound like.
    gain.gain.value = (src.volume ?? 1) * (clip.volume ?? 1);
    bufSrc.connect(gain).connect(ctx.destination);
    bufSrc.start();
    const startTime = ctx.currentTime;
    const duration = slice.duration;
    bufSrc.onended = () => { setPlaying(p => p === `clip:${clipId}` ? null : p); };
    playbackRef.current = { sources: [bufSrc], gains: [gain], mode: `clip:${clipId}`, audioStartTime: startTime, duration, baseSec: playStartSec };
    setPlaying(`clip:${clipId}`);
  };

  /* ---------------- Source playback ---------------- */

  const playSource = async (sourceId) => {
    const src = sourceId ? sources.find(s => s.id === sourceId) : sources[0];
    if (!src) return;
    const mode = `source:${src.id}`;
    if (playing === mode) { stopPlayback(); return; }
    stopPlayback();
    const ctx = getAudioCtx();
    if (ctx.state === 'suspended') await ctx.resume();
    const bufSrc = ctx.createBufferSource();
    bufSrc.buffer = src.buffer;
    const gain = ctx.createGain();
    gain.gain.value = src.volume ?? 1;
    bufSrc.connect(gain).connect(ctx.destination);
    bufSrc.start();
    const startTime = ctx.currentTime;
    bufSrc.onended = () => { setPlaying(p => p === mode ? null : p); };
    playbackRef.current = { sources: [bufSrc], gains: [gain], mode, audioStartTime: startTime, duration: src.buffer.duration, baseSec: 0 };
    setPlaying(mode);
  };

  /* ---------------- Sequence playback (rendered + optional metronome + optional background) ---------------- */

  const playSequence = async () => {
    if (!rendered) return;
    if (playing === 'sequence') { stopPlayback(); return; }
    stopPlayback();
    const ctx = getAudioCtx();
    if (ctx.state === 'suspended') await ctx.resume();
    const sr = sources[0]?.buffer.sampleRate || ctx.sampleRate;

    const nodes = [], gains = [];

    // Rendered output
    const outBuf = ctx.createBuffer(1, rendered.length, sr);
    outBuf.getChannelData(0).set(rendered);
    const outSrc = ctx.createBufferSource();
    outSrc.buffer = outBuf;
    const outGain = ctx.createGain();
    outGain.gain.value = outputGain;
    outSrc.connect(outGain).connect(ctx.destination);
    nodes.push(outSrc); gains.push(outGain);

    // Metronome — NOT layered during sequence playback because it's now baked
    // into the rendered output (see renderSequence). Preserving this branch
    // would double the click.

    // Background
    if (background && backgroundGain > 0) {
      const bSrc = ctx.createBufferSource();
      bSrc.buffer = background;
      const bGain = ctx.createGain();
      bGain.gain.value = backgroundGain;
      bSrc.connect(bGain).connect(ctx.destination);
      nodes.push(bSrc); gains.push(bGain);
    }

    const startTime = ctx.currentTime;
    for (const s of nodes) s.start(startTime);
    nodes[0].onended = () => { setPlaying(p => p === 'sequence' ? null : p); };

    playbackRef.current = {
      sources: nodes, gains, mode: 'sequence',
      audioStartTime: startTime, duration: renderedDuration, baseSec: 0,
    };
    setPlaying('sequence');
  };

  /* ---------------- Metronome standalone ---------------- */

  const playMetronomeAlone = async () => {
    if (playing === 'metronome') { stopPlayback(); return; }
    stopPlayback();
    const ctx = getAudioCtx();
    if (ctx.state === 'suspended') await ctx.resume();
    const sr = ctx.sampleRate;
    const dur = Math.max(30, sequenceDuration); // play for at least 30s
    const m = makeMetronome(sr, dur, metronome.bpm, metronome.offsetSec, metronome.subdivisions);
    const buf = ctx.createBuffer(1, m.length, sr);
    buf.getChannelData(0).set(m);
    const bufSrc = ctx.createBufferSource();
    bufSrc.buffer = buf;
    const gain = ctx.createGain();
    gain.gain.value = metronome.gain;
    bufSrc.connect(gain).connect(ctx.destination);
    bufSrc.start();
    bufSrc.onended = () => { setPlaying(p => p === 'metronome' ? null : p); };
    playbackRef.current = { sources: [bufSrc], gains: [gain], mode: 'metronome', audioStartTime: ctx.currentTime, duration: dur, baseSec: 0 };
    setPlaying('metronome');
  };

  /* ---------------- Background preview ---------------- */

  const playBackgroundAlone = async () => {
    if (!background) return;
    if (playing === 'background') { stopPlayback(); return; }
    stopPlayback();
    const ctx = getAudioCtx();
    if (ctx.state === 'suspended') await ctx.resume();
    const bSrc = ctx.createBufferSource();
    bSrc.buffer = background;
    const g = ctx.createGain();
    g.gain.value = 1;
    bSrc.connect(g).connect(ctx.destination);
    bSrc.start();
    bSrc.onended = () => { setPlaying(p => p === 'background' ? null : p); };
    playbackRef.current = { sources: [bSrc], gains: [g], mode: 'background', audioStartTime: ctx.currentTime, duration: background.duration, baseSec: 0 };
    setPlaying('background');
  };

  /* ---------------- Stop ---------------- */

  const stopPlayback = () => {
    if (playbackRef.current) {
      for (const s of playbackRef.current.sources) {
        try { s.stop(); } catch (e) {}
      }
      playbackRef.current = null;
    }
    setPlaying(null);
    setPlayheadSec(0);
  };

  /* ---------------- Playhead animation ---------------- */

  useEffect(() => {
    if (!playing) return;
    let raf = null;
    const tick = () => {
      const pb = playbackRef.current;
      if (!pb) return;
      const ctx = audioCtxRef.current;
      const elapsed = ctx.currentTime - pb.audioStartTime;
      if (elapsed >= pb.duration) {
        setPlayheadSec(pb.baseSec + pb.duration);
        return;
      }
      setPlayheadSec(pb.baseSec + elapsed);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => { if (raf) cancelAnimationFrame(raf); };
  }, [playing]);

  /* ---------------- Live metronome gain updates ---------------- */

  useEffect(() => {
    const pb = playbackRef.current;
    if (!pb || pb.mode !== 'sequence') return;
    // Metronome gain is gains[1] when on/unmuted, otherwise no metronome layer.
    // Just update output and background gains live; metronome layer requires restart.
    if (pb.gains[0]) pb.gains[0].gain.value = outputGain;
  }, [outputGain]);

  useEffect(() => {
    const pb = playbackRef.current;
    if (!pb || pb.mode !== 'sequence') return;
    // Background is the last source if present.
    const last = pb.gains[pb.gains.length - 1];
    if (last && pb.sources.length > 1 && background) last.gain.value = backgroundGain;
  }, [backgroundGain]);

  /* ---------------- Rendering ---------------- */

  // Capture the render-input signature so manual renders also update the
  // auto-render baseline. If a manual render and auto-render happen to share
  // the same signature, auto-render won't trigger a redundant pass.
  // Signature of every input that changes the rendered audio. The auto-render
  // driver re-renders whenever this differs from the last baked signature, so
  // anything that affects renderSequence()'s output MUST appear here:
  //   - per-instance: clip, timing, stretch curve, mode, volume
  //   - per-clip: source slice, t_i anchors (drive buildTimeMap), volume
  //   - per-source: identity + volume
  //   - metronome layer (gated on .on), vocoder settings
  //   - background mix (gain + opt-in + which track), see renderSequence
  // metronome.mute is deliberately absent — it silences live playback only.
  const computeRenderSig = () => JSON.stringify({
    i: instances.map(i => [i.id, i.clipId, i.targetStart, i.targetDuration, i.mode, i.volume, i.stretch]),
    c: clips.map(c => [c.id, c.sourceId, c.sourceStart, c.sourceEnd, c.volume, c.sourceTimes]),
    s: sources.map(s => [s.id, s.volume]),
    m: [metronome.bpm, metronome.offsetSec, metronome.subdivisions, metronome.gain, metronome.on],
    v: vocoderSettings,
    bg: [backgroundGain, includeBackgroundInRender, includeBackgroundInRender && background ? background.duration : 0],
  });

  const renderSequence = async () => {
    if (sources.length === 0 || instances.length === 0) return;
    const sigAtStart = computeRenderSig();
    setRendering(true);
    setRenderProgress(0);
    // Pick a render sample rate. If sources have different rates we use the
    // first source's rate and let the per-clip vocoder operate at each clip's
    // own rate, resampling on output via linear interpolation. Simpler: just
    // assume all sources share a rate (browsers normalise to the AudioContext
    // rate during decode anyway), and use sources[0].
    const sr = sources[0].buffer.sampleRate;
    const totalSec = sequenceDuration;
    const totalSamples = Math.ceil(totalSec * sr);
    const out = new Float32Array(totalSamples);

    let done = 0;
    for (const inst of instances) {
      const clip = clips.find(c => c.id === inst.clipId);
      if (!clip) { done++; continue; }
      const src = srcOfClip(clip);
      if (!src) { done++; continue; }
      // The time map returns absolute source-coordinate seconds. We feed the
      // vocoder ONLY the clip's slice of samples and shift the map into
      // clip-relative coordinates so the vocoder never reads neighbouring
      // audio across clip boundaries (see experiment 002).
      const clipSr = src.buffer.sampleRate;
      const absMap = buildTimeMap(inst, clip, instances, clips);
      const clipStartSamp = Math.max(0, Math.floor(clip.sourceStart * clipSr));
      const clipEndSamp = Math.min(src.mono.length, Math.ceil(clip.sourceEnd * clipSr));
      const clipSlice = src.mono.subarray(clipStartSamp, clipEndSamp);
      const clipStartSec = clipStartSamp / clipSr;
      const relMap = (t) => absMap(t) - clipStartSec;
      const seg = await phaseVocodeMono(
        clipSlice, clipSr, relMap, inst.targetDuration,
        {
          fftSize: vocoderSettings.fftSize,
          overlap: vocoderSettings.overlap,
          onProgress: (p) => {
            const total = (done + p) / instances.length;
            setRenderProgress(total);
          },
        }
      );
      // Per-source × per-clip × per-instance gain. Each defaults to 1.0; the
      // product is applied to every sample of this instance during the mix.
      // No compression / limiting — values above 1.0 are allowed and the user
      // can clip on purpose. (For now there's no master output gain control.)
      const gain = (src.volume ?? 1) * (clip.volume ?? 1) * (inst.volume ?? 1);
      const offset = Math.floor(inst.targetStart * sr);
      if (clipSr === sr) {
        for (let i = 0; i < seg.length; i++) {
          const idx = offset + i;
          if (idx >= 0 && idx < out.length) out[idx] += seg[i] * gain;
        }
      } else {
        const ratio = clipSr / sr;
        const outLen = Math.floor(seg.length / ratio);
        for (let i = 0; i < outLen; i++) {
          const sIdx = i * ratio;
          const i0 = Math.floor(sIdx), i1 = Math.min(seg.length - 1, i0 + 1);
          const frac = sIdx - i0;
          const v = seg[i0] * (1 - frac) + seg[i1] * frac;
          const idx = offset + i;
          if (idx >= 0 && idx < out.length) out[idx] += v * gain;
        }
      }
      done++;
      setRenderProgress(done / instances.length);
    }

    // Mix metronome into the render if it's enabled (so the downloaded wav
    // and the rendered playback waveform reflect what you hear during preview).
    // Gated on metronome.on, with its own gain. metronome.mute still silences
    // it during interactive playback but does NOT skip it from the render —
    // mute is a live-playback control, not an editorial choice.
    if (metronome.on && metronome.bpm > 0) {
      const m = makeMetronome(sr, totalSec, metronome.bpm, metronome.offsetSec, metronome.subdivisions);
      const g = metronome.gain;
      for (let i = 0; i < m.length && i < out.length; i++) out[i] += m[i] * g;
    }

    // Mix the background track into the render when the user opts in (the
    // "Include in render" toggle in the background settings). The background
    // plays from t=0 at backgroundGain; if its sample rate differs from the
    // render rate it's resampled with linear interpolation, matching the
    // per-clip resample path above.
    if (includeBackgroundInRender && backgroundMono && background && backgroundGain > 0) {
      const bgRate = background.sampleRate;
      if (bgRate === sr) {
        for (let i = 0; i < backgroundMono.length && i < out.length; i++)
          out[i] += backgroundMono[i] * backgroundGain;
      } else {
        const ratio = bgRate / sr;
        for (let i = 0; i < out.length; i++) {
          const sIdx = i * ratio;
          const i0 = Math.floor(sIdx);
          if (i0 >= backgroundMono.length - 1) break;
          const frac = sIdx - i0;
          out[i] += (backgroundMono[i0] * (1 - frac) + backgroundMono[i0 + 1] * frac) * backgroundGain;
        }
      }
    }

    // Clip-soft to [-1, 1] using tanh-style if any peaks exceed.
    let peak = 0;
    for (let i = 0; i < out.length; i++) if (Math.abs(out[i]) > peak) peak = Math.abs(out[i]);
    if (peak > 1) {
      const inv = 1 / peak;
      for (let i = 0; i < out.length; i++) out[i] *= inv;
    }

    setRendered(out);
    setRenderedSummary(computeSummary(out));
    setRenderedDuration(totalSec);
    setRendering(false);
    setRenderProgress(1);
    // Record the signature captured at the start of this render so the
    // auto-render driver below knows this state has been baked.
    lastRenderedSigRef.current = sigAtStart;
  };

  // Auto-render driver. Re-renders when the inputs differ from the last-
  // rendered signature. Coalesces edits during a render naturally: the
  // effect re-fires on rendering: true→false, sees the latest sig, and
  // runs one follow-up pass that captures everything. No timeout magic.
  useEffect(() => {
    if (!autoRender) return;
    if (rendering) return;
    if (sources.length === 0 || instances.length === 0) return;
    if (computeRenderSig() === lastRenderedSigRef.current) return;
    renderSequence();
  }, [autoRender, rendering, instances, clips, sources, metronome, vocoderSettings, backgroundGain, includeBackgroundInRender, backgroundMono]); // eslint-disable-line

  // Export state
  const [exportFormat, setExportFormat] = useState('wav-16');
  const [exporting, setExporting] = useState(null); // null | { format, progress }

  // Robust file save that works inside Claude.ai's artifact iframe sandbox.
  // The default <a download> pattern triggers a same-frame navigation to a
  // blob: URL, which the sandbox's CSP refuses (frame-src directive). Two
  // fixes here:
  //
  //   1. Try the File System Access API first (`showSaveFilePicker`). It
  //      writes via the OS save dialog without any URL navigation — entirely
  //      sidesteps the sandbox. Chrome/Edge support it; Firefox/Safari don't.
  //
  //   2. Fallback uses `target="_blank"` on the anchor and appends to the DOM
  //      before clicking. With both target=_blank and download set, the
  //      browser opens the link in a new (empty, immediately-closed) context
  //      and writes the file there, instead of trying to navigate the iframe
  //      itself to the blob URL. Deferred revokeObjectURL gives the browser
  //      time to actually read the blob.
  const triggerDownload = async (blob, filename) => {
    // 1. File System Access API.
    if (typeof window.showSaveFilePicker === 'function') {
      try {
        const handle = await window.showSaveFilePicker({ suggestedName: filename });
        const writable = await handle.createWritable();
        await writable.write(blob);
        await writable.close();
        return true;
      } catch (err) {
        if (err && err.name === 'AbortError') return false;  // user cancelled
        // Any other error: fall through to legacy path.
      }
    }
    // 2. Legacy anchor path, hardened.
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.target = '_blank';
    a.rel = 'noopener';
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    // Defer revoke so the browser has time to start the download read.
    // 30 seconds is plenty for a few hundred MB even on slow disks.
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
    return true;
  };

  const exportOutput = async () => {
    if (!rendered) return;
    const sr = sources[0]?.buffer.sampleRate || 44100;
    const format = exportFormat;
    setExporting({ format, progress: 0 });
    let blob, ext;
    try {
      if (format === 'webm-opus') {
        blob = await encodeWebMOpus(rendered, sr, (p) => setExporting(e => e && { ...e, progress: p }));
        ext  = 'webm';
      } else if (WAV_FORMATS[format]) {
        const cfg = WAV_FORMATS[format];
        blob = encodeWAVAtDepth(rendered, sr, cfg.bps, cfg.float);
        ext  = cfg.ext;
      } else {
        throw new Error(`Unknown export format: ${format}`);
      }
    } catch (err) {
      setExporting(null);
      alert(`Export failed: ${err.message}`);
      return;
    }
    try {
      await triggerDownload(blob, `retimed_sequence.${ext}`);
    } catch (err) {
      alert(`Save failed: ${err.message}`);
    } finally {
      setExporting(null);
    }
  };

  /* ---------------- Tempo detection ---------------- */

  const runTempoDetection = async (which) => {
    // which: sourceId string | 'background'
    let mono, sr;
    if (which === 'background') {
      mono = backgroundMono; sr = background?.sampleRate;
    } else {
      const s = sources.find(ss => ss.id === which);
      if (!s) return;
      mono = s.mono; sr = s.buffer.sampleRate;
    }
    if (!mono || !sr) return;
    setTempoSource(which);
    setTempoCandidates([{ pending: true }]);
    await new Promise(r => setTimeout(r, 0));
    const result = detectTempo(mono, sr);
    setTempoCandidates(result.candidates);
  };

  const applyTempoCandidate = (c) => {
    setMetronome(m => ({ ...m, bpm: c.bpm, offsetSec: c.offsetSec, on: true }));
  };

  /* ---------------- Keyboard ---------------- */

  useEffect(() => {
    const onKey = (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === ' ') {
        e.preventDefault();
        if (playing) { stopPlayback(); return; }
        // Priority for spacebar:
        //   1. Selected instance — play it retimed (so the user hears the actual sample)
        //   2. Selected clip — play raw clip slice
        //   3. Rendered sequence — play full output
        //   4. Source — play raw source
        if (selectedInstanceId) { previewInstance(selectedInstanceId); return; }
        if (selectedClipId)     { previewClip(selectedClipId); return; }
        if (rendered)           { playSequence(); return; }
        if (source)             { playSource(); return; }
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        // Multi-selection: delete every selected instance in one go.
        if (selectedInstanceIds && selectedInstanceIds.length > 0) {
          const toDelete = new Set(selectedInstanceIds);
          setInstances(arr => arr.filter(i => !toDelete.has(i.id)));
          setSelectedInstanceIds([]);
        } else if (selectedClipId) {
          setClips(cs => cs.filter(c => c.id !== selectedClipId));
          setInstances(arr => arr.filter(i => i.clipId !== selectedClipId));
          setSelectedClipId(null);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [playing, source, rendered, selectedInstanceId, selectedClipId, selectedInstanceIds]);

  /* ---------------- Render ---------------- */


  // Responsive layout (ported from micahs-colors):
  //   - desktop (md+): flex-row-reverse — the options <aside> is second in the
  //     DOM but renders on the LEFT; <main> fills the rest.
  //   - mobile / small portrait: flex-col — <main> on top, the options <aside>
  //     stacked below it at a capped height, each scrolling internally.
  // Fonts / dark base / the VT323 face are defined in src/index.css.
  return (
    <div className="flex flex-col md:flex-row-reverse h-screen overflow-hidden bg-neutral-950 text-neutral-100 font-mono">
      {/* Main pane — the content "preview window": sources, background track,
          sequencer and output stack and scroll here, divider-separated. */}
      <main className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
        {/* Input samples — scroll independently in the upper region. */}
        <div className="flex-1 overflow-y-auto overflow-x-hidden divide-y divide-neutral-800">

          {/* Sources — one panel per loaded source */}
          {sources.map((src) => {
            const playMode = `source:${src.id}`;
            return (
              <Section
                key={src.id}
                help="Drag empty area to define a clip · Click a clip to focus & preview it · Click the focused clip to add a time handle at that point · Shift+click a clip to duplicate · Drag clip edges to trim · Drag a t_i line to retime input · Double-click a t_i line to remove it · Drag a clip out to add to sequencer · Scroll to zoom · Middle-drag or shift+scroll to pan. Snap, mode, transcript and delete are in the settings popup (gear)."
                title={
                  <span className="flex items-center gap-2">
                    <span className="inline-block w-2 h-4" style={{ background: src.color }} />
                    <input
                      type="text"
                      value={src.name}
                      onChange={(e) => renameSource(src.id, e.target.value)}
                      onClick={(e) => e.stopPropagation()}
                      className="bg-transparent border-b border-transparent hover:border-neutral-700 focus:border-neutral-500 outline-hidden font-mono text-sm py-0.5 normal-case tracking-normal text-neutral-200"
                      style={{ minWidth: '6em', width: `${Math.max(6, src.name.length + 1)}ch`, color: src.color }}
                    />
                  </span>
                }
                icon={Music}
                right={
                  <div className="flex items-stretch gap-1">
                    <Btn onClick={() => playSource(src.id)} active={playing === playMode} title="Preview source">
                      {playing === playMode ? <Pause size={12}/> : <Play size={12}/>}
                    </Btn>
                    <Btn onClick={() => setSettingsSource(src.id)} title="Source settings">
                      <Settings size={12} />
                    </Btn>
                  </div>
                }
              >
                {renderSourceScrubber(src)}
              </Section>
            );
          })}

          {/* Add-source drop zone (always visible; lets the user add more) */}
          <Section title={sources.length === 0 ? 'Source' : 'Add another source'} icon={sources.length === 0 ? Music : Plus}>
            <FileDropZone onFile={(f) => loadAudioFile(f, 'source')}>
              <div className={`border-2 border-dashed text-center ${sources.length === 0 ? 'border-neutral-700 p-12' : 'border-neutral-800 p-4'}`}>
                <Upload size={sources.length === 0 ? 32 : 18} className="mx-auto mb-2 text-neutral-600" />
                <div className="text-sm text-neutral-400">
                  {sources.length === 0 ? 'Drop an audio or video file here, or' : 'Drop another file to add a source, or'}
                </div>
                <label className="inline-block mt-2 px-3 py-1 bg-neutral-800 hover:bg-neutral-700 cursor-pointer text-sm">
                  Choose file
                  <input type="file" accept="audio/*,video/*,.mp4,.m4v,.mov,.webm,.mkv,.avi,.ogv,.3gp" className="hidden" onChange={(e) => e.target.files[0] && loadAudioFile(e.target.files[0], 'source')} />
                </label>
                {sources.length === 0 && (
                  <div className="text-[10px] text-neutral-600 mt-3">audio: wav, mp3, ogg, flac, m4a · video: mp4, mov, webm — audio is extracted</div>
                )}
                {mediaLoading && mediaLoading.target === 'source' && (
                  <div className="mt-3 text-xs text-neutral-300">
                    {mediaLoading.mode === 'slow'
                      ? <>Extracting audio from video (real time): {(mediaLoading.progress * 100).toFixed(0)}%</>
                      : <>Decoding {mediaLoading.fileName}…</>}
                  </div>
                )}
                {mediaError && mediaError.target === 'source' && (
                  <div className="mt-3 text-xs text-neutral-300">{mediaError.message}</div>
                )}
              </div>
            </FileDropZone>
          </Section>
        </div>

        {/* Background / Sequencer / Output — pinned to the bottom of the
            screen at a capped height, scrolling internally if needed. */}
        <div className="flex-shrink-0 max-h-[58%] overflow-y-auto overflow-x-hidden divide-y divide-neutral-800 border-t border-neutral-700">

          {/* Background */}
          <Section title="Background Track" icon={Music} help="An optional reference track played alongside the output — useful for locking the retimed sequence to an existing song or beat. It has its own snap method and gain, and can optionally be mixed into the rendered output (see its settings)." right={
            background ? (
              <div className="flex items-stretch gap-1">
                <Btn onClick={playBackgroundAlone} active={playing === 'background'} title="Preview background">
                  {playing === 'background' ? <Pause size={12}/> : <Play size={12}/>}
                </Btn>
                <Btn onClick={() => setSettingsBackground(true)} title="Background settings">
                  <Settings size={12} />
                </Btn>
              </div>
            ) : null
          }>
            <FileDropZone onFile={(f) => loadAudioFile(f, 'background')}>
              {!background ? (
                <div className="border-2 border-dashed border-neutral-800 p-6 text-center">
                  <div className="text-xs text-neutral-500">Optional reference track (audio or video) — drop here</div>
                  <label className="inline-block mt-2 px-3 py-1 bg-neutral-800 hover:bg-neutral-700 cursor-pointer text-xs">
                    Choose file
                    <input type="file" accept="audio/*,video/*,.mp4,.m4v,.mov,.webm,.mkv,.avi,.ogv,.3gp" className="hidden" onChange={(e) => e.target.files[0] && loadAudioFile(e.target.files[0], 'background')} />
                  </label>
                  {mediaLoading && mediaLoading.target === 'background' && (
                    <div className="mt-3 text-[11px] text-neutral-300">
                      {mediaLoading.mode === 'slow'
                        ? <>Extracting audio (real time): {(mediaLoading.progress * 100).toFixed(0)}%</>
                        : <>Decoding {mediaLoading.fileName}…</>}
                    </div>
                  )}
                  {mediaError && mediaError.target === 'background' && (
                    <div className="mt-3 text-[11px] text-neutral-300">{mediaError.message}</div>
                  )}
                </div>
              ) : (
                <>
                  {/* Background's ruler + waveform share the sequencer's
                      view (pan/zoom), so the reference track and the
                      sequence stay aligned visually. The waveform itself
                      is still drawn against the background's own duration
                      — we just window it through `seqView`. */}
                  <Ruler view={seqView} durationSec={Math.max(backgroundDuration, seqView.end)} />
                  <WaveformCanvas
                    summary={backgroundSummary}
                    color="#a3a3a3"
                    height={60}
                    view={seqView}
                    setView={setSeqView}
                    durationLimit={Infinity}
                    durationSec={backgroundDuration}
                    playheadSec={playing === 'sequence' || playing === 'background' ? playheadSec : null}
                    snapTrack={bgSnapTrack}
                  />
                </>
              )}
            </FileDropZone>
          </Section>

          {/* Sequencer */}
          <Section title="Sequencer" icon={Crosshair} help="Click a block to select & play · Shift+click to duplicate · Ctrl/Cmd+click to multi-select · Drag empty space to group-select (Shift/Ctrl/Cmd to add) · Drag block to move (whole selection moves together) · Drag right edge to stretch · Drag a t_s line to retime output · Double-click a line to remove · Scroll to zoom · Middle-drag or shift+scroll to pan · Time handles are added in the input scrubber only" right={
            <div className="flex items-center gap-2">
              <Btn onClick={() => setSeqView({ start: 0, end: sequenceDuration })}>
                fit
              </Btn>
              <span className="text-xs text-neutral-500 font-mono">
                length: {formatTime(sequenceDuration)} · {instances.length} clip{instances.length === 1 ? '' : 's'}
              </span>
            </div>
          }>
            <Ruler view={seqView} durationSec={Math.max(sequenceDuration, seqView.end)} />
            <Sequencer
              totalDuration={sequenceDuration}
              view={seqView}
              setView={setSeqView}
              durationLimit={Infinity}
              instances={instances}
              clips={clips}
              sources={sources}
              selectedInstanceId={selectedInstanceId}
              selectedInstanceIds={selectedInstanceIds}
              setSelectedInstanceId={setSelectedInstanceId}
              setSelectedInstanceIds={setSelectedInstanceIds}
              metronome={metronome}
              metronomeSnap={metronomeSnap}
              playheadSec={playing === 'sequence' ? playheadSec : null}
              onInstanceMove={onInstanceMove}
              onInstanceResize={onInstanceResize}
              onInstanceDelete={onInstanceDelete}
              onInstanceDuplicate={duplicateInstanceInPlace}
              onDropClip={onDropClipToSeq}
              onTimeHandleDrag={onTimeHandleDrag}
              onAddTimeHandle={onAddTimeHandle}
              onRemoveTimeHandle={onRemoveTimeHandle}
              onEditEnd={(instId) => previewInstance(instId)}
              onDuplicateInstance={duplicateInstanceInPlace}
              onToggleSelectInstance={toggleSelectedInstanceId}
              onPlayInstance={(id) => previewInstance(id)}
              height={130}
              bgSnapTrack={bgSnapTrack}
            />
          </Section>

          {/* Output / preview pane */}
          {instances.length > 0 && (
            <Section title="Output" icon={Activity} help="The rendered output. Play it, open settings (render / format / vocoder), or export it." right={
              <div className="flex items-stretch gap-1">
                <Btn onClick={exportOutput} disabled={!rendered || !!exporting} title="Export the rendered output">
                  {exporting ? (
                    <><Loader2 size={11} className="animate-spin inline mr-1" />{(exporting.progress * 100).toFixed(0)}%</>
                  ) : (
                    <><Download size={12} className="inline mr-1" />export</>
                  )}
                </Btn>
                <Btn onClick={playSequence} disabled={!rendered} active={playing === 'sequence'} title="Play the rendered output">
                  {playing === 'sequence' ? <Pause size={12}/> : <Play size={12}/>}
                </Btn>
                <Btn onClick={() => setSettingsOutput(true)} title="Output settings — render, format, vocoder">
                  <Settings size={12}/>
                </Btn>
              </div>
            }>
              {/* Output-generation progress — always present (even at 0%) so
                  the waveform below never jumps as rendering starts/stops. */}
              <div className="h-1 bg-neutral-800 mb-2">
                <div
                  className="h-1 bg-neutral-300 transition-[width] duration-150"
                  style={{ width: `${(rendering ? renderProgress : rendered ? 1 : 0) * 100}%` }}
                />
              </div>
              {rendered && renderedSummary ? (
                <WaveformCanvas
                  summary={renderedSummary}
                  color="#22d3ee"
                  height={80}
                  view={seqView}
                  durationSec={renderedDuration}
                  playheadSec={playing === 'sequence' ? playheadSec : null}
                />
              ) : !rendering && (
                // Empty state: big affordances so the user can't miss them.
                <div className="py-3 flex flex-col items-center gap-2">
                  <div className="text-[11px] text-neutral-500 italic">No output yet.</div>
                  <div className="flex items-center gap-2">
                    <Btn
                      onClick={renderSequence}
                      disabled={rendering || sources.length === 0 || instances.length === 0}
                      title="Render once now"
                    >
                      <Zap size={12} className="inline mr-1"/>Render now
                    </Btn>
                    <span className="text-[10px] text-neutral-500">or</span>
                    <Btn
                      onClick={() => setAutoRender(a => !a)}
                      active={autoRender}
                      title="Toggle auto-render"
                    >
                      <Activity size={12} className="inline mr-1"/>Auto-render after edits
                    </Btn>
                  </div>
                </div>
              )}
            </Section>
          )}
        </div>
      </main>

      {/* Options sidebar — a distinct slab on the left (micahs-colors layout).
          A fixed-width header carries the app title + transport; the options
          panels scroll below it, divider-separated. */}
      <aside className="w-full md:w-[320px] flex-shrink-0 min-h-0 max-h-[45vh] md:max-h-none flex flex-col border-t md:border-t-0 md:border-r border-neutral-800 bg-neutral-900 shadow-2xl z-10 overflow-hidden">
        <div className="flex items-center justify-between gap-2 flex-shrink-0 px-3 py-2 border-b border-neutral-800">
          <div className="flex items-baseline gap-2 min-w-0">
            <h1 className="app-title truncate">
              Micah's Dubs
            </h1>
          </div>
          <div className="flex items-center gap-2 flex-shrink-0">
            {playing && (
              <span className="text-xs text-neutral-300">▶ {playing}</span>
            )}
            <Btn onClick={stopPlayback} disabled={!playing}>
              <Square size={12} className="inline mr-1" />stop
            </Btn>
          </div>
        </div>
        <div className="flex-1 overflow-y-auto overflow-x-hidden divide-y divide-neutral-800">

          {/* Mixer — every level in one place. Each label sits above its
              slider so the slider can span the full pane width; a source's
              clips are nested (indented) beneath it. */}
          <Section title="Mixer" icon={Volume2}>
            <div className="space-y-2">
              {sources.length === 0 && !background && (
                <div className="field-help">Load a sample to mix.</div>
              )}
              {sources.map(s => (
                <div key={s.id} className="space-y-1">
                  <span className="field-label truncate block" style={{ color: s.color }}>{s.name}</span>
                  <input
                    type="range" min="0" max="2" step="0.01"
                    value={s.volume ?? 1}
                    onChange={(e) => setSources(arr => arr.map(x => x.id === s.id ? { ...x, volume: parseFloat(e.target.value) } : x))}
                    className="field-range"
                    title={`${s.name} volume (${(s.volume ?? 1).toFixed(2)}×)`}
                  />
                  {clips.filter(c => c.sourceId === s.id).map(c => (
                    <div key={c.id} className="pl-3 space-y-0.5">
                      <span className="field-help truncate block" style={{ color: c.color }}>{c.name}</span>
                      <input
                        type="range" min="0" max="2" step="0.01"
                        value={c.volume ?? 1}
                        onChange={(e) => setClips(cs => cs.map(x => x.id === c.id ? { ...x, volume: parseFloat(e.target.value) } : x))}
                        className="field-range"
                        title={`${c.name} volume (${(c.volume ?? 1).toFixed(2)}×)`}
                      />
                    </div>
                  ))}
                </div>
              ))}
              {background && (
                <div className="space-y-1">
                  <span className="field-label block">Background</span>
                  <input
                    type="range" min="0" max="2" step="0.01"
                    value={backgroundGain}
                    onChange={(e) => setBackgroundGain(parseFloat(e.target.value))}
                    className="field-range"
                    title={`Background volume (${backgroundGain.toFixed(2)}×)`}
                  />
                </div>
              )}
              <div className="space-y-1">
                <span className="field-label block">Metronome</span>
                <input
                  type="range" min={0} max={2} step={0.01}
                  value={metronome.gain}
                  onChange={(e) => setMetronome(m => ({ ...m, gain: parseFloat(e.target.value) }))}
                  className="field-range"
                  title={`Metronome volume (${metronome.gain.toFixed(2)}×)`}
                />
              </div>
              <div className="space-y-1">
                <span className="field-label block">Output</span>
                <input
                  type="range" min={0} max={2} step={0.01}
                  value={outputGain}
                  onChange={(e) => setOutputGain(parseFloat(e.target.value))}
                  className="field-range"
                  title={`Output volume (${outputGain.toFixed(2)}×)`}
                />
              </div>
            </div>
          </Section>

          {/* Clip palette */}
          <Section title="Clips" icon={Music}>
            <ClipPalette
              clips={clips}
              selectedClipId={selectedClipId}
              onSelect={setSelectedClipId}
              onRename={(id, name) => setClips(cs => cs.map(c => {
                if (c.id !== id) return c;
                // A non-blank entry is a custom name; clearing the field
                // reverts the clip to its default (labeled text / A,B,C…).
                return (name || '').trim()
                  ? { ...c, name, userNamed: true }
                  : { ...c, userNamed: false, name: defaultClipName({ ...c, userNamed: false }, sources) };
              }))}
              onDelete={(id) => {
                setClips(cs => cs.filter(c => c.id !== id));
                setInstances(arr => arr.filter(i => i.clipId !== id));
                if (selectedClipId === id) setSelectedClipId(null);
              }}
              onChangeVolume={(id, v) => setClips(cs => cs.map(c => c.id === id ? { ...c, volume: v } : c))}
              sources={sources}
              onPreview={previewClip}
              previewingClipId={playing && playing.startsWith('clip:') ? playing.slice(5) : null}
            />
          </Section>

          {/* Tempo candidates */}
          {tempoCandidates.length > 0 && (() => {
            const label = tempoSource === 'background'
              ? 'background'
              : (sources.find(s => s.id === tempoSource)?.name || 'source');
            return (
            <Section title={`Tempo Candidates (${label})`} icon={Zap} right={
              <Btn onClick={() => setTempoCandidates([])}><X size={10} /></Btn>
            }>
              {tempoCandidates[0]?.pending ? (
                <div className="text-xs text-neutral-400 flex items-center gap-2">
                  <Loader2 size={12} className="animate-spin" /> Detecting...
                </div>
              ) : (
                <div className="space-y-1">
                  {tempoCandidates.map((c, i) => (
                    <button
                      key={i}
                      onClick={() => applyTempoCandidate(c)}
                      className="w-full text-left p-2 bg-neutral-800 hover:bg-neutral-700 text-xs font-mono"
                    >
                      <div className="flex justify-between">
                        <span className="text-neutral-300">{c.bpm.toFixed(2)} BPM</span>
                        <span className="text-neutral-500">#{i + 1}</span>
                      </div>
                      <div className="text-neutral-400 text-[10px]">
                        offset {(c.offsetSec * 1000).toFixed(0)}ms · prom {c.prominence.toFixed(2)}
                      </div>
                    </button>
                  ))}
                  <div className="field-help mt-2">
                    Pick a candidate to set the metronome. Octave-ambiguous matches are normal — preview by ear.
                  </div>
                </div>
              )}
            </Section>
            );
          })()}
          <Section title="Metronome" icon={Magnet}>
            <div className="space-y-2">
              {/* Two buttons: include the metronome in the render, and listen. */}
              <div className="flex items-stretch gap-1">
                <Btn className="flex-1" onClick={() => setMetronome(m => ({ ...m, on: !m.on }))} active={metronome.on} title="Include the metronome in the rendered output">
                  render to output
                </Btn>
                <Btn className="flex-1 flex items-center justify-center" onClick={playMetronomeAlone} active={playing === 'metronome'} title="Listen to the metronome">
                  {playing === 'metronome' ? <Pause size={11}/> : <Play size={11}/>}<span className="ml-1">listen</span>
                </Btn>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="field-label">BPM</span>
                <input
                  type="number"
                  value={metronome.bpm.toFixed(2)}
                  step={0.1}
                  onChange={(e) => setMetronome(m => ({ ...m, bpm: parseFloat(e.target.value) || 0 }))}
                  className="field-input w-24"
                />
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="field-label">Offset (ms)</span>
                <input
                  type="number"
                  value={Math.round(metronome.offsetSec * 1000)}
                  step={1}
                  onChange={(e) => setMetronome(m => ({ ...m, offsetSec: (parseFloat(e.target.value) || 0) / 1000 }))}
                  className="field-input w-24"
                />
              </div>
              <div>
                <span className="field-label block mb-1">Subdivisions</span>
                <div className="grid grid-cols-4 gap-1">
                  {[
                    { v: 1, label: '♩ 1' },
                    { v: 2, label: '♫ 2' },
                    { v: 3, label: '3' },
                    { v: 4, label: '4' },
                    { v: 6, label: '6' },
                    { v: 8, label: '8' },
                    { v: 16, label: '16' },
                  ].map(({ v, label }) => (
                    <Btn
                      key={v}
                      className="w-full"
                      onClick={() => setMetronome(m => ({ ...m, subdivisions: v }))}
                      active={metronome.subdivisions === v}
                      title={`${v} per beat`}
                    >
                      {label}
                    </Btn>
                  ))}
                </div>
              </div>
            </div>
          </Section>
        </div>
      </aside>

      {/* Settings popup — everything but the scrubber for the active source. */}
      {settingsSource && (() => {
        const src = sources.find(s => s.id === settingsSource);
        if (!src) return null;
        return (
          <Modal title={`${src.name} — settings`} onClose={() => setSettingsSource(null)}>
            {renderSourceSettings(src)}
          </Modal>
        );
      })()}

      {/* Output settings popup — render options, export format, vocoder. */}
      {settingsOutput && (
        <Modal title="Output settings" onClose={() => setSettingsOutput(false)}>
          <div className="space-y-3">
            <div className="flex items-center gap-1">
              <Btn
                onClick={renderSequence}
                disabled={rendering || sources.length === 0 || instances.length === 0}
                title="Render the sequence now"
              >
                {rendering ? (
                  <><Loader2 size={11} className="animate-spin inline mr-1"/>{(renderProgress * 100).toFixed(0)}%</>
                ) : (
                  <><Zap size={11} className="inline mr-1"/>render now</>
                )}
              </Btn>
              <Btn
                onClick={() => setAutoRender(a => !a)}
                active={autoRender}
                title="Auto-render after every edit"
              >
                <Activity size={11} className="inline mr-1"/>auto-render
              </Btn>
            </div>
            <div className="flex items-center justify-between">
              <span className="field-label">Export format</span>
              <select
                value={exportFormat}
                onChange={(e) => setExportFormat(e.target.value)}
                className="field-select normal-case tracking-normal w-40"
              >
                {Object.entries(WAV_FORMATS).map(([k, v]) => (
                  <option key={k} value={k}>{v.label}</option>
                ))}
                <option value="webm-opus">WebM Opus (real-time)</option>
              </select>
            </div>
            <div className="flex items-center justify-between">
              <span className="field-label">FFT size</span>
              <select
                value={vocoderSettings.fftSize}
                onChange={(e) => setVocoderSettings(v => ({ ...v, fftSize: parseInt(e.target.value) }))}
                className="field-select w-24"
              >
                {[512, 1024, 2048, 4096, 8192].map(n => <option key={n} value={n}>{n}</option>)}
              </select>
            </div>
            <div className="flex items-center justify-between">
              <span className="field-label">Overlap</span>
              <select
                value={vocoderSettings.overlap}
                onChange={(e) => setVocoderSettings(v => ({ ...v, overlap: parseInt(e.target.value) }))}
                className="field-select w-24"
              >
                {[2, 4, 8, 16].map(n => <option key={n} value={n}>{n}×</option>)}
              </select>
            </div>
          </div>
        </Modal>
      )}

      {/* Background-track settings popup. */}
      {settingsBackground && background && (
        <Modal title="Background track — settings" onClose={() => setSettingsBackground(false)}>
          {renderBackgroundSettings()}
        </Modal>
      )}
    </div>
  );
}
