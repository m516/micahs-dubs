/**
 * CTC forced alignment — the pure algorithmic core.
 *
 * Given a CTC emission tensor (log-probabilities from wav2vec2, produced by
 * src/speech/) and a transcript, this recovers per-word timestamps via the
 * standard torchaudio.functional.forced_align Viterbi algorithm. It also
 * derives syllable splits (Liang hyphenation) and turns word/syllable starts
 * into time-handle anchors.
 *
 * No React, no model loading, no DOM — all functions here are pure, which is
 * why this lives in its own module (and is exercised directly by the Node
 * experiment in .experiments/speech-verify/).
 */
import { hyphenateSync } from 'hyphen/en-us/index.js';

export const WAV2VEC2_VOCAB = {
  size: 32,
  blankId: 0,
  wordBoundaryId: 4,
  // Built lazily on first use to avoid running at module-eval time.
  _charToId: null,
};

// The real wav2vec2-base-960h vocabulary (from the model's vocab.json) is
// FREQUENCY-ordered, not alphabetical: 'E' is id 5, 'T' is 6, 'A' is 7, and
// the apostrophe is 27. A naive A=5..Z=30 layout silently misaligns every
// token, so the IDs below are transcribed verbatim from vocab.json. If you
// swap in a different CTC model, regenerate this map from its vocab.json.
export const WAV2VEC2_CHAR_IDS = {
  '<pad>': 0, '<s>': 1, '</s>': 2, '<unk>': 3, '|': 4,
  E: 5, T: 6, A: 7, O: 8, N: 9, I: 10, H: 11, S: 12, R: 13, D: 14,
  L: 15, U: 16, M: 17, W: 18, C: 19, F: 20, G: 21, Y: 22, P: 23,
  B: 24, V: 25, K: 26, "'": 27, X: 28, J: 29, Q: 30, Z: 31,
};

function _wav2vec2CharToId() {
  if (WAV2VEC2_VOCAB._charToId) return WAV2VEC2_VOCAB._charToId;
  const m = new Map(Object.entries(WAV2VEC2_CHAR_IDS));
  WAV2VEC2_VOCAB._charToId = m;
  return m;
}

// CTC forced alignment. emissions is a Float32Array of [T*V] log-probs
// (row-major). Returns { paths: [{tokenIdx, tokenId, start, end, score}],
// totalScore }. Uses the standard extended-sequence trellis (blank, t0,
// blank, t1, ..., blank) which correctly handles repeated characters —
// the doc's simplified recurrence would collapse "LL" to one frame span.
export function forcedAlign(emissions, tokens, vocab) {
  const NEG_INF = -1e18;
  const T = Math.floor(emissions.length / vocab.size);
  const V = vocab.size;
  const N = tokens.length;
  if (N === 0) return { paths: [], totalScore: 0 };
  if (T < N) {
    return { paths: tokens.map((_, i) => ({ tokenIdx: i, tokenId: tokens[i], start: -1, end: -1, score: NEG_INF })), totalScore: NEG_INF };
  }
  const blank = vocab.blankId;
  const M = 2 * N + 1;
  const ext = new Int32Array(M);
  for (let j = 0; j < N; j++) { ext[2*j] = blank; ext[2*j + 1] = tokens[j]; }
  ext[M - 1] = blank;
  const tr = new Float64Array(T * M).fill(NEG_INF);
  const bp = new Int8Array(T * M);
  tr[0] = emissions[blank];
  if (M > 1) tr[1] = emissions[ext[1]];
  for (let t = 1; t < T; t++) {
    const tRow = t * M;
    const tPrev = (t - 1) * M;
    const e = t * V;
    for (let j = 0; j < M; j++) {
      const emitLP = emissions[e + ext[j]];
      let best = tr[tPrev + j];
      let bestSrc = 0;
      if (j >= 1) {
        const cand = tr[tPrev + (j - 1)];
        if (cand > best) { best = cand; bestSrc = 1; }
      }
      if (j >= 2 && ext[j - 1] === blank && ext[j] !== ext[j - 2]) {
        const cand = tr[tPrev + (j - 2)];
        if (cand > best) { best = cand; bestSrc = 2; }
      }
      tr[tRow + j] = best + emitLP;
      bp[tRow + j] = bestSrc;
    }
  }
  const finalA = tr[(T - 1) * M + (M - 1)];
  const finalB = M >= 2 ? tr[(T - 1) * M + (M - 2)] : NEG_INF;
  const totalScore = Math.max(finalA, finalB);
  let j = (finalA >= finalB) ? (M - 1) : (M - 2);
  const cellAt = new Int16Array(T);
  cellAt[T - 1] = j;
  for (let t = T - 1; t > 0; t--) {
    const src = bp[t * M + j];
    j = j - src;
    cellAt[t - 1] = j;
  }
  const paths = new Array(N);
  for (let k = 0; k < N; k++) {
    let start = -1, end = -1, scoreSum = 0, scoreCount = 0;
    for (let t = 0; t < T; t++) {
      if (cellAt[t] === 2 * k + 1) {
        if (start < 0) start = t;
        end = t;
        scoreSum += emissions[t * V + tokens[k]];
        scoreCount++;
      }
    }
    paths[k] = {
      tokenIdx: k, tokenId: tokens[k], start, end,
      score: scoreCount > 0 ? scoreSum / scoreCount : NEG_INF,
    };
  }
  return { paths, totalScore };
}

export function tokenizeTranscript(text, vocab = WAV2VEC2_VOCAB) {
  const charToId = _wav2vec2CharToId();
  const words = [];
  const tokens = [];
  const warnings = [];
  const upper = (text || '').toUpperCase();
  const wordStrs = upper.split(/[\s/]+/).filter(Boolean);
  for (let w = 0; w < wordStrs.length; w++) {
    const wstr = wordStrs[w];
    const tokenStart = tokens.length;
    let kept = '';
    for (const ch of wstr) {
      const id = charToId.get(ch);
      if (id === undefined || id === vocab.blankId || id === vocab.wordBoundaryId) {
        warnings.push(`unsupported char '${ch}' in '${wstr}'`);
        continue;
      }
      tokens.push(id);
      kept += ch;
    }
    if (kept.length === 0) {
      warnings.push(`word '${wstr}' resolved to empty after vocab filtering`);
      continue;
    }
    words.push({ idx: w, text: kept, tokenStart, tokenEnd: tokens.length, originalText: wstr });
    if (w < wordStrs.length - 1) tokens.push(vocab.wordBoundaryId);
  }
  return { tokens, words, warnings };
}

export function tokenSpansToWords(alignedTokens, words, frameRate, startSec = 0) {
  return words.map(w => {
    let start = -1, end = -1, scoreSum = 0, scoreCount = 0;
    for (let k = w.tokenStart; k < w.tokenEnd; k++) {
      const a = alignedTokens[k];
      if (!a || a.start < 0) continue;
      if (start < 0 || a.start < start) start = a.start;
      if (a.end > end) end = a.end;
      scoreSum += a.score;
      scoreCount++;
    }
    return {
      t: start >= 0 ? startSec + start / frameRate : startSec,
      end: end >= 0 ? startSec + end / frameRate : startSec,
      text: w.text,
      confidence: scoreCount > 0 ? scoreSum / scoreCount : -Infinity,
      originalText: w.originalText,
    };
  });
}

// Confidence-weighted snap-to-onset cleanup. For each aligned word, find
// the nearest SnapTrack event within 1/(2·f_syl). Linear-blend the word's
// time toward the event by the event's confidence c. No magic thresholds.
export function snapWordsToOnsets(words, snapTrack, opts = {}) {
  if (!snapTrack || !snapTrack.events || snapTrack.events.length === 0) return words;
  const fSyl = snapTrack.fSyl;
  if (!fSyl || fSyl <= 0) return words;
  const maxDist = opts.maxDistSec ?? (1 / (2 * fSyl));
  const events = snapTrack.events;
  return words.map(w => {
    let lo = 0, hi = events.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (events[mid].t < w.t) lo = mid + 1; else hi = mid;
    }
    let best = null;
    for (const idx of [lo - 1, lo]) {
      if (idx < 0 || idx >= events.length) continue;
      const d = Math.abs(events[idx].t - w.t);
      if (d > maxDist) continue;
      if (!best || d < best.d) best = { d, ev: events[idx] };
    }
    if (!best) return w;
    const c = Math.max(0, Math.min(1, best.ev.c ?? 0));
    return { ...w, t: w.t * (1 - c) + best.ev.t * c };
  });
}

// End-to-end alignment given precomputed emissions. The caller produces
// emissions via their own model-loading code; this consumes them.
//
//   emissions: Float32Array of [T*V] log-probs, V = vocab.size (32 for w2v2)
//   frameRate: emission frame rate in Hz (50 for wav2vec2-base @ 16kHz)
//   transcript: string
//   snapTrack: optional, for post-Viterbi cleanup
//
// Returns [{t, end, text, confidence, originalText}] in source seconds.
export function runAutoAlign(emissions, frameRate, transcript, snapTrack = null) {
  const { tokens, words, warnings } = tokenizeTranscript(transcript);
  if (tokens.length === 0) return { words: [], warnings: [...warnings, 'transcript is empty'] };
  const { paths, totalScore } = forcedAlign(emissions, tokens, WAV2VEC2_VOCAB);
  let aligned = tokenSpansToWords(paths, words, frameRate);
  if (snapTrack) aligned = snapWordsToOnsets(aligned, snapTrack);
  return { words: aligned, warnings, totalScore };
}

// Clamp, sort and de-duplicate a list of source-time positions to [start,end].
export function dedupeSortedInRange(times, start, end) {
  const eps = 1e-4;
  const xs = times
    .filter(t => typeof t === 'number' && isFinite(t) && t >= start - eps && t <= end + eps)
    .map(t => Math.max(start, Math.min(end, t)))
    .sort((a, b) => a - b);
  const out = [];
  for (const x of xs) if (out.length === 0 || x - out[out.length - 1] > eps) out.push(x);
  return out;
}

// Source-time positions of the start of each word inside [start, end]. Used to
// turn a transcript into time-handle anchors on a clip.
export function wordStartsInRange(words, start, end) {
  if (!words || words.length === 0) return [];
  return dedupeSortedInRange(words.map(w => w.t), start, end);
}

// Split an English word into syllables using Liang hyphenation patterns
// (hyphenateSync inserts U+00AD soft hyphens at break points). Hyphenation
// points track syllable boundaries closely enough for draggable handles
// ("wizard" -> ["wiz","ard"]). Returns [word] when no break is found.
export function syllabifyWord(word) {
  const clean = (word || '').trim();
  if (!clean) return [];
  try {
    const parts = hyphenateSync(clean).split('­').filter(Boolean);
    return parts.length ? parts : [clean];
  } catch {
    return [clean];
  }
}

// Source-time positions of the start of each syllable inside [start, end].
// Each word's span is split across its syllables in proportion to their
// letter counts; a word's span runs from its start to its aligned end (or, if
// no end is known, to the next word's start).
export function syllableStartsInRange(words, start, end) {
  if (!words || words.length === 0) return [];
  const sorted = words
    .filter(w => w && typeof w.t === 'number' && isFinite(w.t))
    .slice()
    .sort((a, b) => a.t - b.t);
  const starts = [];
  for (let i = 0; i < sorted.length; i++) {
    const w = sorted[i];
    const syls = syllabifyWord(w.text);
    if (syls.length <= 1) { starts.push(w.t); continue; }
    let wEnd = (typeof w.end === 'number' && w.end > w.t) ? w.end
      : (i + 1 < sorted.length ? sorted[i + 1].t : w.t);
    const lens = syls.map(s => Math.max(1, s.length));
    const total = lens.reduce((a, b) => a + b, 0);
    let acc = 0;
    for (let k = 0; k < syls.length; k++) {
      starts.push(w.t + (acc / total) * (wEnd - w.t));
      acc += lens[k];
    }
  }
  return dedupeSortedInRange(starts, start, end);
}

// Anchor times for a given handle granularity ('word' | 'syllable').
export function handleAnchorsInRange(words, start, end, granularity) {
  return granularity === 'syllable'
    ? syllableStartsInRange(words, start, end)
    : wordStartsInRange(words, start, end);
}
