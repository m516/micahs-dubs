/**
 * Audio DSP — the pure signal-processing core of the app.
 *
 * FFT, PCHIP interpolation, the phase vocoder, tempo + cadence/snap
 * detection, media decoding, waveform summaries, metronome synthesis,
 * WAV/audio encoding and the instance stretch-profile time map. No React,
 * no JSX — every export here is a pure function (browser audio globals
 * aside), which is why it lives in its own module.
 */

/* ============================================================================
   FFT (radix-2 Cooley-Tukey, in place)
   ============================================================================ */

export function fftInPlace(re, im) {
  const N = re.length;
  let j = 0;
  for (let i = 1; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1;
    const ang = -2 * Math.PI / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let cRe = 1, cIm = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k, b = a + half;
        const tRe = re[b] * cRe - im[b] * cIm;
        const tIm = re[b] * cIm + im[b] * cRe;
        re[b] = re[a] - tRe; im[b] = im[a] - tIm;
        re[a] = re[a] + tRe; im[a] = im[a] + tIm;
        const nRe = cRe * wRe - cIm * wIm;
        const nIm = cRe * wIm + cIm * wRe;
        cRe = nRe; cIm = nIm;
      }
    }
  }
}
export function ifftInPlace(re, im) {
  const N = re.length;
  for (let i = 0; i < N; i++) im[i] = -im[i];
  fftInPlace(re, im);
  for (let i = 0; i < N; i++) { re[i] /= N; im[i] = -im[i] / N; }
}

export const TWO_PI = 2 * Math.PI;
export const wrapPi = (x) => x - TWO_PI * Math.round(x / TWO_PI);

export function hannWindow(N) {
  const w = new Float32Array(N);
  for (let n = 0; n < N; n++) w[n] = 0.5 - 0.5 * Math.cos(TWO_PI * n / (N - 1));
  return w;
}


/* ============================================================================
   PCHIP — monotonic cubic Hermite interpolation (Fritsch-Carlson)
   ----------------------------------------------------------------------------
   Used for stretch profiles: maps target time -> source time. Monotonicity
   keeps source time from going backwards, which would cause time reversal
   in the phase vocoder.
   ============================================================================ */

export function makePCHIP(xs, ys) {
  const n = xs.length;
  if (n === 0) return (x) => 0;
  if (n === 1) return (x) => ys[0];
  const h = new Float64Array(n - 1);
  const d = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = xs[i + 1] - xs[i];
    d[i] = (ys[i + 1] - ys[i]) / h[i];
  }
  const m = new Float64Array(n);
  m[0] = d[0];
  m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) m[i] = 0;
    else {
      const w1 = 2 * h[i] + h[i - 1];
      const w2 = h[i] + 2 * h[i - 1];
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    }
  }
  // Fritsch-Carlson monotonicity correction
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = 0; m[i + 1] = 0; continue; }
    const a = m[i] / d[i], b = m[i + 1] / d[i];
    const s = a * a + b * b;
    if (s > 9) {
      const t = 3 / Math.sqrt(s);
      m[i] = t * a * d[i];
      m[i + 1] = t * b * d[i];
    }
  }
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    // Find segment via binary search.
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] > x) hi = mid; else lo = mid;
    }
    const i = lo;
    const t = (x - xs[i]) / h[i];
    const t2 = t * t, t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1];
  };
}


/* ============================================================================
   PHASE VOCODER — variable rate via per-output-frame analysis pulls
   ----------------------------------------------------------------------------
   Given source mono samples and a function targetToSource(t) -> sourceSeconds,
   produce stretched output. Each output frame queries the current source time
   from the time map, snaps the analysis hop, and accumulates phase from
   instantaneous-frequency estimates per bin.
   ============================================================================ */

export async function phaseVocodeMono(
  source, sampleRate, targetToSource, outputDurationSec,
  { fftSize = 2048, overlap = 4, onProgress } = {}
) {
  const synthHop = fftSize / overlap;
  const win = hannWindow(fftSize);
  // Constant-overlap-add normalisation: sum of squared windows over a hop period.
  let cola = 0;
  for (let i = 0; i < fftSize; i += synthHop) cola += win[i] * win[i];
  // For overlap=4 with Hann, sum of squared windows over a frame is overlap/2 * (3/8 * N) ≈ ...
  // Empirically, we normalise by overall window-overlap factor below.

  const outLen = Math.ceil(outputDurationSec * sampleRate);
  const out = new Float32Array(outLen + fftSize);

  // Phase tracking.
  const half = fftSize >> 1;
  const prevAnalysisPhase = new Float64Array(half + 1);
  const prevSynthesisPhase = new Float64Array(half + 1);
  const omega = new Float64Array(half + 1); // expected per-bin radians per analysis hop
  // omega will be set per-frame based on the LOCAL analysis hop, which varies.

  const re = new Float64Array(fftSize);
  const im = new Float64Array(fftSize);
  const mag = new Float64Array(half + 1);
  const phase = new Float64Array(half + 1);

  let prevSourceCenterSec = null;
  const numFrames = Math.ceil(outLen / synthHop) + 1;
  let lastYield = performance.now();

  for (let f = 0; f < numFrames; f++) {
    const outStart = f * synthHop;
    const tCenter = (outStart + fftSize / 2) / sampleRate;
    const sCenter = targetToSource(tCenter);
    const sStart = sCenter - fftSize / (2 * sampleRate);
    const startSample = Math.floor(sStart * sampleRate);

    // Read analysis frame from source (with zero-padding at edges).
    for (let i = 0; i < fftSize; i++) {
      const idx = startSample + i;
      const x = (idx >= 0 && idx < source.length) ? source[idx] : 0;
      re[i] = x * win[i];
      im[i] = 0;
    }
    fftInPlace(re, im);

    // Compute mag and unwrapped phase.
    for (let k = 0; k <= half; k++) {
      mag[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
      phase[k] = Math.atan2(im[k], re[k]);
    }

    if (prevSourceCenterSec === null) {
      // First frame: emit at zero phase deviation.
      for (let k = 0; k <= half; k++) {
        prevAnalysisPhase[k] = phase[k];
        prevSynthesisPhase[k] = phase[k];
      }
    } else {
      // Analysis hop in samples = (sCenter - prevSourceCenterSec) * sampleRate
      const analysisHop = (sCenter - prevSourceCenterSec) * sampleRate;
      for (let k = 0; k <= half; k++) {
        omega[k] = TWO_PI * k * analysisHop / fftSize;
        // Instantaneous frequency deviation from expected.
        const deltaPhase = wrapPi(phase[k] - prevAnalysisPhase[k] - omega[k]);
        // True angular velocity per analysis hop sample = (omega[k] + deltaPhase) / analysisHop
        // Advance synthesis phase by this velocity * synthHop.
        const trueOmegaPerSample = (omega[k] + deltaPhase) / analysisHop;
        const synthAdvance = trueOmegaPerSample * synthHop;
        prevSynthesisPhase[k] = wrapPi(prevSynthesisPhase[k] + synthAdvance);
        prevAnalysisPhase[k] = phase[k];
      }
    }

    // Reconstruct spectrum with new phases.
    for (let k = 0; k <= half; k++) {
      const c = Math.cos(prevSynthesisPhase[k]);
      const s = Math.sin(prevSynthesisPhase[k]);
      re[k] = mag[k] * c;
      im[k] = mag[k] * s;
      // Conjugate symmetry for k > half.
      if (k > 0 && k < half) {
        re[fftSize - k] = re[k];
        im[fftSize - k] = -im[k];
      }
    }
    ifftInPlace(re, im);

    // Overlap-add with synthesis window.
    for (let i = 0; i < fftSize; i++) {
      out[outStart + i] += re[i] * win[i];
    }

    prevSourceCenterSec = sCenter;

    // Yield periodically to keep the UI responsive.
    if (f % 64 === 0) {
      const now = performance.now();
      if (now - lastYield > 16) {
        if (onProgress) onProgress(f / numFrames);
        await new Promise(r => setTimeout(r, 0));
        lastYield = now;
      }
    }
  }

  // Normalise overlap-add (sum of squared windows). For Hann with overlap=N,
  // sum_i w[i+kH]^2 over k for any sample-position-mod-hop = (overlap/2) * (3/8 * N) / N
  // Simpler: compute it from the window directly.
  const winSumSq = new Float32Array(synthHop);
  for (let i = 0; i < fftSize; i++) winSumSq[i % synthHop] += win[i] * win[i];
  for (let n = 0; n < out.length; n++) {
    const s = winSumSq[n % synthHop];
    if (s > 1e-9) out[n] /= s;
  }

  return out.slice(0, outLen);
}


/* ============================================================================
   PEAK DETECTION via prominence (scipy-style)
   ============================================================================ */

export function findPeaksProminence(x) {
  const N = x.length;
  const peaks = [];
  for (let i = 1; i < N - 1; i++) {
    if (x[i] > x[i - 1] && x[i] > x[i + 1]) peaks.push(i);
  }
  const result = [];
  for (const p of peaks) {
    let leftMin = x[p];
    for (let i = p - 1; i >= 0; i--) {
      if (x[i] > x[p]) break;
      if (x[i] < leftMin) leftMin = x[i];
    }
    let rightMin = x[p];
    for (let i = p + 1; i < N; i++) {
      if (x[i] > x[p]) break;
      if (x[i] < rightMin) rightMin = x[i];
    }
    const base = Math.max(leftMin, rightMin);
    result.push({ index: p, value: x[p], prominence: x[p] - base });
  }
  return result;
}


/* ============================================================================
   TEMPO DETECTION — onset envelope + autocorrelation + offset search
   ----------------------------------------------------------------------------
   Validated in experiment 001. Returns top-K candidates sorted by prominence
   of the autocorrelation peak. The correct tempo is reliably within the top 2.
   ============================================================================ */

/* ============================================================================
   CADENCE DETECTION — syllable rate estimation and event detection
   ----------------------------------------------------------------------------
   Three detectors share infrastructure here:
     - rectifiedLowpassedEnvelope: the time-domain envelope (rectify + lowpass)
     - estimateSyllableRate: spectral peak of envelope in 2-10 Hz, gives f_syl
     - detectEnvelopePeaksFromMono: rms peaks with f_syl-windowed peak picking
     - detectOnsetPeaks: spectral-flux peaks (uses existing onsetEnvelope)
   Each emits SnapTrack events as { t: seconds, c: confidence ∈ (0,1] }.
   All thresholds are derived from f_syl per-utterance — no fixed magic numbers.
   Validated in experiment 013 (see /home/claude/retimer/experiments/).
   ============================================================================ */

export function rectifiedLowpassedEnvelope(mono, sampleRate, { cutoffHz = 50, targetRate = 1000, order = 2 } = {}) {
  // Two cascaded one-pole IIRs: y[n] = (1-a)|x[n]| + a y[n-1]. Order=2 gives
  // ~36 dB carrier attenuation at typical voice frequencies — clean enough to
  // peak-pick without spurious ripple maxima.
  const a = Math.exp(-2 * Math.PI * cutoffHz / sampleRate);
  const oneMa = 1 - a;
  const env = new Float32Array(mono.length);
  let y = 0;
  for (let i = 0; i < mono.length; i++) {
    y = oneMa * Math.abs(mono[i]) + a * y;
    env[i] = y;
  }
  for (let pass = 1; pass < order; pass++) {
    y = 0;
    for (let i = 0; i < env.length; i++) {
      y = oneMa * env[i] + a * y;
      env[i] = y;
    }
  }
  if (Math.abs(targetRate - sampleRate) < 1e-6) return { env, rate: sampleRate };
  const stride = Math.max(1, Math.round(sampleRate / targetRate));
  const outRate = sampleRate / stride;
  const outLen = Math.floor(env.length / stride);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) out[i] = env[i * stride];
  return { env: out, rate: outRate };
}

export function estimateSyllableRate(mono, sampleRate, { fLo = 2.0, fHi = 10.0, fallback = 4.5 } = {}) {
  // Modulation-spectrum peak in [fLo, fHi] Hz of the envelope.
  const { env, rate: envRate } = rectifiedLowpassedEnvelope(mono, sampleRate, {
    cutoffHz: 50, targetRate: 100, order: 2,
  });
  if (env.length < 256) return fallback;
  const N = 1 << Math.floor(Math.log2(env.length));
  if (N < 256) return fallback;
  let mean = 0;
  for (let i = 0; i < N; i++) mean += env[i];
  mean /= N;
  const w = hannWindow(N);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let i = 0; i < N; i++) re[i] = (env[i] - mean) * w[i];
  fftInPlace(re, im);
  const hzToBin = (f) => Math.round(f * N / envRate);
  const loBin = Math.max(1, hzToBin(fLo));
  const hiBin = Math.min(N >> 1, hzToBin(fHi));
  let peak = loBin, peakMag = -1;
  for (let k = loBin; k <= hiBin; k++) {
    const m = re[k] * re[k] + im[k] * im[k];
    if (m > peakMag) { peakMag = m; peak = k; }
  }
  if (peak <= 0 || peak >= (N >> 1)) return peak * envRate / N;
  // Parabolic interpolation on log-magnitude for sub-bin precision.
  const logMag = (k) => 0.5 * Math.log(re[k] * re[k] + im[k] * im[k] + 1e-20);
  const m1 = logMag(peak - 1), m2 = logMag(peak), m3 = logMag(peak + 1);
  const denom = m1 - 2 * m2 + m3;
  const delta = Math.abs(denom) > 1e-12 ? 0.5 * (m1 - m3) / denom : 0;
  return (peak + delta) * envRate / N;
}

export function detectEnvelopePeaksFromMono(mono, sampleRate, { fSyl, startSec = 0 } = {}) {
  // Energy peak picking with f_syl-windowed neighborhood test. Peaks are
  // automatically separated by ≥ half-period(f_syl) — that IS the NMS.
  const { env, rate: envRate } = rectifiedLowpassedEnvelope(mono, sampleRate, {
    cutoffHz: 50, targetRate: 1000, order: 2,
  });
  if (env.length < 32) return [];
  const f = fSyl ?? estimateSyllableRate(mono, sampleRate);
  const W = Math.max(2, Math.floor(envRate / (4 * f)));
  let envMax = 0;
  for (let i = 0; i < env.length; i++) if (env[i] > envMax) envMax = env[i];
  const accepted = [];
  for (let i = W; i < env.length - W; i++) {
    const v = env[i];
    if (v <= 0) continue;
    let isMax = true;
    for (let k = i - W; k < i; k++) if (env[k] >= v) { isMax = false; break; }
    if (!isMax) continue;
    for (let k = i + 1; k <= i + W; k++) if (env[k] > v) { isMax = false; break; }
    if (isMax) accepted.push(i);
  }
  // Compensate for the IIR's analytic group delay: order=2 × 1/(2π·fc) seconds.
  const groupDelaySec = 2 / (2 * Math.PI * 50);
  return accepted.map(idx => ({
    t: Math.max(0, idx / envRate - groupDelaySec) + startSec,
    c: envMax > 0 ? env[idx] / envMax : 0,
  }));
}

// Theta-oscillator-style detector: 2nd-order resonator driven by the
// rectified envelope, tuned to f_syl with quality factor Q. Lower variance
// than energy/onset peaks on stationary cadences (~1 ms std) at the cost of
// ~20 ms bias growing slightly with Q. The principled knob: Q.
export function detectThetaPeaksFromMono(mono, sampleRate, { fSyl, Q = 3.0, startSec = 0 } = {}) {
  const { env, rate: envRate } = rectifiedLowpassedEnvelope(mono, sampleRate, {
    cutoffHz: 50, targetRate: 1000, order: 2,
  });
  if (env.length < 32) return [];
  const f = fSyl ?? estimateSyllableRate(mono, sampleRate);

  // Discrete 2nd-order resonator at f tuned by Q.
  const omega0 = 2 * Math.PI * f / envRate;
  const r      = Math.exp(-omega0 / (2 * Q));
  const a1     = 2 * r * Math.cos(omega0);
  const a2     = -r * r;
  const b0     = (1 - r) * Math.sin(omega0);

  // AC-couple: subtract a low-pass (cutoff f/4) so the resonator isn't loaded
  // by DC. At f >> f/4 the bandpass contributes ≈ 0 phase delay.
  const aBase = Math.exp(-2 * Math.PI * (f / 4) / envRate);
  const ac = new Float32Array(env.length);
  let yb = 0;
  for (let i = 0; i < env.length; i++) {
    yb = (1 - aBase) * env[i] + aBase * yb;
    ac[i] = env[i] - yb;
  }

  const out = new Float32Array(env.length);
  let y1 = 0, y2 = 0;
  for (let i = 0; i < env.length; i++) {
    const y = a1 * y1 + a2 * y2 + b0 * ac[i];
    out[i] = y;
    y2 = y1; y1 = y;
  }

  // Peak picking in a quarter-period window (same as energy detector).
  const W = Math.max(2, Math.floor(envRate / (4 * f)));
  let outMax = 0;
  for (let i = 0; i < out.length; i++) if (out[i] > outMax) outMax = out[i];
  const accepted = [];
  for (let i = W; i < out.length - W; i++) {
    const v = out[i];
    if (v <= 0) continue;
    let isMax = true;
    for (let k = i - W; k < i; k++) if (out[k] >= v) { isMax = false; break; }
    if (!isMax) continue;
    for (let k = i + 1; k <= i + W; k++) if (out[k] > v) { isMax = false; break; }
    if (isMax) accepted.push(i);
  }

  // Group delay: envelope IIR + resonator steady-state quarter-period.
  // Residual (~10-30 ms growing slightly with Q) is documented in the
  // experiment doc; not a fit parameter.
  const envDelay  = 2 / (2 * Math.PI * 50);
  const resoDelay = 1 / (4 * f);
  const totalDelay = envDelay + resoDelay;
  return accepted.map(idx => ({
    t: Math.max(0, idx / envRate - totalDelay) + startSec,
    c: outMax > 0 ? out[idx] / outMax : 0,
  }));
}

export function detectOnsetPeaksFromMono(mono, sampleRate, { fSyl, startSec = 0 } = {}) {
  // Spectral-flux envelope (reuses existing onsetEnvelope) → window-max peaks.
  // Same f_syl-windowed approach as the energy detector, but on the
  // spectral-flux envelope, which fires more sharply on consonant onsets.
  const fftSize = 1024, hop = 256;
  const env = onsetEnvelope(mono, sampleRate, fftSize, hop);
  if (env.length < 32) return [];
  const envRate = sampleRate / hop;
  const f = fSyl ?? estimateSyllableRate(mono, sampleRate);
  const W = Math.max(2, Math.floor(envRate / (4 * f)));
  let envMax = 0;
  for (let i = 0; i < env.length; i++) if (env[i] > envMax) envMax = env[i];
  const accepted = [];
  for (let i = W; i < env.length - W; i++) {
    const v = env[i];
    if (v <= 0) continue;
    let isMax = true;
    for (let k = i - W; k < i; k++) if (env[k] >= v) { isMax = false; break; }
    if (!isMax) continue;
    for (let k = i + 1; k <= i + W; k++) if (env[k] > v) { isMax = false; break; }
    if (isMax) accepted.push(i);
  }
  // Frame-center offset: each STFT frame represents the audio over its window,
  // and the onset within is dominated by the center for typical hop/window
  // ratios. Map frame index → time-of-frame-center.
  const frameCenterSec = (fftSize / 2) / sampleRate;
  return accepted.map(idx => ({
    t: Math.max(0, (idx * hop) / sampleRate + frameCenterSec) + startSec,
    c: envMax > 0 ? env[idx] / envMax : 0,
  }));
}

// Public dispatcher. Returns { events, fSyl, method } or null when method is
// 'none'. Methods can be added here without touching the UI layer.
// Build snap events from word labels: one event at each word's start time,
// treated as a full-confidence target (the user typed or CTC-aligned these).
export function wordLabelsToSnapEvents(words) {
  if (!words || words.length === 0) return [];
  return words
    .filter(w => w && typeof w.t === 'number' && isFinite(w.t))
    .map(w => ({ t: w.t, c: 1 }))
    .sort((a, b) => a.t - b.t);
}

export function computeSnapTrack(mono, sampleRate, method, opts = {}) {
  if (!mono || mono.length === 0 || method === 'none' || !method) return null;
  const fSyl = estimateSyllableRate(mono, sampleRate);
  let events;
  switch (method) {
    case 'envelope_peaks':
      events = detectEnvelopePeaksFromMono(mono, sampleRate, { fSyl, ...opts });
      break;
    case 'onsets':
      events = detectOnsetPeaksFromMono(mono, sampleRate, { fSyl, ...opts });
      break;
    case 'theta':
      events = detectThetaPeaksFromMono(mono, sampleRate, { fSyl, ...opts });
      break;
    case 'words': {
      // Snap bars sit on the source's word labels (opts.words). The "rate"
      // here is the word rate (derived from label spacing), so the snap
      // tolerance ~1/(2·rate) matches the labels rather than the finer
      // audio syllable rate.
      events = wordLabelsToSnapEvents(opts.words);
      if (events.length === 0) return null;
      const span = events[events.length - 1].t - events[0].t;
      const wordRate = (events.length > 1 && span > 0) ? (events.length - 1) / span : fSyl;
      return { method, events, fSyl: wordRate, Q: opts.Q };
    }
    case 'syllables': {
      // Snap bars sit on syllable starts (opts.syllableTimes — precomputed by
      // the caller, which has the CTC syllabifier). Full-confidence targets.
      const times = (opts.syllableTimes || []).filter(t => typeof t === 'number' && isFinite(t));
      if (times.length === 0) return null;
      events = times.slice().sort((a, b) => a - b).map(t => ({ t, c: 1 }));
      const span = events[events.length - 1].t - events[0].t;
      const rate = (events.length > 1 && span > 0) ? (events.length - 1) / span : fSyl;
      return { method, events, fSyl: rate, Q: opts.Q };
    }
    default:
      return null;
  }
  return { method, events, fSyl, Q: opts.Q };
}

/* ============================================================================
   TEMPO DETECTION (continued)
   ============================================================================ */

export function onsetEnvelope(mono, sampleRate, fftSize, hop) {
  const win = hannWindow(fftSize);
  const half = fftSize >> 1;
  const numFrames = Math.max(0, Math.floor((mono.length - fftSize) / hop) + 1);
  const env = new Float64Array(numFrames);
  const prevMag = new Float64Array(half + 1);
  const re = new Float64Array(fftSize);
  const im = new Float64Array(fftSize);
  for (let f = 0; f < numFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < fftSize; i++) { re[i] = mono[start + i] * win[i]; im[i] = 0; }
    fftInPlace(re, im);
    let flux = 0;
    for (let k = 0; k <= half; k++) {
      const m = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
      const d = m - prevMag[k];
      if (d > 0) flux += d;
      prevMag[k] = m;
    }
    env[f] = flux;
  }
  return env;
}

export function subtractLocalMean(env, halfWindow) {
  const out = new Float64Array(env.length);
  const cs = new Float64Array(env.length + 1);
  for (let i = 0; i < env.length; i++) cs[i + 1] = cs[i] + env[i];
  for (let i = 0; i < env.length; i++) {
    const lo = Math.max(0, i - halfWindow);
    const hi = Math.min(env.length, i + halfWindow + 1);
    out[i] = Math.max(0, env[i] - (cs[hi] - cs[lo]) / (hi - lo));
  }
  return out;
}

export function autocorrelate(x, maxLag) {
  const N = x.length;
  const acf = new Float64Array(maxLag + 1);
  for (let k = 0; k <= maxLag; k++) {
    let s = 0;
    const lim = N - k;
    for (let n = 0; n < lim; n++) s += x[n] * x[n + k];
    acf[k] = s;
  }
  return acf;
}

export function detectTempo(mono, sampleRate, opts = {}) {
  const { fftSize = 1024, hop = 256, flatteningMs = 250, minBpm = 40, maxBpm = 300, K = 6 } = opts;
  const env0 = onsetEnvelope(mono, sampleRate, fftSize, hop);
  const envRate = sampleRate / hop;
  const halfWindow = Math.max(1, Math.round((flatteningMs / 1000) * envRate));
  const env = subtractLocalMean(env0, halfWindow);
  const minLag = Math.max(2, Math.floor(60 / maxBpm * envRate));
  const maxLag = Math.min(env.length - 2, Math.ceil(60 / minBpm * envRate));
  if (maxLag <= minLag) return { candidates: [], envRate };
  const acf = autocorrelate(env, maxLag);
  const N = env.length;
  const acfNorm = new Float64Array(maxLag + 1);
  for (let k = 0; k <= maxLag; k++) acfNorm[k] = acf[k] / Math.max(1, N - k);
  const acfWindow = acfNorm.slice(minLag, maxLag + 1);
  const peaks = findPeaksProminence(acfWindow);
  peaks.sort((a, b) => b.prominence - a.prominence);
  const candidates = [];
  for (const p of peaks.slice(0, K)) {
    const lag = p.index + minLag;
    const periodSec = lag / envRate;
    const bpm = 60 / periodSec;
    // Offset: scan integer phases, pick the one maximising click-train correlation.
    const intPeriod = Math.max(2, Math.round(lag));
    let bestPhi = 0, bestScore = -Infinity;
    for (let phi = 0; phi < intPeriod; phi++) {
      let s = 0;
      for (let n = phi; n < env.length; n += intPeriod) s += env[n];
      if (s > bestScore) { bestScore = s; bestPhi = phi; }
    }
    candidates.push({
      bpm, offsetSec: bestPhi / envRate, prominence: p.prominence, lagFrames: lag,
    });
  }
  return { candidates, envRate };
}


/* ============================================================================
   MEDIA DECODING — handles audio files and video containers
   ============================================================================ */

// Try decodeAudioData first; if it fails AND the file is plausibly a video
// container, fall back to real-time extraction via a <video> element. In
// modern browsers decodeAudioData transparently handles mp4/mov/webm with
// video tracks (it demuxes and decodes only the audio track), so the fast
// path covers ~95% of real-world inputs. The slow path is for less-common
// containers/codecs the browser can play but not bulk-decode (mkv, some
// ogv, certain encoder profiles).
export async function decodeMediaFile(file, ctx, onProgress) {
  const arrayBuf = await file.arrayBuffer();
  try {
    return { buffer: await ctx.decodeAudioData(arrayBuf.slice(0)), mode: 'fast' };
  } catch (fastErr) {
    const looksLikeVideo = (file.type && file.type.startsWith('video/')) ||
      /\.(mp4|m4v|mov|webm|mkv|avi|ogv|3gp)$/i.test(file.name);
    if (!looksLikeVideo) throw fastErr;
    const buffer = await extractAudioRealtime(file, ctx, onProgress);
    return { buffer, mode: 'slow' };
  }
}

export async function extractAudioRealtime(file, mainCtx, onProgress) {
  // MediaElementAudioSourceNode is not available on OfflineAudioContext, so
  // this MUST run in real time: extracting a 5-minute video takes 5 minutes.
  // We use a separate AudioContext for the capture pipeline so we don't
  // disturb the main playback context.
  const CtxClass = window.AudioContext || window.webkitAudioContext;
  if (!CtxClass) throw new Error('AudioContext not available');
  const captureCtx = new CtxClass({ sampleRate: mainCtx.sampleRate });
  try { await captureCtx.resume(); } catch (_) {}

  const video = document.createElement('video');
  const url = URL.createObjectURL(file);
  video.src = url;
  video.preload = 'auto';
  video.crossOrigin = 'anonymous';

  try {
    await new Promise((res, rej) => {
      const onMeta = () => { cleanup(); res(); };
      const onErr = () => { cleanup(); rej(new Error('Browser cannot decode this video format')); };
      const cleanup = () => {
        video.removeEventListener('loadedmetadata', onMeta);
        video.removeEventListener('error', onErr);
      };
      video.addEventListener('loadedmetadata', onMeta);
      video.addEventListener('error', onErr);
    });

    const duration = video.duration;
    if (!isFinite(duration) || duration <= 0) {
      throw new Error('Video has no measurable duration');
    }

    const sr = captureCtx.sampleRate;
    const totalLen = Math.ceil(duration * sr);
    const numCh = 2;
    const chans = [new Float32Array(totalLen), new Float32Array(totalLen)];

    const srcNode = captureCtx.createMediaElementSource(video);
    const proc = captureCtx.createScriptProcessor(4096, 2, 2);
    let pos = 0;

    proc.onaudioprocess = (e) => {
      const inBuf = e.inputBuffer;
      const N = inBuf.length;
      const ch0 = inBuf.getChannelData(0);
      const ch1 = inBuf.numberOfChannels > 1 ? inBuf.getChannelData(1) : ch0;
      const limit = Math.min(N, totalLen - pos);
      for (let i = 0; i < limit; i++) {
        chans[0][pos + i] = ch0[i];
        chans[1][pos + i] = ch1[i];
      }
      pos += N;
      if (onProgress) onProgress(Math.min(1, pos / totalLen));
    };

    // Silent passthrough so the script processor runs without audible output.
    const silent = captureCtx.createGain();
    silent.gain.value = 0;
    srcNode.connect(proc);
    proc.connect(silent);
    silent.connect(captureCtx.destination);

    try {
      await video.play();
    } catch (playErr) {
      throw new Error('Browser blocked video playback. Click on the page first, then drop the file again.');
    }

    await new Promise((res) => {
      let done = false;
      const finish = () => { if (done) return; done = true; res(); };
      video.addEventListener('ended', () => setTimeout(finish, 200), { once: true });
      // Safety cap at 1.5x duration in case 'ended' is delayed or missing
      setTimeout(finish, (duration * 1.5 + 2) * 1000);
    });

    try { srcNode.disconnect(); proc.disconnect(); silent.disconnect(); } catch (_) {}

    const result = mainCtx.createBuffer(numCh, totalLen, sr);
    result.getChannelData(0).set(chans[0]);
    result.getChannelData(1).set(chans[1]);
    return result;
  } finally {
    URL.revokeObjectURL(url);
    captureCtx.close().catch(() => {});
  }
}


/* ============================================================================
   MONO MIXDOWN
   ============================================================================ */

export function toMono(buffer) {
  if (buffer.numberOfChannels === 1) return buffer.getChannelData(0);
  const len = buffer.length;
  const out = new Float32Array(len);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const d = buffer.getChannelData(c);
    for (let i = 0; i < len; i++) out[i] += d[i];
  }
  for (let i = 0; i < len; i++) out[i] /= buffer.numberOfChannels;
  return out;
}


/* ============================================================================
   WAVEFORM SUMMARY — precomputed min/max bins for fast drawing
   ============================================================================ */

export const SUMMARY_BIN = 64;

export function computeSummary(mono) {
  const bins = Math.ceil(mono.length / SUMMARY_BIN);
  const mins = new Float32Array(bins);
  const maxs = new Float32Array(bins);
  for (let b = 0; b < bins; b++) {
    const start = b * SUMMARY_BIN;
    const end = Math.min(start + SUMMARY_BIN, mono.length);
    let lo = Infinity, hi = -Infinity;
    for (let i = start; i < end; i++) {
      const v = mono[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    mins[b] = lo;
    maxs[b] = hi;
  }
  return { mins, maxs, bin: SUMMARY_BIN, length: mono.length };
}


/* ============================================================================
   METRONOME BUFFER — synthesise tick samples at given BPM/offset over duration
   ----------------------------------------------------------------------------
   Standalone so it can be triggered separately from sequence playback.
   ============================================================================ */

export function synthesiseTick(sampleRate, freq, durationMs = 40) {
  const N = Math.round(durationMs / 1000 * sampleRate);
  const buf = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate;
    const env = Math.exp(-i / (sampleRate * 0.008));
    buf[i] = env * Math.sin(2 * Math.PI * freq * t) * 0.6;
  }
  return buf;
}

export function makeMetronome(sampleRate, durationSec, bpm, offsetSec, subdivisions = 1) {
  // Subdivisions per beat: 1 = quarter notes, 2 = eighths, 3 = triplets, 4 = sixteenths.
  // Beat-aligned ticks get the accented (higher, louder) sound; off-beat
  // subdivision ticks get a softer secondary click.
  const N = Math.ceil(durationSec * sampleRate);
  const out = new Float32Array(N);
  if (bpm <= 0 || subdivisions < 1) return out;
  const beatPeriod = 60 / bpm;
  const period = beatPeriod / subdivisions;
  const accent = synthesiseTick(sampleRate, 1500);          // downbeat (every 4 beats)
  const tick   = synthesiseTick(sampleRate, 1000);          // on-beat
  const sub    = synthesiseTick(sampleRate, 750);           // off-beat subdivision
  const subGain = 0.5;
  let stepIdx = 0;
  for (let t = offsetSec; t < durationSec; t += period, stepIdx++) {
    if (t < 0) continue;
    const onBeat = (stepIdx % subdivisions) === 0;
    const beat = onBeat ? Math.floor(stepIdx / subdivisions) : null;
    const buf  = onBeat ? (beat % 4 === 0 ? accent : tick) : sub;
    const gain = onBeat ? 1 : subGain;
    const start = Math.floor(t * sampleRate);
    for (let i = 0; i < buf.length && start + i < N; i++) {
      out[start + i] += buf[i] * gain;
    }
  }
  return out;
}

export function beatTimesInRange(bpm, offsetSec, fromSec, toSec) {
  const period = 60 / bpm;
  const beats = [];
  // First beat >= fromSec.
  const k0 = Math.ceil((fromSec - offsetSec) / period);
  for (let k = k0; ; k++) {
    const t = offsetSec + k * period;
    if (t > toSec) break;
    if (t >= fromSec) beats.push({ index: k, time: t });
  }
  return beats;
}


/* ============================================================================
   WAV ENCODE — 16-bit stereo for downloads
   ============================================================================ */

/* ============================================================================
   AUDIO ENCODE — WAV at multiple bit depths; WebM Opus via MediaRecorder
   ----------------------------------------------------------------------------
   WAV encoders are direct (just header + sample-mapping). They run in O(N) and
   produce a Blob the user can save. WebM Opus uses MediaRecorder, which only
   accepts real-time AudioContext streams; we play the buffer through a silent
   AudioContext and capture its destination stream. Duration = real audio
   duration (no way around it in-browser).
   ============================================================================ */

export const WAV_FORMATS = {
  'wav-16': { ext: 'wav', mime: 'audio/wav', label: 'WAV · 16-bit PCM',  bps: 16, float: false },
  'wav-24': { ext: 'wav', mime: 'audio/wav', label: 'WAV · 24-bit PCM',  bps: 24, float: false },
  'wav-32f':{ ext: 'wav', mime: 'audio/wav', label: 'WAV · 32-bit float', bps: 32, float: true  },
};

export function encodeWAVAtDepth(samples, sampleRate, bps, float) {
  const channels = 1;
  const blockAlign = channels * bps / 8;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, float ? 3 : 1, true);     // PCM = 1, IEEE float = 3
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bps, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let off = 44;
  if (float) {
    for (let i = 0; i < samples.length; i++) {
      view.setFloat32(off, samples[i], true);
      off += 4;
    }
  } else if (bps === 16) {
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
      off += 2;
    }
  } else if (bps === 24) {
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      const intVal = s < 0 ? Math.round(s * 0x800000) : Math.round(s * 0x7FFFFF);
      const u = intVal < 0 ? intVal + 0x1000000 : intVal;
      view.setUint8(off,     u & 0xff);
      view.setUint8(off + 1, (u >> 8) & 0xff);
      view.setUint8(off + 2, (u >> 16) & 0xff);
      off += 3;
    }
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

// Back-compat alias used by previous renderers — defaults to 16-bit.
export function encodeWAV(samples, sampleRate) {
  return encodeWAVAtDepth(samples, sampleRate, 16, false);
}

// WebM Opus via MediaRecorder — runs in real time, returns a Promise<Blob>.
// Falls back to throwing if MediaRecorder isn't available (e.g. older Safari).
export async function encodeWebMOpus(samples, sampleRate, onProgress) {
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('MediaRecorder not supported in this browser');
  }
  // Pick the most widely-supported mime type for this browser.
  const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus'];
  const mime = candidates.find(m => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(m));
  if (!mime) throw new Error('No supported Opus mime type found');

  const CtxClass = window.AudioContext || window.webkitAudioContext;
  const ctx = new CtxClass({ sampleRate });
  await ctx.resume();
  try {
    const buf = ctx.createBuffer(1, samples.length, sampleRate);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const dest = ctx.createMediaStreamDestination();
    src.connect(dest);

    const rec = new MediaRecorder(dest.stream, { mimeType: mime });
    const chunks = [];
    rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    const done = new Promise((res) => { rec.onstop = () => res(); });
    rec.start();
    src.start();
    const startTime = performance.now();
    const totalMs = (samples.length / sampleRate) * 1000;
    const tick = setInterval(() => {
      if (onProgress) onProgress(Math.min(1, (performance.now() - startTime) / totalMs));
    }, 100);
    src.onended = () => { rec.stop(); clearInterval(tick); };
    await done;
    return new Blob(chunks, { type: mime });
  } finally {
    ctx.close().catch(() => {});
  }
}


/* ============================================================================
   STRETCH PROFILES — build a target→source time map for an instance
   ----------------------------------------------------------------------------
   - linear: uniform stretch
   - custom: PCHIP through handles (anchored at endpoints)
   - linked: copy another instance's relative profile, rescaled
   ============================================================================ */

export function buildTimeMap(instance, clip, allInstances, allClips) {
  // Returns a function f(targetT in [0, targetDuration]) -> sourceT.
  //
  // Data model:
  //   clip.sourceTimes:  shared array of t_i anchors (sorted ascending)
  //   instance.stretch.targetTimes: parallel array of t_s anchors (per-instance)
  //   instance.mode: 'scale' | 'crop' — how source is consumed over target time
  //
  // Mode semantics:
  //   'scale' (default): the clip's [sourceStart, sourceEnd] is stretched to
  //     fill [0, targetDuration]. The stretch curve (linear / custom / linked)
  //     re-shapes that mapping but always spans both ranges.
  //   'crop': source plays at 1.0× starting at sourceStart. If targetDuration
  //     exceeds the clip's source length, the rest is silent. If shorter,
  //     audio is truncated. Custom handles still re-time WITHIN [0, min(dt, ds)]
  //     when present, but the default mapping is 1:1.
  const ds = clip.sourceEnd - clip.sourceStart;
  const dt = instance.targetDuration;
  const mode = instance.mode || 'scale';
  const sourceTimes = clip.sourceTimes || [];
  const stretchType = instance.stretch ? instance.stretch.type : 'linear';

  // Helper: pure-linear / pure-crop map (no handles)
  const baseMap = mode === 'crop'
    ? (t) => clip.sourceStart + Math.min(t, ds)
    : (t) => clip.sourceStart + (t / dt) * ds;

  if (stretchType === 'linear' || sourceTimes.length === 0) {
    return baseMap;
  }

  if (stretchType === 'custom') {
    const targetTimes = (instance.stretch.targetTimes && instance.stretch.targetTimes.length === sourceTimes.length)
      ? instance.stretch.targetTimes
      : sourceTimes.map(s => mode === 'crop'
          ? (s - clip.sourceStart)
          : ((s - clip.sourceStart) / ds) * dt);
    // Anchor endpoints in case handles don't reach them.
    const points = [];
    if (mode === 'crop') {
      // In crop mode the natural endpoints are (0, sourceStart) and
      // (ds, sourceEnd) — both within [0, dt]. If dt > ds, output past ds
      // is handled by the cap below.
      points.push({ tgt: 0, src: clip.sourceStart });
      for (let i = 0; i < sourceTimes.length; i++) {
        points.push({ tgt: targetTimes[i], src: sourceTimes[i] });
      }
      points.push({ tgt: Math.min(dt, ds), src: clip.sourceEnd });
    } else {
      points.push({ tgt: 0, src: clip.sourceStart });
      for (let i = 0; i < sourceTimes.length; i++) {
        points.push({ tgt: targetTimes[i], src: sourceTimes[i] });
      }
      points.push({ tgt: dt, src: clip.sourceEnd });
    }
    points.sort((a, b) => a.tgt - b.tgt);
    const xs = points.map(p => p.tgt);
    const ys = points.map(p => p.src);
    const pchip = makePCHIP(xs, ys);
    if (mode === 'crop') {
      const cap = Math.min(dt, ds);
      return (t) => t <= cap ? pchip(t) : clip.sourceEnd;
    }
    return (t) => pchip(t);
  }

  if (stretchType === 'linked') {
    const ref = allInstances.find(i => i.id === instance.stretch.refId);
    if (!ref) return baseMap;
    const refClip = allClips.find(c => c.id === ref.clipId);
    if (!refClip) return baseMap;
    const refMap = buildTimeMap({ ...ref, stretch: ref.stretch && ref.stretch.type === 'linked' ? { type: 'linear' } : ref.stretch }, refClip, allInstances, allClips);
    const refDs = refClip.sourceEnd - refClip.sourceStart;
    const refDt = ref.targetDuration;
    return (t) => {
      const u = t / dt;
      const refSrc = refMap(u * refDt);
      const v = refDs > 0 ? (refSrc - refClip.sourceStart) / refDs : 0;
      return clip.sourceStart + v * ds;
    };
  }

  return baseMap;
}


