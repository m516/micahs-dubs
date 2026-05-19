/**
 * Speech-model worker.
 *
 * Runs both speech models in-browser, off the main thread:
 *   - kind 'align'      : wav2vec2-base-960h -> CTC emission tensor for
 *                         transcript forced alignment
 *   - kind 'transcribe' : whisper-base.en    -> text + word timestamps
 *
 * Keeping both in ONE worker means transformers.js (and its ORT runtime) is
 * bundled and loaded once. Every asset is served from our own origin:
 *
 *   - model weights : /models/<repo>/   (see scripts/fetch-speech-assets.mjs)
 *   - ORT WASM      : /ort/             (see scripts/fetch-speech-assets.mjs)
 *
 * transformers.js v4 otherwise pulls both from cdn.jsdelivr.net, so the env
 * overrides below must run before any model is loaded.
 *
 * Protocol — main thread posts { id, kind, mono16k, sampleRate }; worker
 * replies with { id, progress } updates and finally one of:
 *   { id, emissions, frameRate }   (align)
 *   { id, text, words }            (transcribe)
 *   { id, error }
 */
import { env, AutoProcessor, AutoModelForCTC, pipeline } from '@huggingface/transformers';

const CTC_MODEL_ID = 'Xenova/wav2vec2-base-960h';
const ASR_MODEL_ID = 'Xenova/whisper-base.en';

// Vite serves public/ under the app's base path (import.meta.env.BASE_URL —
// '/' in dev, '/dubs/' in the deployed build). Anchor the vendored model and
// ORT URLs to it so they resolve no matter what base the app is published at.
const BASE = import.meta.env.BASE_URL;

// --- Force fully-local asset resolution -------------------------------------
env.allowRemoteModels = false;          // never hit the HuggingFace Hub
env.allowLocalModels = true;
env.localModelPath = `${BASE}models/`;  // -> <base>models/<repo>/

// Multi-threaded WASM needs SharedArrayBuffer, which needs cross-origin
// isolation (the COOP/COEP headers set in vite.config.js). When isolated, use
// a few threads; otherwise fall back to single-threaded so it still runs.
env.backends.onnx.wasm.numThreads = globalThis.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;

// transformers.js eagerly sets wasmPaths to a jsdelivr CDN URL at import time.
// Point it at the vendored copies under public/ort/ instead — those are served
// verbatim (correct application/wasm MIME) by Vite in both dev and build, so
// the path is stable everywhere. transformers.js picks the plain ORT build on
// Safari and the asyncify build elsewhere; mirror that choice with local URLs.
const isSafari = /^((?!chrome|android).)*safari/i.test(
  (typeof navigator !== 'undefined' && navigator.userAgent) || '');
env.backends.onnx.wasm.wasmPaths = isSafari
  ? { mjs: `${BASE}ort/ort-wasm-simd-threaded.mjs`,
      wasm: `${BASE}ort/ort-wasm-simd-threaded.wasm` }
  : { mjs: `${BASE}ort/ort-wasm-simd-threaded.asyncify.mjs`,
      wasm: `${BASE}ort/ort-wasm-simd-threaded.asyncify.wasm` };

// --- Lazy, cached model loads -----------------------------------------------
// Each model loads at most once; the promise is cached and reused.
function makeProgressCallback(reportProgress) {
  return (p) => {
    if (p.status === 'progress' && typeof p.progress === 'number') {
      reportProgress({ phase: 'download', file: p.file, progress: p.progress });
    } else if (p.status === 'ready' || p.status === 'done') {
      reportProgress({ phase: 'ready' });
    }
  };
}

let ctcPromise = null;
function loadCtc(reportProgress) {
  if (ctcPromise) return ctcPromise;
  const progress_callback = makeProgressCallback(reportProgress);
  ctcPromise = Promise.all([
    AutoProcessor.from_pretrained(CTC_MODEL_ID, { progress_callback }),
    AutoModelForCTC.from_pretrained(CTC_MODEL_ID, {
      dtype: 'q8',          // -> onnx/model_quantized.onnx (~95 MB int8)
      device: 'wasm',
      progress_callback,
    }),
  ]).catch((err) => { ctcPromise = null; throw err; });
  return ctcPromise;
}

let asrPromise = null;
function loadAsr(reportProgress) {
  if (asrPromise) return asrPromise;
  asrPromise = pipeline('automatic-speech-recognition', ASR_MODEL_ID, {
    dtype: 'q8',            // -> onnx/*_quantized.onnx (~77 MB int8)
    device: 'wasm',
    // The quantized Whisper decoder crashes onnxruntime-web's *extended* graph
    // optimizer (qdq_actions.cc TransposeDQWeightsForMatMulNBits — a missing
    // scale on the merged embed_tokens weight). 'basic' keeps level-1
    // optimizations and creates the session cleanly. (wav2vec2 is unaffected
    // and keeps the default 'all'.)
    session_options: { graphOptimizationLevel: 'basic' },
    progress_callback: makeProgressCallback(reportProgress),
  }).catch((err) => { asrPromise = null; throw err; });
  return asrPromise;
}

// Convert raw logits [1, T, V] to per-frame log-probabilities (log-softmax
// over the vocab axis) — the form forcedAlign() in AudioRetimer expects.
function logSoftmaxRows(data, T, V) {
  const out = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    const off = t * V;
    let max = -Infinity;
    for (let v = 0; v < V; v++) { const x = data[off + v]; if (x > max) max = x; }
    let sum = 0;
    for (let v = 0; v < V; v++) sum += Math.exp(data[off + v] - max);
    const logZ = max + Math.log(sum);
    for (let v = 0; v < V; v++) out[off + v] = data[off + v] - logZ;
  }
  return out;
}

async function runAlign(mono16k, sampleRate, reportProgress) {
  const [processor, model] = await loadCtc(reportProgress);
  reportProgress({ phase: 'infer' });
  const inputs = await processor(mono16k);
  const { logits } = await model(inputs);
  const [, T, V] = logits.dims;             // [batch=1, frames, vocab=32]
  const emissions = logSoftmaxRows(logits.data, T, V);
  // wav2vec2-base's conv stack downsamples by ~320x; deriving the rate from
  // the actual frame count is exact and survives any edge-trim differences.
  const frameRate = T / (mono16k.length / (sampleRate || 16000));
  return { emissions, frameRate, vocabSize: V };
}

async function runTranscribe(mono16k, reportProgress) {
  const transcriber = await loadAsr(reportProgress);
  reportProgress({ phase: 'infer' });
  const out = await transcriber(mono16k, {
    return_timestamps: 'word',   // cross-attention DTW -> per-word [start,end]
    chunk_length_s: 30,          // Whisper's native window
    stride_length_s: 5,          // overlap so chunk seams don't drop words
  });
  const text = (out.text || '').trim();
  const words = (out.chunks || [])
    .map((c) => ({
      t: Array.isArray(c.timestamp) ? (c.timestamp[0] ?? 0) : 0,
      end: Array.isArray(c.timestamp) ? (c.timestamp[1] ?? c.timestamp[0] ?? 0) : 0,
      text: (c.text || '').trim(),
    }))
    .filter((w) => w.text);
  return { text, words };
}

self.onmessage = async (e) => {
  const { id, kind, mono16k, sampleRate } = e.data;
  const reportProgress = (progress) => self.postMessage({ id, progress });
  try {
    if (kind === 'transcribe') {
      const { text, words } = await runTranscribe(mono16k, reportProgress);
      self.postMessage({ id, text, words });
    } else {
      const { emissions, frameRate, vocabSize } = await runAlign(mono16k, sampleRate, reportProgress);
      self.postMessage({ id, emissions, frameRate, vocabSize }, [emissions.buffer]);
    }
  } catch (err) {
    self.postMessage({ id, error: err?.message || String(err) });
  }
};
