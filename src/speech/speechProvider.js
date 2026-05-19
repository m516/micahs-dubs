/**
 * Built-in speech-model providers.
 *
 * Spawns speech-worker.js (which runs wav2vec2 + whisper locally) and exposes
 * two functions:
 *
 *   localEmissionProvider(mono16k, sampleRate, onProgress)
 *     -> Promise<{ emissions: Float32Array, frameRate: number }>   (CTC align)
 *
 *   localTranscriber(mono16k, sampleRate, onProgress)
 *     -> Promise<{ text: string, words: {t,end,text}[] }>          (Whisper)
 *
 * localEmissionProvider is the default for Auto-align — the app needs no
 * hosting page to register window.__retimerEmissionProvider (that hook still
 * works and takes precedence). One worker is shared by both, created lazily on
 * first use and kept warm so each model is loaded only once per session.
 */

let worker = null;
let nextId = 1;
const pending = new Map(); // id -> { resolve, reject, onProgress, kind }

function getWorker() {
  if (worker) return worker;
  worker = new Worker(new URL('./speech-worker.js', import.meta.url), {
    type: 'module',
    name: 'speech-model-worker',
  });
  worker.onmessage = (e) => {
    const { id, emissions, frameRate, text, words, progress, error } = e.data;
    const req = pending.get(id);
    if (!req) return;
    if (progress !== undefined) { req.onProgress?.(progress); return; }
    pending.delete(id);
    if (error) { req.reject(new Error(error)); return; }
    req.resolve(req.kind === 'transcribe' ? { text, words } : { emissions, frameRate });
  };
  worker.onerror = (e) => {
    // A worker-level failure (e.g. bundle/import error) rejects everything
    // in flight; the next call will respawn a fresh worker.
    const err = new Error(`Speech worker error: ${e.message || 'unknown'}`);
    for (const req of pending.values()) req.reject(err);
    pending.clear();
    worker = null;
  };
  return worker;
}

function request(kind, mono16k, sampleRate, onProgress) {
  const w = getWorker();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress, kind });
    // Not transferred: resampleLinear() may hand back the source's own buffer
    // when it is already 16 kHz, and detaching that would corrupt playback.
    w.postMessage({ id, kind, mono16k, sampleRate });
  });
}

/**
 * CTC emission provider for transcript forced alignment.
 * @param {Float32Array} mono16k  mono audio, already resampled to 16 kHz
 * @param {number} sampleRate     sample rate of mono16k (expected 16000)
 * @param {(p:object)=>void} [onProgress]  receives { phase, file?, progress? }
 */
export function localEmissionProvider(mono16k, sampleRate, onProgress) {
  return request('align', mono16k, sampleRate, onProgress);
}

/**
 * Whisper transcription provider — returns recognized text + word timestamps.
 * @param {Float32Array} mono16k  mono audio, already resampled to 16 kHz
 * @param {number} sampleRate     sample rate of mono16k (expected 16000)
 * @param {(p:object)=>void} [onProgress]  receives { phase, file?, progress? }
 */
export function localTranscriber(mono16k, sampleRate, onProgress) {
  return request('transcribe', mono16k, sampleRate, onProgress);
}

/** Tear the worker down (frees the loaded models). Optional cleanup hook. */
export function disposeSpeechWorker() {
  if (worker) { worker.terminate(); worker = null; }
  pending.clear();
}
