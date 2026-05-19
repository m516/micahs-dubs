/**
 * Vendors every runtime asset the in-browser speech models need, so the app
 * never touches a CDN at runtime:
 *
 *   1. onnxruntime-web WASM binaries  -> public/ort/
 *      (copied out of node_modules; transformers.js v4 otherwise pulls these
 *       from cdn.jsdelivr.net. Serving them from public/ gives a stable URL
 *       with the correct application/wasm MIME in both `vite dev` and `build`.)
 *   2. wav2vec2-base-960h (CTC forced alignment)  -> public/models/
 *   3. whisper-base.en   (automatic transcription) -> public/models/
 *      (downloaded once from the HuggingFace Hub, then served from our origin)
 *
 * Both asset trees are committed to the repo, so this script is normally only
 * needed to regenerate them — e.g. after bumping the @huggingface/transformers
 * version (to re-sync the ORT WASM) or to update a model. Run it manually with
 * `npm run fetch-models`. Idempotent: existing files are skipped.
 */
import { createWriteStream } from 'node:fs';
import { mkdir, copyFile, stat, access } from 'node:fs/promises';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

// onnxruntime-web ships several WASM builds; transformers.js v4's web build
// loads the plain build on Safari and the asyncify build everywhere else.
const ORT_FILES = [
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
];

// Each model lists the exact files transformers.js needs. We vendor only the
// int8-quantized ONNX weights (`dtype: 'q8'` selects the `*_quantized.onnx`).
const MODELS = [
  {
    repo: 'Xenova/wav2vec2-base-960h',          // CTC forced alignment, ~95 MB
    files: [
      'config.json', 'preprocessor_config.json', 'tokenizer.json',
      'tokenizer_config.json', 'vocab.json', 'special_tokens_map.json',
      'onnx/model_quantized.onnx',
    ],
  },
  {
    // Xenova export — its decoder ONNX carries cross-attention outputs, which
    // transformers.js needs for return_timestamps:'word'. The onnx-community
    // export omits them and only supports segment-level timestamps.
    repo: 'Xenova/whisper-base.en',              // transcription, ~77 MB
    files: [
      'config.json', 'generation_config.json', 'preprocessor_config.json',
      'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
      'vocab.json', 'merges.txt', 'added_tokens.json', 'normalizer.json',
      'onnx/encoder_model_quantized.onnx',
      'onnx/decoder_model_merged_quantized.onnx',
    ],
  },
];

const exists = (p) => access(p).then(() => true, () => false);

async function copyOrtWasm() {
  const src = join(root, 'node_modules', 'onnxruntime-web', 'dist');
  const dst = join(root, 'public', 'ort');
  await mkdir(dst, { recursive: true });
  for (const f of ORT_FILES) {
    const out = join(dst, f);
    if (await exists(out)) { console.log(`  skip   ort/${f}`); continue; }
    await copyFile(join(src, f), out);
    const { size } = await stat(out);
    console.log(`  copied ort/${f}  (${(size / 1e6).toFixed(1)} MB)`);
  }
}

async function downloadModel({ repo, files }) {
  const dst = join(root, 'public', 'models', repo);
  await mkdir(join(dst, 'onnx'), { recursive: true });
  for (const f of files) {
    const out = join(dst, f);
    if (await exists(out)) { console.log(`  skip   models/${repo}/${f}`); continue; }
    const url = `https://huggingface.co/${repo}/resolve/main/${f}`;
    process.stdout.write(`  fetch  ${repo}/${f} ... `);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
    await pipeline(Readable.fromWeb(res.body), createWriteStream(out));
    const { size } = await stat(out);
    console.log(`${(size / 1e6).toFixed(1)} MB`);
  }
}

console.log('Vendoring speech-model assets...');
await copyOrtWasm();
for (const m of MODELS) await downloadModel(m);
console.log('Done. All speech assets are self-hosted under public/.');
