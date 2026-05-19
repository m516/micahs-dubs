import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// transformers.js statically references the onnxruntime-web WASM via
// `new URL('ort-wasm-...wasm', import.meta.url)`, so Vite emits a copy into
// dist/assets/. The speech worker pins ORT to our own vendored copies under
// public/ort/ (stable URL + correct MIME in dev and build), which makes that
// emitted copy ~23 MB of dead weight — strip it from the production bundle.
const stripOrphanOrtWasm = {
  name: 'strip-orphan-ort-wasm',
  apply: 'build',
  generateBundle(_options, bundle) {
    for (const file of Object.keys(bundle)) {
      if (/ort-wasm.*\.wasm$/.test(file)) delete bundle[file];
    }
  },
};

// Cross-origin isolation: makes SharedArrayBuffer available, which lets the
// onnxruntime-web WASM run multi-threaded (several-fold faster inference).
// Safe here because every asset is same-origin/self-hosted — no cross-origin
// resource needs CORP. Applied to both the dev and preview servers; for a
// production deploy, set the same two headers on your static host.
const crossOriginIsolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

// All dependencies are installed into node_modules and bundled by Vite (or
// vendored under public/ — see scripts/fetch-speech-assets.mjs). Nothing is
// loaded from a CDN at runtime.
//
// base: the app is published under the `/dubs/` path (S3/CloudFront + Pages).
// The speech worker reads import.meta.env.BASE_URL so its model + ORT URLs
// stay correct under that prefix.
export default defineConfig({
  base: '/dubs/',
  plugins: [react(), tailwindcss(), stripOrphanOrtWasm],
  server: { headers: crossOriginIsolation },
  preview: { headers: crossOriginIsolation },
});
