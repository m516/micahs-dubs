# Audio Retimer

Sequencer-based audio retiming app — chop up samples and mix them around, like
a non-interactive DJ. Built with React + Vite.

## Setup

```bash
npm install
npm run dev      # start the dev server
npm run build    # production build into dist/
npm run preview  # preview the production build
```

## Self-hosted dependencies

Every dependency is installed into `node_modules` and bundled by Vite — nothing
is fetched from a CDN at runtime:

- `react` / `react-dom` — UI runtime
- `lucide-react` — icon set
- `tailwindcss` — utility CSS (compiled at build time via PostCSS)
- `@fontsource/jetbrains-mono`, `@fontsource/major-mono-display` — fonts that
  were previously loaded from `fonts.googleapis.com`
- `@huggingface/transformers` — runs the speech models (see below); its
  onnxruntime-web WASM is vendored under `public/ort/`
- `hyphen` — Liang hyphenation patterns, used to split words into syllables

## Project structure

```
.
├── index.html                   # Vite entry HTML
├── vite.config.js                # Tailwind v4 plugin, COOP/COEP, ORT-wasm strip
├── scripts/
│   └── fetch-speech-assets.mjs   # vendors the speech models into public/models/
├── public/                       # static assets served as-is
│   ├── models/                   # vendored wav2vec2 + whisper models (committed)
│   └── ort/                      # vendored onnxruntime-web WASM (committed)
└── src/
    ├── main.jsx                  # app entry — mounts AudioRetimer, imports CSS
    ├── index.css                 # Tailwind v4 theme + named, role-based UI classes
    ├── assets/fonts/             # self-hosted VT323 pixel font
    ├── components/
    │   └── AudioRetimer.jsx      # React UI — the app component + its canvas/panels
    ├── audio/
    │   └── dsp.js                # pure DSP — FFT, phase vocoder, tempo, encode…
    ├── ctc/
    │   └── alignment.js          # pure CTC forced alignment + syllabification
    └── speech/
        ├── speech-worker.js      # Web Worker: runs wav2vec2 + whisper locally
        └── speechProvider.js     # main-thread bridge to the worker
```

## Speech models

Three transcript features run entirely in the browser — no server, no CDN —
in a shared Web Worker (`src/speech/`) so the UI stays responsive:

- **Transcribe** — `Xenova/whisper-base.en` (MIT) produces the transcript text
  plus per-word timestamps from the audio alone.
- **Auto-align (CTC)** — `Xenova/wav2vec2-base-960h` (Apache-2.0) recovers
  precise per-word timestamps from a known transcript via CTC forced alignment.
- **Time handles from transcript** — optionally drops draggable retiming
  handles on a source's clips at each word start, or each *syllable* start
  (`hyphen` splits words: "wizard" → 2 handles).

Both models' weights and the onnxruntime-web WASM are committed to the repo, so
a fresh clone runs with no extra downloads:

- `Xenova/wav2vec2-base-960h` (~95 MB int8) → `public/models/`
- `Xenova/whisper-base.en` (~77 MB int8) → `public/models/`
- onnxruntime-web WASM → `public/ort/`

`scripts/fetch-speech-assets.mjs` (run via `npm run fetch-models`) regenerates
them — needed only to update a model or to re-sync the ORT WASM after bumping
the `@huggingface/transformers` version.

At runtime the worker forces fully-local resolution (`allowRemoteModels = false`,
models from `/models/`, ORT WASM from `/ort/`). For multi-threaded (faster)
inference it relies on cross-origin isolation — `vite.config.js` sets the
required COOP/COEP headers on the dev and preview servers; replicate them on
your production host. A hosting page may still override the CTC model by
registering `window.__retimerEmissionProvider`; the CTC algorithmic core is
also exposed at `window.__retimerCtc` for testing.

Both pipelines are verified end to end under `.experiments/speech-verify/`.
