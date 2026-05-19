# AudioRetimer: Browser-Only Forced Alignment for Speech and Sung Vocals

## TL;DR

- **Top recommendation:** Use `Xenova/wav2vec2-base-960h` (94M params, 378 MB fp32 ONNX, Apache-2.0) via `@huggingface/transformers` + `onnxruntime-web`, then run a ~50-line CTC Viterbi (the `torchaudio.functional.forced_align` algorithm) in JavaScript against your already-tokenized transcript. This gives you character/word-level timestamps fully in-browser. Derive syllable and phoneme tiers by post-aligning words with a CMUdict + maximum-onset syllabifier. Snap the resulting word boundaries to your existing SnapTrack onset events (within ±100 ms) to clean up. For multilingual or low-quality audio, swap in `onnx-community/mms-300m-1130-forced-aligner-ONNX` (1.26 GB, CC-BY-NC, 158 languages) — but the license rules it out for commercial deployments.
- **Sung vocals are genuinely hard and partly out of reach in-browser.** No CC-licensed, browser-portable model is trained on singing. Plan for ~1–4 s mean alignment error with off-the-shelf wav2vec2 on a cappella vocals (vs. Stoller, Ewert & Dixon 2019's "End-to-end Lyrics Alignment for Polyphonic Music Using an Audio-to-Character Recognition Model" (arXiv:1902.06797), which states: "With a mean alignment error of 0.35s on a standard dataset our system outperforms the state-of-the-art by an order of magnitude" — but trained on 44,000+ Spotify-internal songs and not available as ONNX). Your 2–10 Hz syllable-rate envelope detection is a real asset here; use it as a prior to constrain Viterbi and as a post-hoc snap target on held vowels / melisma.
- **Whisper word timestamps work in transformers.js today** (`return_timestamps: 'word'` on `Xenova/whisper-tiny.en`), but Whisper timestamps come from cross-attention DTW and are noisier than CTC alignment; Whisper is also not transcript-conditionable in a true forced-alignment sense and hallucinates badly on instrumental gaps and sustained singing. Use Whisper only as a fallback when the user has no transcript.

## Key Findings

1. **Forced alignment, when the transcript is known, is a *solved* algorithm:** Viterbi over CTC posteriors (per Kürzinger et al. 2020's "CTC-Segmentation of Large Corpora for German End-to-end Speech Recognition," arXiv:2007.09127). The only real question is which acoustic model produces those posteriors in-browser and which alignment cleanup runs on top.
2. **Two model families are browser-ready today via ONNX Runtime Web / transformers.js:**
   - Character-CTC: `Xenova/wav2vec2-base-960h` (94M, 378 MB fp32, Apache-2.0, English-only); related `onnx-community/wav2vec2-large-xlsr-english-ONNX` (315M, 1.26 GB).
   - MMS forced-aligner: `onnx-community/mms-300m-1130-forced-aligner-ONNX` (315M, 1.26 GB, **CC-BY-NC-4.0**, 158 languages, specifically trained for forced alignment). Direct transformers.js example in the model card.
3. **Phoneme-output wav2vec2 (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`) is NOT readily browser-deployable.** No ONNX export exists on the Hub; transformers.js does not implement `Wav2Vec2PhonemeCTCTokenizer` (the Python version requires `phonemizer` + `espeak-ng` system libs); you'd need to hand-export the model and bundle an espeak-ng WASM. ~1–2 weeks of engineering, not 2 hours.
4. **Whisper in browser is mature:** whisper.cpp WASM and `whisper-web` both run tiny/base/small models; transformers.js v3 returns word timestamps out of the box. But for **sung vocals**, AssemblyAI's September 2021 blog "How Well Does AI Transcribe Song Lyrics?" (Yujian Tang) reported R&B average WER 0.715 across tested songs (ranging from 0.473 for Drake "Hotline Bling" to 0.819 for Miguel "Adorn"), and pop ranging 0.593 (Taylor Swift "Wildest Dreams") to 0.878 (Michael Jackson "Thriller"). The Jam-ALT benchmark paper (Cifka et al., ISMIR 2024, arXiv:2311.13987) further reports that "vocal separation generally degraded the results for Whisper… with separated vocals as input, Whisper often outputs a transcript in the wrong language." (A 2025 follow-up by Syed et al., arXiv:2506.15514, shows separation *can* help if used purely as a VAD.)
5. **Sung-vocals SOTA (Stoller 2019, Wave-U-Net, 0.35 s mean alignment error on Mauch dataset) is not available as ONNX** and its weights derive from a 44,000-song Spotify-internal training corpus. The MIREX lyrics-alignment lineage (Mauch, Fujihara, Goto 2012; Gupta 2019; MSTRE-Net 2021) is research-only.
6. **Your existing 2–10 Hz syllable-rate envelope detector is genuinely useful as a prior** — it can prune the Viterbi search band (Sakoe-Chiba style) and resolve melisma where the acoustic model produces multiple plausible alignments.

## Details

### Forced-alignment algorithm families

| Family | How it works | Browser viability |
|---|---|---|
| **HMM/GMM** (Montreal Forced Aligner, Gentle/Kaldi, HTK, P2FA) | Acoustic GMM-HMMs over MFCCs + pronouncing dictionary + Viterbi decoding constrained to the transcript graph | **No.** All require Kaldi or HTK; no WASM port exists. Gentle is a Python+Kaldi server. |
| **DTW-against-TTS** (Aeneas) | Synthesize the transcript with TTS (eSpeak), MFCC both signals, Sakoe-Chiba DTW. Aeneas's own documentation states verbatim: "Audio is assumed to be spoken: not suitable for song captioning, YMMV for CC applications." | **Reimplementable in JS.** ~1000 LOC including MFCC + DTW. Word-level only; precision worse than CTC methods. Piper TTS + a JS MFCC library is feasible (Piper runs 3–5× realtime in WASM per the OfflineTTS Piper page: "Piper is optimized for CPU inference via WebAssembly, generating audio 3-5x faster than realtime on standard hardware"). |
| **CTC-Segmentation** (Kürzinger 2020) | Forward-pass an end-to-end CTC ASR (wav2vec2, Whisper-CTC heads), build a trellis of `P(label_j @ frame_t)`, Viterbi-backtrack constrained to the transcript token sequence. The paper notes this "generates more accurately aligned segments when compared to Viterbi- or DTW-based algorithms." | **✅ Native fit.** This is the algorithm `torchaudio.functional.forced_align` implements and the right choice. |
| **Whisper cross-attention DTW** | Decoder cross-attention maps token positions to audio frames; DTW over the attention matrix gives word timestamps | **✅ in transformers.js v3** via `return_timestamps: 'word'`. But you don't get to *condition* on a known transcript (Whisper can be *prompted*, but the decoder is still free-running and may hallucinate). |
| **End-to-end lyrics** (Stoller Wave-U-Net 2019, MSTRE-Net 2021) | Trained on polyphonic music with line-level annotations; 0.35 s MAE | **Not available as ONNX.** Weights are not publicly released as deployable artifacts. |

### Browser-viable libraries and models (concrete)

**transformers.js / onnxruntime-web stack:**
- `Xenova/wav2vec2-base-960h` — 94M params, 378 MB fp32 ONNX, Apache-2.0, English. WER 3.4/8.6 on LibriSpeech test-clean/-other (from the facebook/wav2vec2-base-960h model card). Outputs character logits over a 32-token vocab. **This is the workhorse.** The model card states verbatim: "https://huggingface.co/facebook/wav2vec2-base-960h with ONNX weights to be compatible with Transformers.js."
- `onnx-community/mms-300m-1130-forced-aligner-ONNX` — 315M params, 1.26 GB fp32, **CC-BY-NC-4.0**, 158 languages, specifically trained for forced alignment. No quantized variants on the Hub yet. License blocks commercial use. The PyPI `ctc-forced-aligner` page states: "The model MMS_FA is published by the authors of Scaling Speech Technology to 1,000+ Languages Pratap et al., 2023 under CC-BY-NC 4.0 License."
- `onnx-community/wav2vec2-large-xlsr-english-ONNX` — 1.26 GB fp32, Apache-2.0, similar accuracy to the base model in clean conditions.
- **Whisper:** `Xenova/whisper-tiny.en` (39M, ~75 MB quantized) and `Xenova/whisper-base.en` (74M, ~140 MB) run well in-browser; transformers.js returns word timestamps via `return_timestamps: 'word'`. The model card snippet shows: `output = await transcriber(url, { return_timestamps: 'word' })` producing chunks like `{ "text": " And", "timestamp": [0, 0.78] }`.

**whisper.cpp WASM:** The official `examples/whisper.wasm` README states verbatim: "The performance is not great but you should be able to achieve x2 or x3 real-time for the tiny and base models on a modern CPU and browser (i.e. transcribe a 60 seconds audio in about ~20-30 seconds). … The example is capable of running all models up to size small inclusive." Uses WASM SIMD 128-bit intrinsics — works on all current Chrome/Firefox/Safari.

**sherpa-onnx WASM:** Has full WASM ASR/KWS/TTS builds (k2-fsa/sherpa-onnx), but its alignment offering is not as clean as a direct wav2vec2+JS-Viterbi path. Useful if you also want streaming Zipformer ASR.

**Vosk-browser (`vosk-browser` on npm):** Kaldi WASM port, returns word timestamps natively in the JSON. Models are 40 MB (small-en) to 1.8 GB (en-us). Confidence + start/end per word: `{ conf, start, end, word }`. But it's free-form ASR — to do *forced* alignment you'd post-hoc align Vosk's hypothesized words to your transcript, losing accuracy on disagreement. Newer fork `Vosklet` (msqr1/Vosklet) advertises itself as "A fast, lightweight, actively maintained speech recognizer in the browser with total brotlied (used by JSDelivr) size of under a megabyte (614 KB)."

**PocketSphinx.js:** Older (BSD), supports JSGF grammars (which is one way to do forced alignment), but acoustic models are weak relative to wav2vec2.

**Aeneas in JS:** No port exists, but the algorithm (eSpeak → MFCC → Sakoe-Chiba DTW) is reimplementable. Use Piper WASM + a JS MFCC library. Aeneas itself warns it's "not suitable for song captioning."

### How CTC forced alignment actually works (algorithm)

Given:
- `emission[T, V]`: log-probabilities from wav2vec2 over `T` frames (each frame = 20 ms for wav2vec2-base) and `V`=32 characters including blank `|`.
- `tokens[N]`: the transcript expanded into the model's vocab IDs.

Build a `(T+1) × (N+1)` trellis:
```
trellis[t+1, j] = max(
  trellis[t, j]     + emission[t, blank],          // stay on blank
  trellis[t, j-1]   + emission[t, tokens[j-1]]     // emit token j-1
)
```
Backtrack from `trellis[T, N]` to recover the frame index where each token first emitted. Merge consecutive identical tokens; group token spans by word boundaries (where `tokens[k] == '|'`). This is `torchaudio.functional.forced_align` and ~50 lines of JS.

Frame rate: wav2vec2-base produces one frame every 20 ms (320 samples @ 16 kHz). That's your alignment resolution — about ±20 ms intrinsic accuracy on clean speech, which is below human syllable perception threshold.

### Mapping to AudioRetimer's data model

Your existing structure: `words: [{t, text}]` with `/` user-inserted syllable splits.

Proposed nested output:
```ts
type AlignedWord = {
  t: number;          // start time, source seconds
  end: number;        // end time (NEW: derived from CTC span)
  text: string;       // word text (no '/')
  confidence: number; // mean CTC posterior over the word's frames
  syllables: AlignedSyllable[];
};
type AlignedSyllable = {
  t: number; end: number; text: string;
  phonemes?: AlignedPhoneme[];
};
type AlignedPhoneme = { t: number; end: number; ipa: string; };
```

The existing `{t, text}` API stays intact — `t` is just now the *aligned* start time instead of the manually-dragged one. Backward compatible.

### Syllable and phoneme tiers from word alignment

1. **Word → phoneme dictionary lookup:** Use **CMUdict** (133k English words, includes ARPAbet pronunciations) — there's `cmu-pronouncing-dictionary` on npm (~7 MB JSON). For words not in CMUdict, fall back to G2P (grapheme-to-phoneme) — `epitran` doesn't have a JS port but a small G2P-en transformer is on transformers.js (`Xenova/g2p-en`).
2. **Phoneme → syllable:** Apply the **maximum onset principle** (a.k.a. onset maximization): given phonemes between two vowels, assign as many consonants as possible to the *following* syllable, constrained by language-valid onset clusters. The Penn Phonetics Lab's pre-syllabified CMUdict (Bartlett, Kondrak & Cherry, NAACL-HLT 2009, "On the Syllabification of Phonemes," reported "98% words in the CELEX dictionary" correctly syllabified) can be shipped directly as JSON (cmudict.0.6d.syl) — skip the runtime algorithm.
3. **Time-distributing syllables within a word:** Once you have a syllable count and approximate vowel positions (from the CMUdict ARPAbet phonemes), use the wav2vec2 character-level alignment as an anchor: each vowel character (`A E I O U`) inside the word's CTC span gives a vowel-nucleus time. Pin syllable boundaries between adjacent vowel nuclei using maximum onset; or, for sung audio, snap nucleus times to local maxima in your 2–10 Hz syllable-rate envelope.
4. **User `/` overrides:** Where the user has inserted manual `/` splits, use those as hard boundaries — auto-syllabification only fills gaps between `/` marks.

### Sung vocals — honest assessment

**What works:**
- A cappella vocals with clear diction (folk, hymn, slow ballad): wav2vec2-base often gets within 200–500 ms per word. Pre-processing with a DC-blocker and gentle compression helps. Adding a `<star>` token to the CTC vocab (per torchaudio's `Wav2Vec2FABundle` / MMS_FA pipeline) lets the aligner skip ad-libs and "ooohs."
- Your 2–10 Hz syllable-rate envelope is *exactly* the right band — singing-voice studies (Mauch, Fujihara & Goto 2012; Gupta et al. 2019) all use similar features. Use it as a constraint, not a primary signal.

**What breaks:**
- **Held vowels / sustained notes:** wav2vec2 collapses a 4-second held "loooove" to a single character span; the rest gets eaten by blanks. **Mitigation:** detect held-vowel regions where the CTC emission for one vowel character stays high across many frames; force-stretch the syllable end time to cover the high-emission window, rather than the first emission frame.
- **Melisma (one syllable, multiple pitches):** Pitch tracking gets noisy and disagrees with text-aligned syllable boundaries. **Mitigation:** treat melismatic syllables as "elastic" — the aligned `end` time stretches without subdividing.
- **Vibrato (~5–7 Hz pitch modulation):** Smears formants, mildly hurts wav2vec2 accuracy on vowel identity but rarely breaks alignment of consonants (which carry most CTC entropy anyway).
- **Glissando:** Brief; CTC handles it.
- **Hallucinated frames (Whisper specifically):** Cifka et al. (Jam-ALT, ISMIR 2024) document that "with separated vocals as input, Whisper often outputs a transcript in the wrong language." Multiple recent papers (LyricWhiz, VietLyrics arXiv:2510.22295) document Whisper "wrongly recognizes the audio as Thai or other languages regularly" on non-English singing. **Do not use Whisper for sung-vocal forced alignment.**
- **Pre-separation with Demucs/HTDemucs HURTS Whisper on long-form lyrics** (Jam-ALT 2024), though it tends to help wav2vec2-style CTC models per Syed et al. (arXiv:2506.15514). For your use case (a cappella or close to it), separation is not needed.

**Expected accuracy** on a cappella singing with wav2vec2-base-960h + your snap-to-onset hybrid: roughly 200–800 ms mean word-boundary error on slow songs, 500–1500 ms on faster songs with melisma. Compare to Stoller, Durand & Ewert 2019's 0.35 s on polyphonic Mauch dataset (but with a song-trained model you can't run).

### Hybrid with existing SnapTrack onset/cadence

Your snap events at `(t, confidence)` are gold. Two integration points:

1. **Pre-Viterbi search constraint:** Use the cadence period (1/syllable rate) to define a Sakoe-Chiba band width in the trellis. If the syllable rate is 4 Hz (250 ms/syllable) and the transcript has 16 syllables, expected total length is ~4 s. Constrain the trellis diagonal to ±2× that span around the linear-distribution prior. This both speeds up Viterbi and prevents pathological alignments to silence regions.
2. **Post-Viterbi snap:** For each aligned word boundary `t_word`, find the nearest high-confidence onset event within ±150 ms. If found and the CTC posterior of the original alignment was lower than some threshold (e.g., < −2.5 logprob), snap. This handles cases where the acoustic model is uncertain but the percussive/spectral cue is strong.

Pseudocode:
```js
function snapToOnsets(alignedWords, snapEvents, opts={tol: 0.15, confThresh: 0.6}) {
  for (const w of alignedWords) {
    const nearby = snapEvents.filter(e => Math.abs(e.t - w.t) < opts.tol);
    if (nearby.length === 0) continue;
    const best = nearby.reduce((a,b) => b.confidence > a.confidence ? b : a);
    if (best.confidence > opts.confThresh && w.confidence < opts.confThresh) {
      w.t = best.t;
    }
  }
  return alignedWords;
}
```

### Concrete integration recommendation

**Data flow:**
```
AudioBuffer (any SR)
  → resample to 16 kHz mono (existing phase vocoder or OfflineAudioContext)
  → Float32Array of samples
  → transformers.js Wav2Vec2ForCTC.forward(samples) → emission[T, 32]  (~20ms/frame)
  → tokenize transcript on [whitespace] (treat '/' as word-internal syllable marker)
  → expand transcript to char-token IDs separated by '|' (word boundary in wav2vec2 vocab)
  → JS Viterbi forced_align(emission, tokens) → frame spans per char
  → group char spans into word spans (between '|') → [{t, end, text, confidence}]
  → snapToOnsets(words, existingSnapEvents)
  → for each word:
       - CMUdict lookup → ARPAbet phones
       - pre-syllabified CMUdict → syllable groups
       - locate vowel-character frames within word's CTC span → syllable nuclei
       - assign syllable boundaries via max-onset, respecting user '/' splits
  → emit nested AlignedWord[]
```

**UX:** Run on button click ("Auto-align"), not on upload. wav2vec2-base on a 60-second clip is ~10–15 s of CPU work on a 2020 MacBook Pro; with int8 quantization (~207 MB model) and WebGPU on `onnxruntime-web` 1.18+, expect 3–5×. On a 2018 laptop or mid-tier Android, budget 20–60 s for a 60 s clip. Show a progress bar; do the work in a Web Worker. Model download is a one-time 95–378 MB hit (cache via `Cache API` or OPFS).

**Fallback chain:**
1. If transcript is known → wav2vec2-base-960h + JS Viterbi (this report's main recommendation).
2. If transcript is empty → Whisper-tiny.en via transformers.js, return word timestamps.
3. If language ≠ English → switch to `onnx-community/mms-300m-1130-forced-aligner-ONNX` (warn user about CC-BY-NC license) or Whisper multilingual.

### Specific libraries (concrete pointers)

- **transformers.js v3+:** `@huggingface/transformers` on npm. `pipeline('automatic-speech-recognition', 'Xenova/wav2vec2-base-960h')`. WebGPU supported in v3.
- **onnxruntime-web:** `onnxruntime-web` on npm. Use directly if you want fine control over the emission tensor (transformers.js's `pipeline` handles ASR end-to-end but hides the logits; use `AutoModelForCTC.from_pretrained` + manual `.forward` to get raw emissions).
- **whisper-web:** github.com/xenova/whisper-web (WebGPU + WASM Whisper demo).
- **sherpa-onnx WASM:** github.com/k2-fsa/sherpa-onnx, `wasm/asr/` build.
- **vosk-browser:** github.com/ccoreilly/vosk-browser, `vosk-browser` on npm.
- **Vosklet:** github.com/msqr1/Vosklet — fast lightweight Vosk fork, <1 MB brotlied JS.
- **Piper TTS WASM:** github.com/Mintplex-Labs/piper-tts-web — for DTW-against-TTS as a fallback.
- **CMUdict JSON:** `cmu-pronouncing-dictionary` on npm.
- **Pre-syllabified CMUdict:** webdocs.cs.ualberta.ca/~kondrak/cmudict.html (cmudict.0.6d.syl).
- **Reference algorithm:** docs.pytorch.org/audio/stable/tutorials/ctc_forced_alignment_api_tutorial.html — read once; port forward + backtrack to JS.

## Recommendations

**Stage 1 (1–2 days):** Wire up `Xenova/wav2vec2-base-960h` via transformers.js. Get raw character emissions. Port `forced_align` from the torchaudio tutorial to JS (forward DP + backtrack, ~50 lines). Tokenize your transcript on whitespace (strip `/`), insert `|` between words, map to wav2vec2 vocab IDs. Output `{t, end, text}` per word. **Threshold to advance:** mean word-boundary error < 250 ms on a clean spoken test clip.

**Stage 2 (2–3 days):** Add SnapTrack hybridization — both pre-Viterbi band constraint from your syllable-rate envelope, and post-Viterbi snap-to-onset within ±150 ms when CTC confidence is low. Add `<star>` token padding around the transcript for ad-lib robustness. **Threshold:** sung a cappella clip mean error < 800 ms.

**Stage 3 (2–4 days):** Add syllable tier. Ship pre-syllabified CMUdict; G2P fallback via `Xenova/g2p-en`; vowel-nucleus alignment using wav2vec2 character emissions; respect user `/` overrides as hard splits.

**Stage 4 (optional):** Phoneme tier. If you really need IPA-level alignment, the path is: hand-export `facebook/wav2vec2-lv-60-espeak-cv-ft` to ONNX (~1.26 GB), bundle espeak-ng-wasm from Piper, build the IPA vocab map, load via raw `onnxruntime-web` (bypass transformers.js tokenizer). Budget a week. Alternative: map CMUdict ARPAbet phones onto the wav2vec2-character CTC frame timings proportionally — much less accurate but ships in an hour.

**Stage 5 (deferred):** WebGPU acceleration. transformers.js v3 already supports it; verify your bundle is using the `webgpu` execution provider. Expected 3–5× speedup on Chrome/Edge with discrete GPU.

**Skip:** Whisper as a forced aligner for sung vocals. The hallucination and language-detection problems are too severe.

**Skip unless multilingual:** MMS forced-aligner. CC-BY-NC blocks commercial use; the model is 13× larger than wav2vec2-base for marginal English gains.

**Benchmarks that should change recommendations:**
- If mean alignment error on sung a cappella exceeds 1.5 s after Stage 2, consider DTW-against-Piper-TTS as a complementary signal.
- If model download size becomes a UX blocker (>300 MB cold start), drop to int8-quantized wav2vec2-base (~207 MB) or use Whisper-tiny (~75 MB) for non-critical alignment.
- If Whisper.cpp WASM benchmarks improve dramatically on singing (no current evidence), revisit.

## Caveats

- **Browser memory:** Loading a 378 MB ONNX model into `onnxruntime-web` peaks around 800 MB–1.2 GB during initial decode. iOS Safari is documented to expose limited RAM to web content — WebKit Bugzilla #268816 (filed 2024-02-06) reports that an iPad Pro M1 with 8 GB RAM "offers a website only 1.88 GB of RAM" via UInt8Array, with WebKit engineer Alexey Proskuryakov confirming "there are different memory limits in play for web content on iOS" governed by the WebContent process and iOS Jetsam subsystem. Older iPhones will OOM well below 1 GB. Mitigate by quantizing to int8 (~207 MB peak) or shipping the Whisper-tiny fallback for mobile.
- **First-load latency:** Cold model download is one-time but slow (30–90 s on a 50 Mbps connection for the 378 MB model). Show a clear progress UI and persist to OPFS/Cache API.
- **Singing accuracy is fundamentally limited** by the lack of a deployable singing-trained model. Stoller, Durand & Ewert 2019's 0.35 s SOTA is research code on private Spotify data. Be honest with users that auto-align is a 70–90% solution for singing and they'll still drag some labels.
- **Whisper word timestamps are noisier than CTC** (cross-attention DTW vs. CTC Viterbi). Zusag, Wagner & Thallinger (2024) "CrisperWhisper: Accurate Timestamps on Verbatim Speech Transcriptions," Proc. Interspeech 2024, pp. 1265–1269 (doi:10.21437/Interspeech.2024-731) tightens this with a re-trained tokenizer, stating they "demonstrate that carefully adjusting the tokenizer of the Whisper speech recognition model significantly improves the precision of word-level timestamps when applying dynamic time warping to the decoder's cross-attention scores" — but CrisperWhisper is not available in transformers.js today.
- **Aeneas explicitly excludes singing** in its documented limitations ("not suitable for song captioning"). Don't expect DTW-against-TTS to magically work better than wav2vec2 on sung vocals — it generally works worse, because TTS produces speech rhythm, not song rhythm.
- **License hygiene:** `Xenova/wav2vec2-base-960h` and OpenAI Whisper are commercially permissive (Apache-2.0 / MIT). MMS forced-aligner is CC-BY-NC-4.0. CMUdict is BSD-style; pre-syllabified CMUdict requires citing Bartlett, Kondrak & Cherry NAACL-HLT 2009 "On the Syllabification of Phonemes." Piper TTS models are MIT.
- **CTC alignment fails silently on out-of-vocabulary words** when the transcript has, e.g., proper nouns the acoustic model can't pronounce. The `<star>` token mitigation (Pratap et al., torchaudio Wav2Vec2FABundle) helps; otherwise budget for the occasional missed-word fallback to linear interpolation.
- **The 20 ms frame resolution is your floor** for wav2vec2-base. For ultra-precise (sub-20 ms) onset alignment, snap to your existing high-resolution onset detector, not the aligner.