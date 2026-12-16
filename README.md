# openwakeword-colab-2026 (Swedish & Home Assistant Edition)

A forked, modernized [openWakeWord](https://github.com/dscripka/openWakeWord) Colab notebook updated to run cleanly on **the latest Google Colab runtime (2026.10+ / Python 3.13, PyTorch 2.11, torchaudio 2.11, TensorFlow 2.21)** — pre-configured for **Swedish (`sv_SE`) wake words** and **Home Assistant (`wyoming-openwakeword`) `.tflite` + `.onnx` export**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hessius/openwakeword-colab-2026/blob/main/train_wakeword.ipynb)

---

## What this fork fixes (vs upstream `alfiedennen/openwakeword-colab-2026`)

### 1. Latest Google Colab (Python 3.13 / PyTorch 2.11 / torchaudio 2.11 / datasets 5.x)
No need to pin an older 2026.06 Colab runtime anymore:
- **Removed Python 3.13 blockers:** Dropped `piper-phonemize-cross` (no `cp313` wheel/sdist), `webrtcvad` (legacy sdist), `deep-phonemizer` (English-only & broken under PyTorch 2.6+ `weights_only=True`), and installed `openwakeword` with `--no-deps` so `speexdsp-ns` (no `cp313` wheel) cannot break setup.
- **Direct modern `piper-tts` (>= 1.9) ONNX synthesis:** Replaces the pinned `piper-sample-generator` clone and broken `rhasspy/piper` (`piper_train`) imports with native Python 3.13 `piper-tts` (`OHF-Voice/piper1-gpl`), which bundles `espeak-ng` phonemization and runs ONNX voices directly.
- **`torchaudio` 2.9–2.11+ `soundfile` shim:** Shims `torchaudio.load` (with `frame_offset` & `num_frames`), `torchaudio.info`, `set_audio_backend`, and `list_audio_backends` directly over `soundfile` — immune to `torchcodec`/FFmpeg ABI crashes.
- **No `datasets` / `torchcodec` for MIT Impulse Responses:** Downloads `davidscripka/MIT_environmental_impulse_responses` `16khz/*.wav` directly via `huggingface_hub.snapshot_download` (~5 sec).
- **NumPy 2.x & `torch_audiomentations` safety:** Patches `openwakeword/data.py` to allocate `float32` buffers cleanly and unwrap `ObjectDict.samples`.
- **Future-proof ONNX + direct `.tflite` export:** Exports single-file ONNX (`dynamo=False` with `dynamo=True` fallback) and builds an exact mathematically identical TensorFlow Lite model (`TFLITE_BUILTINS` float32 ops, input `[1, INPUT_FRAMES, 96]`, output `[1, 1]`) with zero `onnx-tf` dependency issues, cross-verified to `max_abs_diff < 1e-4`.

### 2. Swedish (`sv_SE`) Multi-Voice TTS & Adversarial Negatives
- **4 Swedish voices out of the box:** Rotates across all 3 Swedish Piper ONNX voices from `rhasspy/piper-voices` (`sv_SE-nst-medium` male, `sv_SE-alma-medium` female, `sv_SE-lisa-medium` female) plus **`facebook/mms-tts-swe`** on GPU as a 4th distinct voice, combined with boosted pitch-shift (`p=0.65`) and EQ/reverb/background noise augmentation.
- **Authentic Swedish adversarial negatives:** Replaces English-only CMUdict (`pronouncing`) + `deep-phonemizer` with an `espeak-ng -v sv` IPA Levenshtein neighbor miner + curated Swedish phonetic confusables (`bara bra`, `barbara`, `barnbarn`, `barberare`, `bärbar`, `barbord`, `bor bra`, etc.), prefix traps (`hej då`, `hej mamma`, `snälla du`, `ursäkta mig`, `hallå där`, `okej då`), and optional standalone-name rejection (`REJECT_STANDALONE_NAME = True` so casual mentions of `"barbro"` don't trigger).
- **Disjoint train/test adversarial split** (fixing upstream's train-into-test negative leakage) and **per-phrase recall reporting** so you can inspect every wake-word variation individually.
- **Optional real-voice mixing:** Drop 10–30 `.wav` recordings of your own voice into `/content/real_positive_clips/` before Section 11 to boost real-world recall even further.

### 3. Performance & Memory Optimizations
- **~30× faster training (~1–2 min vs ~35 min):** Loads `acav_train_subset.npy` (`float16`, 1.7 GB) into GPU VRAM (or RAM) and samples batches with vectorized indexing instead of 1.5M random mmap disk seeks, while increasing negative density to `B_POS=64, B_ANEG=64, B_ACAV=512`.
- **Zero-copy validation windows:** Uses `sliding_window_view` directly without materializing a 5.4 GB `float32` copy (safe on Free Colab T4 RAM!).
- **Fixed `augmentation_rounds > 1` & CPU ONNX threading:** Honors `AUGMENTATION_ROUNDS = 2` (fixing upstream `train.py`'s `n_total` truncation bug) and uses multi-core CPU threads (`os.cpu_count() // 2`) when running CPU `onnxruntime`.
- **Parallel FMA extraction & conversion:** Extracts only the ~1,900 MP3s needed (instead of all 8,000), converts in parallel with `ffmpeg` (~45 s vs ~5 min), validates `>= 3.0 s` duration to drop corrupt clips, and cleans up temporary files.
- **Dynamic `INPUT_FRAMES`:** Automatically adapts model input width if longer phrases need `> 2.0 s` (supported natively by Home Assistant's `pyopen-wakeword`).

---

## Wake-word variations (how many is too many?)

Pre-configured for Swedish **"Barbro"**:

```python
TARGET_PHRASE = [
    'hej barbro',
    'snälla barbro',
    'ursäkta barbro',
    'hallå barbro',
    'okej barbro',
]
MODEL_NAME = 'barbro'
LANGUAGE   = 'sv_SE'
```

**Can there be too many variations?** Yes:
- **Sweet spot: 3–5 variations sharing the same distinctive anchor (`barbro`)**, each 3–5 syllables (~0.8–1.4 s).
- **Why 10+ hurts:** The openWakeWord classifier only has 128 hidden units. Too many distinct prefixes split your positive training budget (lowering per-phrase recall) and cause **"anchor collapse"** — the model learns to ignore the prefix and trigger on bare `"barbro"` or similar Swedish phrases like `"bara bra"`.
- Keep `REJECT_STANDALONE_NAME = True` if you only want prefixed triggers (`"hej barbro"`, `"snälla barbro"`, etc.) and want casual mentions of Barbro ignored.

---

## Quickstart & Home Assistant Setup

1. Click **Open in Colab** above.
2. **Runtime → Change runtime type → L4 GPU + High RAM** (Colab Pro) or **T4 GPU** (Free Colab).
3. Edit Section 1 if you want to customize `TARGET_PHRASE` or `MODEL_NAME`.
4. **Runtime → Run all** (Pre-flight in Section 5 verifies TTS, audio I/O, and augmentation within ~20 s before large downloads start).
5. Download **`barbro.tflite`** (and **`barbro.onnx`**) from Section 15.

### Installing in Home Assistant (`wyoming-openwakeword`)
Home Assistant's official **openWakeWord** add-on loads **`.tflite`** files:
1. Copy `barbro.tflite` into **`/share/openwakeword/`** (via Samba, SSH, or Studio Code Server) — or into your `--custom-model-dir` if running standalone Docker (`rhasspy/wyoming-openwakeword`).
2. Restart the **openWakeWord** add-on / container.
3. Go to **Settings → Voice Assistants**, edit your Assist pipeline, and select **`barbro`** as the Wake Word.

---

## Credits

Forked from [alfiedennen/openwakeword-colab-2026](https://github.com/alfiedennen/openwakeword-colab-2026). Built on [openWakeWord](https://github.com/dscripka/openWakeWord), [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl), [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices), [facebook/mms-tts-swe](https://huggingface.co/facebook/mms-tts-swe), [ACAV100M](https://acav100m.github.io/), [MIT Impulse Responses](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses), and [FMA](https://github.com/mdeff/fma).

MIT License — see `LICENSE`.
