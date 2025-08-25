# Persian ASR with `faster-whisper` + chunking

This script splits a long audio file into 10-minute chunks with **FFmpeg**, then transcribes each chunk in **Persian (`fa`)** using **faster-whisper (CTranslate2)**.
Transcripts are appended to `./outputs/full_transcript.txt` as the program runs.

---

## Features

- Robust chunking via FFmpeg (`.m4a` kept lossless with `-c copy`)
- Voice Activity Detection (VAD) to skip silence and keep edges (`speech_pad_ms`)
- Safe Whisper thresholds restored (`compression_ratio_threshold`, etc.)
- Deterministic decoding (`temperature=0.0`) and beam search
- Writes each line to disk immediately (`flush()`), so you can open the file while it’s running

---

## 1) Requirements

- **Python 3.9+** (3.10–3.12 recommended)
- **FFmpeg** (CLI tool in your PATH)
- **Git LFS** (only if you plan to clone models from Hugging Face)
- A **CTranslate2 Whisper model** on disk (see below)

### Install FFmpeg

- **macOS (Homebrew):**

  ```bash
  brew install ffmpeg
  ```

- **Ubuntu/Debian:**

  ```bash
  sudo apt update && sudo apt install -y ffmpeg
  ```

- **Windows (Chocolatey or Scoop):**

  ```powershell
  choco install ffmpeg
  # or
  scoop install ffmpeg
  ```

---

## 2) Set up Python environment

```bash
# from the project root
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

pip install --upgrade pip
pip install faster-whisper
```

> `faster-whisper` bundles CTranslate2. If you have a GPU and want CUDA support, install the appropriate CTranslate2 wheels per its docs, then set `device="cuda"` in the code (see Tuning).

---

## 3) Get a CTranslate2 Whisper model

You need a **converted (CT2)** model folder on disk. Good default: multilingual **large-v3** or **medium**.

### Option A — download a ready CT2 model

- Popular ready-to-use repos:
  - `Systran/faster-whisper-large-v3`
  - `Systran/faster-whisper-medium`
- Download with Git LFS:

  ```bash
  git lfs install
  git clone https://huggingface.co/Systran/faster-whisper-large-v3 whisper-fa-ct2
  ```

  This creates a local folder named `whisper-fa-ct2/` that the script will use.

---

## 4) Project layout

- Put your source audio at: `./audios/call.m4a` (or change `AUDIO_FILE`).
- Ensure the model directory name matches `MODEL_DIR` in the script (`whisper-fa-ct2` by default).

---

## 5) Run

```bash
python transcribe.py
```

What happens:

1. FFmpeg splits `audios/call.m4a` into 10-minute chunks under `audios/chunks/`.
2. Each chunk is transcribed in **Persian** (`language="fa"`).
3. Lines are appended to `outputs/full_transcript.txt` **in real time**. You can open it while the script is running.

---

## 6) Configuration (in the script)

```python
AUDIO_FILE   = "./audios/call.m4a"
CHUNKS_DIR   = Path("./audios/chunks")
OUT_TEXT     = Path("./outputs/full_transcript.txt")
CHUNK_SECONDS = 600     # 10 minutes per chunk
MODEL_DIR    = "whisper-fa-ct2"
COMPUTE_TYPE = "int8"   # good CPU default (low memory)
```

**Notes**

- Increase `CHUNK_SECONDS` for fewer, larger chunks; decrease for memory-constrained machines.
- `COMPUTE_TYPE` common values: `"int8"`, `"int8_float16"`, `"float16"`, `"float32"`.
  - CPU: `"int8"` is fastest/lowest-RAM.
  - GPU: prefer `"float16"` and set `device="cuda"` (see below).

---

## 7) Tuning & GPU

To use GPU (CUDA), change the model init:

```python
model = WhisperModel(MODEL_DIR, device="cuda", compute_type="float16")
```

Other helpful knobs already set in the script:

- `vad_filter=True`, with:
  - `min_silence_duration_ms=500`
  - `speech_pad_ms=800`
- `condition_on_previous_text=False` (stabilizes long recordings when chunked)
- `temperature=0.0`, `beam_size=5`
- Safeguards: `compression_ratio_threshold=2.4`, `log_prob_threshold=-1.0`, `no_speech_threshold=0.6`

If you get overly aggressive silence skipping or clipped words at chunk boundaries, try:

- Increase `speech_pad_ms` (e.g., `1000–1200`)
- Increase `min_silence_duration_ms` (e.g., `800–1200`)
- Consider slightly overlapping chunks (requires changing the FFmpeg command to use `-segment_time_delta` style logic or re-encoding; current script keeps exact splits with `-c copy`)
