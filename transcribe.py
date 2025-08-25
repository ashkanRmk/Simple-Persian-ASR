from faster_whisper import WhisperModel
from pathlib import Path
import subprocess

AUDIO_FILE = "./audios/call.m4a"
CHUNKS_DIR = Path("./audios/chunks")
OUT_TEXT = Path("./outputs/full_transcript.txt")
CHUNK_SECONDS = 600 # 10 minutes
MODEL_DIR = "whisper-fa-ct2"
COMPUTE_TYPE = "int8"

def split_audio():
    CHUNKS_DIR.mkdir(exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y", "-i", AUDIO_FILE,
        "-f", "segment",
        "-segment_time", str(CHUNK_SECONDS),
        "-c", "copy",
        str(CHUNKS_DIR / "chunk_%03d.m4a")
    ]
    print("Splitting audio into chunks...")
    subprocess.run(cmd, check=True)

def list_chunks():
    return sorted(CHUNKS_DIR.glob("chunk_*.m4a"))

def main():
    split_audio()
    model = WhisperModel(MODEL_DIR, compute_type=COMPUTE_TYPE)

    results = []

    for chunk in list_chunks():
        print(f"Transcribing {chunk.name} …")

        segments, info = model.transcribe(
            str(chunk),
            language="fa",
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=500,   # a bit less aggressive than 2s default
                speech_pad_ms=800              # pad edges so words at boundaries aren't lost
            ),
            condition_on_previous_text=False,  # <— key for long recordings
            temperature=0.0,                   # deterministic, reduces rambly output
            beam_size=5,                       # default in faster-whisper (keep explicit)
            compression_ratio_threshold=2.4,   # restore Whisper’s safeguards
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        with OUT_TEXT.open("a", encoding="utf-8") as f:
            for segment in segments:
                results.append(segment.text)
                print("  →", segment.text)
                print("Saving to", OUT_TEXT)
                f.write(f"{segment.text}\n")
                f.flush()

    print("Done!")

if __name__ == "__main__":
    main()
