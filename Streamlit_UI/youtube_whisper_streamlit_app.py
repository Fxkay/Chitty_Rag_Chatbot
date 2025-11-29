import io
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import List, Tuple, Optional

import streamlit as st

from faster_whisper import WhisperModel
import torch


# -----------------------------
# Utility helpers
# -----------------------------
def slugify(text: str) -> str:
    """Turn a title or URL into a filesystem-safe slug."""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text.strip("-") or "untitled"


def run(cmd: List[str]) -> None:
    """Run a shell command and raise if it fails."""
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n\nSTDERR:\n{result.stderr}"
        )


def download_youtube_audio(url: str, output_dir: Path) -> Tuple[Path, str]:
    """
    Download audio-only track from a YouTube URL using yt-dlp.

    Returns:
        (path_to_audio_file, video_title)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Use title as filename; audio-only in mp3 format
    output_template = str(output_dir / "%(title)s.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--extract-audio",
        "--audio-format",
        "mp3",
        "-o",
        output_template,
        url,
    ]
    run(cmd)

    # Find downloaded file (yt-dlp prints it, but we'll glob to be safe)
    files = list(output_dir.glob("*.mp3"))
    if not files:
        raise RuntimeError("Audio download failed; no .mp3 file found.")

    # Assume the newest file is the one we just downloaded
    audio_path = max(files, key=lambda p: p.stat().st_mtime)
    title = audio_path.stem
    return audio_path, title


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds into SRT timestamp format (HH:MM:SS,mmm)."""
    millis = int(round(seconds * 1000))
    hours = millis // 3_600_000
    millis %= 3_600_000
    minutes = millis // 60_000
    millis %= 60_000
    secs = millis // 1000
    millis %= 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds into WebVTT timestamp format (HH:MM:SS.mmm)."""
    millis = int(round(seconds * 1000))
    hours = millis // 3_600_000
    millis %= 3_600_000
    minutes = millis // 60_000
    millis %= 60_000
    secs = millis // 1000
    millis %= 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def write_srt(segments, path: Path) -> None:
    """Write an SRT file from a list of segments."""
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp_srt(seg["start"])
        end = format_timestamp_srt(seg["end"])
        text = seg["text"].strip()
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")  # blank line
    path.write_text("\n".join(lines), encoding="utf-8")


def write_vtt(segments, path: Path) -> None:
    """Write a WebVTT file from a list of segments."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = format_timestamp_vtt(seg["start"])
        end = format_timestamp_vtt(seg["end"])
        text = seg["text"].strip()
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------
# Whisper model setup
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_model(model_size: str) -> WhisperModel:
    """
    Load a faster-whisper model once and cache it across Streamlit reruns.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return model


def transcribe_audio(
    model: WhisperModel,
    audio_path: Path,
    language: Optional[str],
    vad_filter: bool,
) -> Tuple[List[dict], dict]:
    """
    Run transcription on an audio file with faster-whisper.

    Returns:
        (segments, info_dict)
    """
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language or None,
        vad_filter=vad_filter,
        beam_size=5,
    )
    segments_list = []
    for seg in segments_iter:
        segments_list.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": seg.text.strip(),
            }
        )

    info_dict = {
        "language": info.language,
        "language_probability": float(info.language_probability),
        "duration": float(info.duration),
    }
    return segments_list, info_dict


def zip_directory(directory: Path) -> bytes:
    """Zip all files in a directory and return zip bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in directory.glob("*"):
            zf.write(file_path, arcname=file_path.name)
    buffer.seek(0)
    return buffer.read()


# -----------------------------
# Streamlit UI
# -----------------------------
def main() -> None:
    st.set_page_config(
        page_title="YouTube → Whisper Transcriber",
        page_icon="🎧",
        layout="wide",
    )

    st.title("🎧 YouTube → Whisper-Only Transcription")
    st.markdown(
        """
This app downloads audio from one or more YouTube URLs and transcribes them using **faster-whisper**.

Per video you can get:

- Plain text transcript (`.txt`)
- Optional subtitles: `.srt` and/or `.vtt`
- A `.segments.json` file with timings and text

All processing happens on your machine — make sure you have `ffmpeg` and `yt-dlp` installed.
        """
    )

    # -------------------------
    # Sidebar configuration
    # -------------------------
    st.sidebar.header("⚙️ Settings")

    urls_input = st.sidebar.text_area(
        "YouTube URL(s)",
        placeholder="Paste one URL per line,\nor separate multiple URLs with commas.",
        height=150,
    )

    model_size = st.sidebar.selectbox(
        "Whisper model size",
        options=[
            "tiny",
            "base",
            "small",
            "medium",
            "large-v2",
            "large-v3",
        ],
        index=2,  # default: small
        help="Larger models are more accurate but slower and heavier.",
    )

    language = st.sidebar.text_input(
        "Language code (optional)",
        value="",
        placeholder="e.g. en, fr, es — leave blank for auto-detect",
    )

    vad_filter = st.sidebar.checkbox(
        "Enable VAD (voice activity detection) filter",
        value=True,
        help="Can improve quality on noisy audio but adds a bit of overhead.",
    )

    generate_srt = st.sidebar.checkbox("Generate SRT (.srt) subtitles", value=True)
    generate_vtt = st.sidebar.checkbox("Generate VTT (.vtt) subtitles", value=True)

    output_root = Path(st.sidebar.text_input("Output folder", value="outputs"))

    st.sidebar.markdown("---")
    st.sidebar.info(
        "Tip: On first run, loading the model may take some time.\n"
        "Subsequent transcriptions will be much faster."
    )

    # -------------------------
    # Main action button
    # -------------------------
    col1, col2 = st.columns([1, 3])
    with col1:
        start_btn = st.button("🚀 Transcribe", type="primary")
    with col2:
        st.write("")

    if not start_btn:
        st.stop()

    # -------------------------
    # Parse URLs
    # -------------------------
    if not urls_input.strip():
        st.error("Please enter at least one YouTube URL.")
        st.stop()

    # Split by newlines and commas
    raw_parts = re.split(r"[\n,]+", urls_input)
    urls = [u.strip() for u in raw_parts if u.strip()]

    if not urls:
        st.error("No valid URLs found.")
        st.stop()

    st.write(f"Found **{len(urls)}** URL(s) to process.")

    # -------------------------
    # Load model
    # -------------------------
    with st.spinner(f"Loading faster-whisper model: `{model_size}` …"):
        try:
            model = load_model(model_size)
        except Exception as e:
            st.error(f"Failed to load Whisper model `{model_size}`:\n\n{e}")
            st.stop()

    # Ensure output root exists
    output_root.mkdir(parents=True, exist_ok=True)
    audio_root = output_root / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)

    results = []

    # -------------------------
    # Process each URL
    # -------------------------
    for idx, url in enumerate(urls, start=1):
        st.markdown(f"### [{idx}/{len(urls)}] Processing URL")
        st.code(url, language="text")

        try:
            with st.spinner("⬇️ Downloading audio with yt-dlp…"):
                audio_path, title = download_youtube_audio(url, audio_root)

            slug = slugify(title or url)
            video_dir = output_root / slug
            video_dir.mkdir(parents=True, exist_ok=True)

            with st.spinner("🧠 Running Whisper transcription…"):
                segments, info = transcribe_audio(
                    model=model,
                    audio_path=audio_path,
                    language=language.strip() or None,
                    vad_filter=vad_filter,
                )

            # Write TXT
            txt_path = video_dir / f"{slug}.txt"
            txt_path.write_text(
                "\n".join(seg["text"] for seg in segments),
                encoding="utf-8",
            )

            # Write JSON with segments + metadata
            json_path = video_dir / f"{slug}.segments.json"
            json_payload = {
                "url": url,
                "title": title,
                "slug": slug,
                "info": info,
                "segments": segments,
            }
            json_path.write_text(
                json.dumps(json_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Optional: write SRT / VTT
            srt_path = None
            vtt_path = None
            if generate_srt:
                srt_path = video_dir / f"{slug}.srt"
                write_srt(segments, srt_path)
            if generate_vtt:
                vtt_path = video_dir / f"{slug}.vtt"
                write_vtt(segments, vtt_path)

            # Prepare a small preview
            preview_text = "\n".join(seg["text"] for seg in segments[:10])

            st.success("✅ Done!")

            with st.expander("Transcript preview (first ~10 segments)", expanded=False):
                st.text(preview_text or "[no text]")

            # Prepare ZIP for download
            zip_bytes = zip_directory(video_dir)
            zip_name = f"{slug}_transcripts.zip"

            st.download_button(
                label=f"⬇️ Download all files for “{title}”",
                data=zip_bytes,
                file_name=zip_name,
                mime="application/zip",
            )

            results.append(
                {
                    "url": url,
                    "title": title,
                    "slug": slug,
                    "output_dir": str(video_dir),
                    "info": info,
                }
            )

        except Exception as e:
            st.error(f"❌ Error processing {url}:\n\n{e}")

    if results:
        st.markdown("## 📂 Summary of processed videos")
        for item in results:
            with st.expander(f"{item['title']} — {item['url']}"):
                st.write(f"Slug: `{item['slug']}`")
                st.write(f"Output folder: `{item['output_dir']}`")
                st.json(item["info"])
    else:
        st.warning("No videos were successfully processed.")


if __name__ == "__main__":
    main()
