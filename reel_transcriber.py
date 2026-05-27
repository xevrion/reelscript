#!/usr/bin/env python3
"""Instagram Reel Transcript Generator CLI.

Downloads Instagram Reels, extracts audio via yt-dlp + ffmpeg, and transcribes
with faster-whisper (small model, CUDA float16). Loads the model once and reuses
it across all URLs.
"""

import argparse
import os
import signal
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

interrupted = False


def signal_handler(signum, frame):
    global interrupted
    interrupted = True
    print("\nInterrupt received, finishing current reel and shutting down...", file=sys.stderr)

import yt_dlp
from faster_whisper import WhisperModel


DEFAULT_MODEL = "small"
DEFAULT_OUTPUT = "transcripts.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Instagram Reels and transcribe them locally with Whisper."
    )
    parser.add_argument(
        "url_or_path",
        help="Either a single Instagram Reel URL or a .txt file containing one URL per line.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output file path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["tiny", "base", "small"],
        help=f"Whisper model size. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        choices=["int8", "float16", "float32"],
        help="Quantization type. int8 uses ~half the VRAM of float16. Default: int8",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run Whisper on. Default: cuda",
    )
    return parser.parse_args()


def load_urls_from_file(path: str) -> list[str]:
    """Read URLs from a .txt file, skipping empty lines and comment lines."""
    urls = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for token in stripped.split():
                urls.append(token)
    return urls


def validate_url(url: str) -> bool:
    return "instagram.com/reel" in url


def download_reel_audio(url: str, tempdir: str) -> tuple[str, str, str]:
    """Download audio from an Instagram Reel and return (mp3_path, uploader, description).

    Raises yt_dlp.utils.DownloadError on failure.
    """
    outtmpl = os.path.join(tempdir, "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    uploader = info.get("uploader") or info.get("uploader_id") or info.get("id", "unknown")
    description = info.get("description") or ""

    # Locate the downloaded mp3 file
    mp3_files = list(Path(tempdir).glob("*.mp3"))
    if not mp3_files:
        raise FileNotFoundError("No mp3 file found after download")

    return str(mp3_files[0]), uploader, description


def transcribe_audio(mp3_path: str, model: WhisperModel) -> str:
    """Transcribe an audio file using the provided model."""
    segments, _ = model.transcribe(mp3_path, beam_size=5)
    return " ".join(segment.text for segment in segments).strip()


def process_reel(url: str, model: WhisperModel) -> dict:
    """Download and transcribe a single reel. Returns a result dict."""
    with tempfile.TemporaryDirectory() as tempdir:
        try:
            mp3_path, uploader, description = download_reel_audio(url, tempdir)
        except Exception as e:
            return {
                "url": url,
                "uploader": None,
                "description": None,
                "transcript": None,
                "error": f"Failed to download reel — {e}",
            }

        try:
            transcript = transcribe_audio(mp3_path, model)
        except Exception as e:
            return {
                "url": url,
                "uploader": uploader,
                "description": description,
                "transcript": None,
                "error": f"Failed to transcribe — {e}",
            }

    return {
        "url": url,
        "uploader": uploader,
        "description": description,
        "transcript": transcript,
        "error": None,
    }


def write_result(f, result: dict) -> None:
    """Write a single result block to the output file."""
    if result["error"]:
        f.write(f"[{result['url']}]\n")
        f.write(f"ERROR: {result['error']}\n")
    else:
        f.write(f"Video by {result['uploader']}\n\n")
        caption = result["description"] or "No caption provided"
        f.write(f"Captions: {caption}\n\n")
        f.write(f"Transcript: {result['transcript']}\n")
    f.write("\n--- End of Reel ---\n\n")


def main() -> None:
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = parse_args()
    url_or_path = args.url_or_path

    if os.environ.get("HF_TOKEN"):
        print("HF_TOKEN loaded. Authenticated downloads enabled.", file=sys.stderr)
    else:
        print("Warning: HF_TOKEN not set. Hugging Face downloads may be rate-limited.", file=sys.stderr)

    # Determine input: single URL or file of URLs
    is_file = url_or_path.endswith(".txt")
    if is_file:
        urls = load_urls_from_file(url_or_path)
        if not urls:
            print("Error: No valid URLs found in input file.", file=sys.stderr)
            sys.exit(1)
    else:
        urls = [url_or_path]

    # Validate URLs
    for url in urls:
        if not validate_url(url):
            print(f"Error: Invalid Instagram Reel URL — {url}", file=sys.stderr)
            sys.exit(1)

    # Load model once before processing
    print(f"Loading Whisper model ({args.model}) on {args.device} with {args.compute_type}...", file=sys.stderr)
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
    )
    print("Model loaded.", file=sys.stderr)

    # Process all URLs with progressive writing
    processed = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for i, url in enumerate(urls, 1):
            print(f"Processing {i}/{len(urls)}: {url} ... ", end="", file=sys.stderr, flush=True)
            result = process_reel(url, model)
            if result["error"]:
                print("FAILED", file=sys.stderr)
            else:
                print("OK", file=sys.stderr)
            write_result(f, result)
            f.flush()
            processed += 1

            if interrupted:
                print(f"\nInterrupted. {processed}/{len(urls)} reels processed. Partial output saved to {args.output}", file=sys.stderr)
                return

    print(f"\nDone. Transcript(s) written to {args.output}", file=sys.stderr)

    print(f"\nDone. Transcript(s) written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()