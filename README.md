# Reelscript

Download Instagram Reels and transcribe the audio locally.

It uses `yt-dlp` to fetch the reel audio and `faster-whisper` to transcribe it. No paid API key is needed.

## Works On

- Linux
- macOS
- Windows

CPU works everywhere, but it is slower. NVIDIA CUDA is faster when available.

## Requirements

- Git
- `uv`
- `ffmpeg`
- Public Instagram Reel URLs

Private reels, login-only reels, or rate-limited Instagram requests may fail depending on `yt-dlp` and Instagram.

## Install uv

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

After installing, restart your terminal if `uv` is not found.

## Install ffmpeg

macOS with Homebrew:

```bash
brew install ffmpeg
```

Ubuntu/Debian:

```bash
sudo apt update
sudo apt install ffmpeg
```

Windows with winget:

```powershell
winget install Gyan.FFmpeg
```

## Setup

Clone the repo:

```bash
git clone https://github.com/xevrion/reelscript.git
cd reelscript
```

Install dependencies:

```bash
uv sync
```

Optional. Reelscript works without this, but it is recommended for faster Hugging Face model downloads:

```bash
cp .env.example .env
```

Then put your Hugging Face token in `.env`:

```env
HF_TOKEN=hf_your_token_here
```

## Usage

Create `links.txt`:

```txt
https://www.instagram.com/reel/ABC123/
https://www.instagram.com/reel/XYZ789/
```

Run transcription:

```bash
uv run python reel_transcriber.py links.txt --output my_transcripts.txt
```

Single reel:

```bash
uv run python reel_transcriber.py "https://www.instagram.com/reel/ABC123/"
```

Use CPU explicitly:

```bash
uv run python reel_transcriber.py links.txt --device cpu
```

Use NVIDIA CUDA explicitly:

```bash
uv run python reel_transcriber.py links.txt --device cuda
```

Use a smaller model:

```bash
uv run python reel_transcriber.py links.txt --model base
```

Available models:

```txt
tiny, base, small
```

## Output

The output file contains one block per reel:

```txt
Video by username

Captions: reel caption text

Transcript: transcribed audio text

--- End of Reel ---
```

Errors are written into the same output file so bulk runs can continue.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `url_or_path` | required | Reel URL or `.txt` file with reel URLs |
| `--output` | `transcripts.txt` | Output file |
| `--model` | `small` | Whisper model: `tiny`, `base`, or `small` |
| `--compute-type` | `int8` | Quantization: `int8`, `float16`, or `float32` |
| `--device` | `auto` | Device: `auto`, `cuda`, or `cpu` |

## Notes

- First run downloads the Whisper model.
- `small` gives better results but is heavier.
- `base` and `tiny` are faster and lighter.
- Use `--device cpu` if CUDA gives errors.
- Keep `.env`, `links.txt`, and transcript outputs out of git.
