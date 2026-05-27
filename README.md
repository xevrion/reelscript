# Instagram Reel Transcript Generator

Download Instagram Reels and transcribe them locally using OpenAI's Whisper model
running on your NVIDIA GPU — no API calls required.

## Prerequisites

- Python 3.9+
- NVIDIA GPU with 8 GB VRAM
- CUDA toolkit (matching your driver)
- `ffmpeg` installed and on your PATH
- `uv` installed (the fast Rust Python package manager). Install it with:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

## Quick Start

The fastest way to run — `uv run` automatically creates a virtual environment,
installs dependencies, and executes the script in one step:

```bash
cd /home/xevrion/Coding/temp/reel-transcriber
uv run reel_transcriber.py "https://www.instagram.com/reel/ABC123/"
```

On first run, `uv` creates a `.venv` in the project directory and downloads the
Whisper `small` model (~466 MB) automatically.

## Authenticating with Hugging Face (recommended)

Hugging Face provides faster model downloads and higher rate limits for
authenticated users. While the tool works without a token, providing one
significantly improves the experience.

**Why authenticate?**
- Faster download speeds for Whisper models
- Higher rate limits when downloading models
- Required for certain gated models (not needed here)

**How to get a token:**
1. Sign up at [huggingface.co](https://huggingface.co)
2. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Create a new token (read permission is sufficient)

**How to set it:**
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and replace `your_hf_token_here` with your actual token:
   ```
   HF_TOKEN=hf_your_actual_token_here
   ```
3. The token loads automatically when you run the script — no further action needed.

## Installation (explicit)

If you prefer to set up the virtual environment separately before running:

```bash
cd /home/xevrion/Coding/temp/reel-transcriber
uv sync
```

Then run the script:

```bash
uv run reel_transcriber.py "https://www.instagram.com/reel/ABC123/"
```

## Usage

### Single reel

```bash
uv run reel_transcriber.py "https://www.instagram.com/reel/ABC123/"
```

### Bulk from a text file

Create a file (e.g. `links.txt`) with one reel URL per line:

```
https://www.instagram.com/reel/ABC123/
https://www.instagram.com/reel/XYZ789/
# this line is a comment and will be skipped
```

Then run:

```bash
uv run reel_transcriber.py links.txt --output my_transcripts.txt
```

All transcripts are written to a single output file, one block per reel,
separated by a blank line.

### Choose a different model

```bash
uv run reel_transcriber.py "https://www.instagram.com/reel/ABC123/" --model base
```

Available models (from smallest to largest): `tiny`, `base`, `small`.

## Output format

Each reel in the output file looks like this:

```
Reel Title
This is the transcript text extracted from the audio.
```

Reels in bulk mode are separated by a blank line. Errors are recorded as:

```
[https://www.instagram.com/reel/ABC123/]
ERROR: Failed to download reel — <reason>
```

## CLI options

| Argument          | Description                                      | Default         |
| ----------------- | ------------------------------------------------ | --------------- |
| `url_or_path`     | Reel URL or path to a `.txt` file of URLs        | — (required)    |
| `--output`        | Output file path                                 | `transcripts.txt` |
| `--model`         | Whisper model size (`tiny`, `base`, `small`)     | `small`         |
| `--compute-type`  | Quantization (`int8`, `float16`, `float32`)      | `int8`          |
| `--device`        | Device to run Whisper on (`cuda`, `cpu`)         | `cuda`          |

### GPU Memory Issues

If you get CUDA out-of-memory errors, use `--compute-type int8` (default) or a smaller model (`--model base`/`tiny`). To run on CPU instead, use `--device cpu`.