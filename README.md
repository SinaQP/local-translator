# Local Translator

Local-first English-to-Persian translator for personal use. The app runs on `localhost`, uses Gradio for the UI, and keeps translation logic behind provider interfaces so backends can be swapped later.

## Features

- Gradio UI with multiline input, translated Persian output, and `Translate`, `Clear`, `Copy` buttons
- Lazy model loading so only the selected backend loads on first use
- Default Hugging Face backend: `persiannlp/mt5-small-parsinlu-translation_en_fa`
- Secondary backend: `facebook/nllb-200-distilled-600M`
- Configurable cache directory, offline-only loading mode, and max input length guard
- CPU/GPU runtime detection
- Clean layered structure: `ui`, `services`, `providers`, `core`, `utils`
- Basic logging and pytest coverage

## Architecture

```text
app/
  core/       configuration, logging, domain errors
  providers/  translation backend interface and Hugging Face implementations
  services/   application service orchestration, normalization, provider selection
  ui/         Gradio-only UI wiring
  utils/      device detection and text normalization
```

The service layer does not depend on Gradio. The UI only calls the service.

## Requirements

- Python 3.11, 3.12, or 3.13
- Internet access on the first run to download Hugging Face model weights
- Enough RAM or VRAM for the selected model

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### macOS or Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run

After installation, the default experience is one command:

```powershell
python -m app.main
```

The app starts on `http://127.0.0.1:7860` by default and opens in the browser.

You can also use:

```powershell
python scripts/run_local.py
```

## Environment Variables

Copy `.env.example` to `.env` if you want local overrides.

Supported variables:

- `APP_HOST`
- `APP_PORT`
- `APP_LOG_LEVEL`
- `APP_DEFAULT_MODEL`
- `APP_DEFAULT_ENGINE`
- `APP_MODEL_CACHE_DIR`
- `APP_OFFLINE_MODE`
- `APP_MAX_INPUT_LENGTH`
- `APP_OPEN_BROWSER`
- `APP_SHARE`
- `GRADIO_ANALYTICS_ENABLED`
- `HF_HUB_DOWNLOAD_TIMEOUT`
- `HF_HUB_ETAG_TIMEOUT`
- `HF_MT5_MODEL_NAME`
- `HF_NLLB_MODEL_NAME`

`APP_DEFAULT_MODEL` is the preferred setting for selecting the default engine. `APP_DEFAULT_ENGINE` is still supported for backward compatibility.

## Runtime Behavior

- `APP_MODEL_CACHE_DIR` points model downloads and cache reads to a specific directory.
- `APP_OFFLINE_MODE=true` forces `local_files_only` model loading and returns a clear error if the selected model is not already cached locally.
- `APP_MAX_INPUT_LENGTH` caps normalized input length in characters before inference so the app fails explicitly instead of silently truncating oversized text.

## Test

```powershell
python -m pytest
```

Optional linting:

```powershell
python -m ruff check .
```

## Benchmark

Use the benchmark script to compare startup time and warm translation latency between the configured backends:

```powershell
python scripts/benchmark_models.py --iterations 3
```

Common overrides:

```powershell
python scripts/benchmark_models.py --cache-dir D:\Models\hf-cache --offline-mode
python scripts/benchmark_models.py --engines hf_mt5 --iterations 5
```

The benchmark reports:

- startup time: model load time before the first translation
- translation latency: warm inference time after the model is already loaded

## Packaging with PyInstaller

One-folder packaging is intentionally kept simple. The executable shell is packaged, while model weights still come from the local Hugging Face cache on first run.

```powershell
python -m PyInstaller `
  --noconfirm `
  --clean `
  --onedir `
  --name local-translator `
  --paths . `
  --collect-all gradio `
  --collect-all transformers `
  --hidden-import sentencepiece `
  scripts/run_local.py
```

The build output is placed under `dist/local-translator/`.

## Notes

- Input text is normalized before inference to reduce accidental whitespace noise.
- Oversized input fails early with a clear message instead of relying on tokenizer truncation.
- Gradio analytics are disabled by default to keep startup local-first.
- Hugging Face download timeouts are raised by default to make first-run model downloads more reliable.
- Offline mode depends on a populated local cache; if the model is missing, the app tells you to disable offline mode once and download it.
- The default Parsinlu mT5 model is licensed `cc-by-nc-sa-4.0`.
- `facebook/nllb-200-distilled-600M` is licensed `cc-by-nc-4.0`.
- This project is aimed at local personal use, so review model licenses before broader usage.
