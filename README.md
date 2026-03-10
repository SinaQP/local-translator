# Local Translator

Local-first English-to-Persian translator for personal use. The app runs on `localhost`, uses Gradio for the UI, and keeps translation logic behind provider interfaces so backends can be swapped later.

## Features

- Gradio UI with multiline input, translated Persian output, and `Translate`, `Clear`, `Copy` buttons
- Lazy model loading so only the selected backend loads on first use
- Default Hugging Face backend: `persiannlp/mt5-small-parsinlu-translation_en_fa`
- Secondary backend: `facebook/nllb-200-distilled-600M`
- Optional CTranslate2 provider path for converted `mT5` and `NLLB` models
- Configurable cache directory, offline-only loading mode, max input length, runtime device, and compute type
- CPU/GPU runtime detection
- Clean layered structure: `ui`, `services`, `providers`, `core`, `utils`
- Basic logging and pytest coverage

## Architecture

```text
app/
  core/       configuration, logging, domain errors
  providers/  provider interface, Transformers backends, CTranslate2 backends, conversion recipes
  services/   application service orchestration, normalization, provider selection
  ui/         Gradio-only UI wiring
  utils/      device detection and text normalization
```

The service layer does not depend on Gradio. The UI only calls the service.

## Backend Architecture

- `Transformers` providers are the default runtime path and continue to load Hugging Face checkpoints directly.
- `CTranslate2` providers are optional and only activate when you configure a converted model directory.
- Conversion workflow hints live separately from runtime inference code so future conversion automation can be added without tangling provider logic.

Current provider keys:

- `hf_mt5`
- `hf_nllb`
- `ct2_mt5` when `CT2_MT5_MODEL_DIR` is configured
- `ct2_nllb` when `CT2_NLLB_MODEL_DIR` is configured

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

If you want to enable CTranslate2 providers:

```powershell
python -m pip install -e ".[dev,ct2]"
```

### macOS or Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

With the optional CTranslate2 backend:

```bash
python -m pip install -e ".[dev,ct2]"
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
- `APP_DEVICE`
- `APP_COMPUTE_TYPE`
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
- `CT2_MT5_MODEL_DIR`
- `CT2_MT5_TOKENIZER_SOURCE`
- `CT2_NLLB_MODEL_DIR`
- `CT2_NLLB_TOKENIZER_SOURCE`

`APP_DEFAULT_MODEL` is the preferred setting for selecting the default engine. `APP_DEFAULT_ENGINE` is still supported for backward compatibility.

## Runtime Behavior

- `APP_DEVICE` accepts `auto`, `cpu`, or `cuda`.
- `APP_COMPUTE_TYPE` accepts `auto`, `int8`, `float16`, or `float32`.
- `APP_MODEL_CACHE_DIR` points model downloads and cache reads to a specific directory.
- `APP_OFFLINE_MODE=true` forces `local_files_only` model loading and returns a clear error if the selected model is not already cached locally.
- `APP_MAX_INPUT_LENGTH` caps normalized input length in characters before inference so the app fails explicitly instead of silently truncating oversized text.
- Hugging Face providers support `auto`, `float16`, and `float32`. `int8` is reserved for backends that support it natively, such as CTranslate2.

## CTranslate2 Migration Path

The app does not perform model conversion automatically. A CTranslate2 provider becomes available only after you point it at an existing converted model directory.

Typical workflow:

1. Install the optional dependency: `python -m pip install -e ".[ct2]"`
2. Convert a compatible source model with the CTranslate2 converter.
3. Set `CT2_MT5_MODEL_DIR` or `CT2_NLLB_MODEL_DIR`.
4. Optionally set `APP_DEFAULT_MODEL=ct2_mt5` or `APP_DEFAULT_MODEL=ct2_nllb`.

Example conversion commands:

```powershell
ct2-transformers-converter --model persiannlp/mt5-small-parsinlu-translation_en_fa --output_dir D:\Models\ct2-mt5
ct2-transformers-converter --model facebook/nllb-200-distilled-600M --output_dir D:\Models\ct2-nllb
```

Example runtime configuration:

```powershell
$env:CT2_MT5_MODEL_DIR="D:\Models\ct2-mt5"
$env:CT2_MT5_TOKENIZER_SOURCE="persiannlp/mt5-small-parsinlu-translation_en_fa"
$env:APP_DEFAULT_MODEL="ct2_mt5"
$env:APP_DEVICE="cuda"
$env:APP_COMPUTE_TYPE="int8"
python -m app.main
```

If the converted model directory is missing, the app fails with a clear message and shows the converter command pattern to use.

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
- CTranslate2 providers are intentionally opt-in and require a real converted model directory. The app does not fake or hide that conversion step.
- The default Parsinlu mT5 model is licensed `cc-by-nc-sa-4.0`.
- `facebook/nllb-200-distilled-600M` is licensed `cc-by-nc-4.0`.
- This project is aimed at local personal use, so review model licenses before broader usage.
