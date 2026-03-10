# Local Translator + Dictionary

Local-first English-to-Persian application for personal use. It runs on
`localhost`, uses Gradio for the UI, and keeps translation and dictionary logic
separate behind provider-based services.

## What Changed

The app is now a hybrid translator and dictionary:

- translation uses a dedicated `TranslationService`
- dictionary lookup uses a separate `DictionaryService`
- the UI keeps translation results and dictionary results separate
- short input behaves dictionary-first
- longer input behaves translation-first and also suggests dictionary lookups

The default translation model is now
`persiannlp/mt5-large-parsinlu-translation_en_fa`.

An advanced NLLB option is also available through
`facebook/nllb-200-distilled-1.3B`. The NLLB providers are configured for:

- source language: `eng_Latn`
- target language: `pes_Arab`
- `forced_bos_token_id` set from the tokenizer language map

## Architecture

```text
app/
  core/       configuration, logging, domain errors
  providers/  translation and dictionary provider implementations
  services/   application services, orchestration, normalization rules
  ui/         Gradio-only UI wiring
  utils/      text cleanup, device detection, input classification
  data/       bundled local dictionary dataset
```

Service boundaries:

- `TranslationService` knows nothing about Gradio.
- `DictionaryService` knows nothing about Gradio.
- `ui/gradio_app.py` only talks to the service layer.

Provider boundaries:

- translation providers implement the translation provider interface
- dictionary providers implement the dictionary provider interface
- future backends can be added without rewriting the UI or services

## Current Backends

Translation:

- `hf_mt5`
  - default
  - `persiannlp/mt5-large-parsinlu-translation_en_fa`
- `hf_nllb`
  - enabled by default
  - `facebook/nllb-200-distilled-1.3B`
  - disable with `APP_ENABLE_ADVANCED_NLLB=false`
- `ct2_mt5`
  - optional CTranslate2 path when `CT2_MT5_MODEL_DIR` is configured
- `ct2_nllb`
  - optional CTranslate2 path when `CT2_NLLB_MODEL_DIR` is configured

Dictionary:

- `local_dictionary`
  - practical local structured dataset shipped with the app
- `farsnet_future`
  - placeholder provider abstraction for future local FarsNet integration

## Runtime Behavior

- single word: dictionary-first
- short phrase: dictionary-first
- sentence or paragraph: translation-first
- long input still exposes quick lookup words so dictionary output is one click away

The Translate tab includes:

- multiline English input
- translation engine selector
- runtime device display
- `Translate`, `Clear`, `Copy`
- separate Persian translation output
- separate dictionary preview area
- quick lookup words extracted from the source text

The Dictionary tab includes:

- lookup for one word or a short phrase
- structured senses with meanings, part of speech, example lines, and domain labels

## Requirements

- Python 3.11, 3.12, or 3.13
- first-run internet access for Hugging Face models unless offline cache is ready
- enough RAM or VRAM for the selected model

## Install

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional CTranslate2 support:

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

Optional CTranslate2 support:

```bash
python -m pip install -e ".[dev,ct2]"
```

## Run

Default entrypoint:

```powershell
python -m app.main
```

Alternative launchers:

```powershell
python run.py
python scripts/run_local.py
```

Default address:

- `http://127.0.0.1:7860`

## Configuration

Copy `.env.example` to `.env` for local overrides.

Key settings:

- `APP_DEFAULT_TRANSLATION_MODEL`
  - preferred way to select the default translation engine
- `APP_DEFAULT_MODEL`
  - still accepted for backward compatibility
- `APP_DEFAULT_ENGINE`
  - legacy fallback
- `APP_ENABLE_ADVANCED_NLLB`
  - enables `hf_nllb`
- `APP_MODEL_CACHE_DIR`
  - shared model cache directory
- `APP_OFFLINE_MODE`
  - local-cache-only model loading
- `APP_DEVICE`
  - `auto`, `cpu`, `cuda`
- `APP_COMPUTE_TYPE`
  - `auto`, `int8`, `float16`, `float32`
- `APP_MAX_INPUT_LENGTH`
  - normalized character limit before translation
- `APP_DICTIONARY_DATA_PATH`
  - override the bundled dictionary dataset with your own local JSON file
- `APP_MAX_LOOKUP_RESULTS`
  - cap dictionary results

Model variables:

- `HF_MT5_MODEL_NAME`
- `HF_NLLB_MODEL_NAME`
- `CT2_MT5_MODEL_DIR`
- `CT2_MT5_TOKENIZER_SOURCE`
- `CT2_NLLB_MODEL_DIR`
- `CT2_NLLB_TOKENIZER_SOURCE`

## Offline Mode

Set `APP_OFFLINE_MODE=true` to force local-cache-only loading. If the selected
model is not already present in the local cache, the app fails with a clear
message instead of silently trying to download files.

Example:

```powershell
$env:APP_MODEL_CACHE_DIR="D:\Models\hf-cache"
$env:APP_OFFLINE_MODE="true"
python -m app.main
```

## Dictionary Dataset

The default local dictionary dataset lives in:

- `app/data/dictionary/local_dictionary.json`

Expected structure:

```json
[
  {
    "headword": "charge",
    "lookup_terms": ["charge"],
    "variants": ["charged", "charges"],
    "senses": [
      {
        "part_of_speech": "noun",
        "meanings": ["bar", "hazineh"],
        "domains": ["law", "electronics"],
        "examples": ["The battery holds a charge."]
      }
    ],
    "notes": ["Optional notes"]
  }
]
```

The bundled dataset is intentionally small and practical. It is there to make
the local dictionary feature runnable out of the box.

## Benchmarks

Use the benchmark script to compare startup time and warm translation latency:

```powershell
python scripts/benchmark_models.py --iterations 3
```

Examples:

```powershell
python scripts/benchmark_models.py --engines hf_mt5 hf_nllb --iterations 1
python scripts/benchmark_models.py --cache-dir D:\Models\hf-cache --offline-mode
```

## CTranslate2 Migration Path

The current codebase is prepared for higher-performance CTranslate2 backends,
but it does not fake model conversion.

Workflow:

1. Install the optional extra: `python -m pip install -e ".[ct2]"`
2. Convert a compatible source model with `ct2-transformers-converter`
3. Point `CT2_MT5_MODEL_DIR` or `CT2_NLLB_MODEL_DIR` at the converted model
4. Optionally set `APP_DEFAULT_TRANSLATION_MODEL=ct2_mt5` or `ct2_nllb`

Example:

```powershell
ct2-transformers-converter --model persiannlp/mt5-large-parsinlu-translation_en_fa --output_dir D:\Models\ct2-mt5
ct2-transformers-converter --model facebook/nllb-200-distilled-1.3B --output_dir D:\Models\ct2-nllb
```

Runtime example:

```powershell
$env:CT2_MT5_MODEL_DIR="D:\Models\ct2-mt5"
$env:CT2_MT5_TOKENIZER_SOURCE="persiannlp/mt5-large-parsinlu-translation_en_fa"
$env:APP_DEFAULT_TRANSLATION_MODEL="ct2_mt5"
$env:APP_DEVICE="cuda"
$env:APP_COMPUTE_TYPE="int8"
python -m app.main
```

If the converted model directory is missing, the app fails explicitly and tells
you which conversion command pattern is expected.

## Test And Lint

```powershell
python -m pytest
python -m ruff check .
```

## Packaging With PyInstaller

One-folder packaging is kept simple. The launcher is packaged, but the model
weights still come from the local Hugging Face cache or your configured cache
directory.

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

Output:

- `dist/local-translator/`

## Limitations

- the bundled dictionary dataset is intentionally small, not comprehensive
- dictionary matching is exact or simple partial matching, not full lexical ranking
- the app suggests source lookup words, but Gradio does not provide native per-word click selection inside translated text
- `APP_MAX_INPUT_LENGTH` is measured in normalized characters, not model tokens
- advanced NLLB and CTranslate2 paths need significantly more memory than the default mT5 path

## License Notes

- `persiannlp/mt5-large-parsinlu-translation_en_fa`: `cc-by-nc-sa-4.0`
- `facebook/nllb-200-distilled-1.3B`: `cc-by-nc-4.0`

Review model and dataset licenses before broader use beyond personal local work.
