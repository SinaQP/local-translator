from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# This script is intended to run directly from the repository, so it adds the
# project root before importing the application package.
from app.core.config import AppConfig  # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.main import create_translation_providers  # noqa: E402
from app.services.translation_service import TranslationService  # noqa: E402
from app.utils.device import RuntimeDevice, detect_runtime_device  # noqa: E402

DEFAULT_TEXT = "Hello world. This benchmark measures startup time and translation latency."


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    engine_key: str
    engine_label: str
    model_name: str
    startup_seconds: float | None
    avg_translation_seconds: float | None
    min_translation_seconds: float | None
    max_translation_seconds: float | None
    status: str


def main() -> None:
    args = parse_args()
    base_config = AppConfig.from_env()
    config = build_config_from_args(base_config, args)
    runtime_device = detect_runtime_device(config.device)
    engine_keys = args.engines or list(config.providers.keys())

    results = [
        benchmark_engine(
            config=config,
            runtime_device=runtime_device,
            engine_key=engine_key,
            text=args.text,
            iterations=args.iterations,
        )
        for engine_key in engine_keys
    ]

    print_summary(
        results=results,
        runtime_device=runtime_device,
        cache_dir=config.model_cache_dir,
        offline_mode=config.offline_mode,
        iterations=args.iterations,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local translation model startup and warm translation latency.",
    )
    parser.add_argument(
        "--engines",
        nargs="*",
        choices=[
            AppConfig.MT5_ENGINE,
            AppConfig.NLLB_ENGINE,
            AppConfig.CT2_MT5_ENGINE,
            AppConfig.CT2_NLLB_ENGINE,
        ],
        help="Subset of configured engines to benchmark. Defaults to both.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Number of warm translation runs per engine.",
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="Benchmark source text.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Override the configured Hugging Face cache directory for this run.",
    )
    parser.add_argument(
        "--offline-mode",
        action="store_true",
        help="Force offline-only model loading for this run.",
    )
    parser.add_argument(
        "--max-input-length",
        type=int,
        help="Override the configured normalized character limit for this run.",
    )
    return parser.parse_args()


def build_config_from_args(
    base_config: AppConfig,
    args: argparse.Namespace,
) -> AppConfig:
    max_input_length = args.max_input_length or base_config.max_input_length
    if max_input_length <= 0:
        raise ValueError("--max-input-length must be greater than zero.")

    return replace(
        base_config,
        model_cache_dir=args.cache_dir or base_config.model_cache_dir,
        offline_mode=args.offline_mode or base_config.offline_mode,
        max_input_length=max_input_length,
    )


def benchmark_engine(
    config: AppConfig,
    runtime_device: RuntimeDevice,
    engine_key: str,
    text: str,
    iterations: int,
) -> BenchmarkResult:
    settings = config.providers[engine_key]

    try:
        provider = create_translation_providers(
            config=config,
            runtime_device=runtime_device,
        )[engine_key]
        service = TranslationService(
            providers={engine_key: provider},
            default_engine=engine_key,
            runtime_device=runtime_device,
            max_input_length=config.max_input_length,
        )

        startup_started_at = perf_counter()
        provider.load()
        startup_seconds = perf_counter() - startup_started_at

        latencies = measure_translation_latencies(
            service=service,
            text=text,
            engine_key=engine_key,
            iterations=iterations,
        )
    except Exception as error:
        error_message = error.user_message if isinstance(error, AppError) else str(error)
        return BenchmarkResult(
            engine_key=engine_key,
            engine_label=settings.label,
            model_name=settings.model_name,
            startup_seconds=None,
            avg_translation_seconds=None,
            min_translation_seconds=None,
            max_translation_seconds=None,
            status=f"FAILED: {error_message}",
        )

    return BenchmarkResult(
        engine_key=engine_key,
        engine_label=settings.label,
        model_name=settings.model_name,
        startup_seconds=startup_seconds,
        avg_translation_seconds=mean(latencies),
        min_translation_seconds=min(latencies),
        max_translation_seconds=max(latencies),
        status="OK",
    )


def measure_translation_latencies(
    service: TranslationService,
    text: str,
    engine_key: str,
    iterations: int,
) -> list[float]:
    if iterations <= 0:
        raise ValueError("iterations must be greater than zero.")

    latencies: list[float] = []
    for _ in range(iterations):
        started_at = perf_counter()
        service.translate(text=text, engine_key=engine_key)
        latencies.append(perf_counter() - started_at)
    return latencies


def print_summary(
    results: list[BenchmarkResult],
    runtime_device: RuntimeDevice,
    cache_dir: Path | None,
    offline_mode: bool,
    iterations: int,
) -> None:
    print(f"Runtime device: {runtime_device.label}")
    print(f"Offline mode: {offline_mode}")
    print(f"Cache directory: {cache_dir or 'default Hugging Face cache'}")
    print(f"Warm translation iterations: {iterations}")
    print("")
    print(
        "Engine | Startup (s) | Avg translation (s) | Min (s) | Max (s) | Status"
    )
    print("-" * 96)

    for result in results:
        print(
            f"{result.engine_key} | "
            f"{format_metric(result.startup_seconds)} | "
            f"{format_metric(result.avg_translation_seconds)} | "
            f"{format_metric(result.min_translation_seconds)} | "
            f"{format_metric(result.max_translation_seconds)} | "
            f"{result.status}"
        )
        print(f"  model: {result.model_name}")


def format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


if __name__ == "__main__":
    main()
