from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ConversionRecipe:
    source_model: str
    output_dir: Path
    extra_args: tuple[str, ...] = ()

    @property
    def command(self) -> str:
        command_parts = [
            "ct2-transformers-converter",
            "--model",
            self.source_model,
            "--output_dir",
            str(self.output_dir),
            *self.extra_args,
        ]
        return " ".join(command_parts)


def build_mt5_conversion_recipe(source_model: str, output_dir: Path) -> ConversionRecipe:
    return ConversionRecipe(
        source_model=source_model,
        output_dir=output_dir,
    )


def build_nllb_conversion_recipe(source_model: str, output_dir: Path) -> ConversionRecipe:
    return ConversionRecipe(
        source_model=source_model,
        output_dir=output_dir,
    )
