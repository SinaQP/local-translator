from __future__ import annotations

import logging

import gradio as gr

from app.core.config import AppConfig
from app.core.errors import AppError
from app.services.translation_service import TranslationResult, TranslationService

LOGGER = logging.getLogger(__name__)

READY_STATUS = "Ready. The selected model loads on first use."
COPY_TO_CLIPBOARD_JS = """
async (translatedText) => {
    if (!translatedText || !translatedText.trim()) {
        return "Nothing to copy yet.";
    }

    try {
        await navigator.clipboard.writeText(translatedText);
        return "Translation copied to clipboard.";
    } catch (error) {
        const message = error && error.message
            ? error.message
            : "Browser clipboard access is unavailable.";
        return `Copy failed: ${message}`;
    }
}
"""
CUSTOM_CSS = """
#translation-output textarea {
    direction: rtl;
    text-align: right;
}
"""


def build_app(service: TranslationService, config: AppConfig) -> gr.Blocks:
    engine_choices = [(engine.label, engine.key) for engine in service.list_engines()]

    def on_translate(text: str, engine_key: str) -> tuple[str, str]:
        try:
            result = service.translate(text=text, engine_key=engine_key)
            return result.translated_text, _build_success_status(result)
        except AppError as error:
            LOGGER.warning("Handled translation error: %s", error)
            return "", error.user_message

    def on_clear() -> tuple[str, str, str]:
        return "", "", READY_STATUS

    with gr.Blocks(
        title="Local EN to FA Translator",
        css=CUSTOM_CSS,
    ) as demo:
        gr.Markdown(
            """
            # Local English to Persian Translator
            Translate multiline English text locally with a selectable Hugging Face backend.
            """
        )

        with gr.Row():
            engine_dropdown = gr.Dropdown(
                choices=engine_choices,
                value=config.default_engine,
                label="Translation engine",
            )
            gr.Textbox(
                value=service.runtime_device_label,
                label="Runtime device",
                interactive=False,
            )

        input_text = gr.Textbox(
            label="English text",
            lines=12,
            placeholder="Paste or type English text here.",
        )

        output_text = gr.Textbox(
            label="Persian translation",
            lines=12,
            interactive=False,
            elem_id="translation-output",
        )

        status_text = gr.Textbox(
            label="Status",
            value=READY_STATUS,
            interactive=False,
            lines=2,
        )

        with gr.Row():
            translate_button = gr.Button("Translate", variant="primary")
            clear_button = gr.Button("Clear", variant="secondary")
            copy_button = gr.Button("Copy", variant="secondary")

        translate_button.click(
            fn=on_translate,
            inputs=[input_text, engine_dropdown],
            outputs=[output_text, status_text],
            show_progress="minimal",
        )

        clear_button.click(
            fn=on_clear,
            inputs=[],
            outputs=[input_text, output_text, status_text],
            queue=False,
        )

        copy_button.click(
            fn=None,
            inputs=[output_text],
            outputs=[status_text],
            js=COPY_TO_CLIPBOARD_JS,
            queue=False,
        )

    demo.queue(default_concurrency_limit=1)
    return demo


def _build_success_status(result: TranslationResult) -> str:
    return (
        f"Translated with {result.engine_label} on {result.runtime_device_label}. "
        f"Source text normalized before inference."
    )
