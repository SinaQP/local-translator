from __future__ import annotations

import html
import logging

import gradio as gr

from app.core.config import AppConfig
from app.core.errors import AppError
from app.providers.dictionary_base import DictionaryEntry
from app.services.dictionary_service import DictionaryLookupResult, DictionaryService
from app.services.translation_service import TranslationResult, TranslationService
from app.utils.input_classifier import (
    InputKind,
    classify_input,
    extract_lookup_candidates,
    should_prioritize_dictionary,
)
from app.utils.text_cleaner import normalize_text

LOGGER = logging.getLogger(__name__)

READY_STATUS = "Ready. The selected model loads on first use."
READY_DICTIONARY_STATUS = "Ready. Enter one English word or a short phrase."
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
.dictionary-panel {
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 12px 16px;
    background: var(--block-background-fill);
    color: var(--body-text-color);
}
.dictionary-panel :is(p, li, strong, em, h1, h2, h3, h4, h5, h6, span) {
    color: var(--body-text-color);
}
.dictionary-panel code {
    background: var(--block-label-background-fill);
    color: var(--body-text-color);
    border-radius: 6px;
    padding: 0.1rem 0.35rem;
}
.dictionary-panel p:last-child {
    margin-bottom: 0;
}
"""


def build_app(
    translation_service: TranslationService,
    dictionary_service: DictionaryService,
    config: AppConfig,
) -> gr.Blocks:
    engine_choices = [(engine.label, engine.key) for engine in translation_service.list_engines()]

    def on_translate(text: str, engine_key: str) -> tuple[
        str,
        str,
        str,
        str,
        gr.update,
        str,
        str,
        str,
        str,
    ]:
        normalized_text = normalize_text(text)
        input_kind = (
            classify_input(normalized_text)
            if normalized_text
            else InputKind.SENTENCE_OR_PARAGRAPH
        )
        lookup_candidates = extract_lookup_candidates(normalized_text)
        default_lookup = normalized_text if should_prioritize_dictionary(input_kind) else (
            lookup_candidates[0] if lookup_candidates else ""
        )

        translation_output = ""
        translation_status = READY_STATUS
        dictionary_preview = _dictionary_placeholder(input_kind)
        dictionary_output = dictionary_preview
        dictionary_status = READY_DICTIONARY_STATUS

        try:
            translation_result = translation_service.translate(text=text, engine_key=engine_key)
            translation_output = translation_result.translated_text
            translation_status = _build_success_status(translation_result, input_kind)
        except AppError as error:
            LOGGER.warning("Handled translation error: %s", error)
            translation_status = error.user_message

        if normalized_text and should_prioritize_dictionary(input_kind):
            dictionary_preview, dictionary_status = _lookup_dictionary(
                dictionary_service=dictionary_service,
                query=normalized_text,
                empty_message="No local dictionary match was found for this short input.",
            )
            dictionary_output = dictionary_preview
        elif default_lookup:
            dictionary_preview, dictionary_status = _lookup_dictionary(
                dictionary_service=dictionary_service,
                query=default_lookup,
                empty_message="No dictionary senses were found for the suggested lookup word.",
            )
            dictionary_output = dictionary_preview
        elif normalized_text:
            dictionary_status = (
                "Sentence or paragraph detected. Translation remains primary for this input."
            )

        return (
            translation_output,
            translation_status,
            _label_input_kind(input_kind),
            dictionary_preview,
            gr.update(
                choices=lookup_candidates,
                value=lookup_candidates[0] if lookup_candidates else None,
            ),
            default_lookup,
            default_lookup,
            dictionary_output,
            dictionary_status,
        )

    def on_clear() -> tuple[str, str, str, str, str, gr.update, str, str, str, str]:
        return (
            "",
            "",
            READY_STATUS,
            "",
            _dictionary_placeholder(None),
            gr.update(choices=[], value=None),
            "",
            "",
            _dictionary_placeholder(None),
            READY_DICTIONARY_STATUS,
        )

    def on_dictionary_lookup(query: str | None) -> tuple[str, str, str, str, str]:
        normalized_query = normalize_text(query or "")
        preview, status = _lookup_dictionary(
            dictionary_service=dictionary_service,
            query=normalized_query,
            empty_message="No dictionary senses were found for this lookup.",
        )
        return normalized_query, preview, normalized_query, preview, status

    with gr.Blocks(
        title="Local Translator + Dictionary",
        css=CUSTOM_CSS,
    ) as demo:
        gr.Markdown(
            """
            # Local English to Persian Translator + Dictionary
            Long input is translation-first. Single words and short phrases
            automatically show dictionary-style senses.
            """
        )

        with gr.Tabs():
            with gr.Tab("Translate"):
                with gr.Row():
                    engine_dropdown = gr.Dropdown(
                        choices=engine_choices,
                        value=config.default_engine,
                        label="Translation engine",
                    )
                    gr.Textbox(
                        value=translation_service.runtime_device_label,
                        label="Runtime device",
                        interactive=False,
                    )

                input_text = gr.Textbox(
                    label="English text",
                    lines=10,
                    placeholder="Paste or type English text here.",
                )

                with gr.Row():
                    translate_button = gr.Button("Translate", variant="primary")
                    clear_button = gr.Button("Clear", variant="secondary")
                    copy_button = gr.Button("Copy", variant="secondary")

                input_kind_text = gr.Textbox(
                    label="Detected input type",
                    interactive=False,
                )

                translation_dictionary_preview = gr.Markdown(
                    value=_dictionary_placeholder(None),
                    elem_classes=["dictionary-panel"],
                )

                output_text = gr.Textbox(
                    label="Persian translation",
                    lines=10,
                    interactive=False,
                    elem_id="translation-output",
                )

                status_text = gr.Textbox(
                    label="Translation status",
                    value=READY_STATUS,
                    interactive=False,
                    lines=2,
                )

                lookup_candidates = gr.Radio(
                    choices=[],
                    label="Quick lookup words from the source text",
                    interactive=True,
                )

                lookup_text = gr.Textbox(
                    label="Dictionary lookup",
                    placeholder="Type or select an English word or short phrase.",
                )

                lookup_button = gr.Button("Lookup Dictionary", variant="secondary")

            with gr.Tab("Dictionary"):
                dictionary_input = gr.Textbox(
                    label="Word or short phrase",
                    lines=2,
                    placeholder="For example: charge, current, take off",
                )

                with gr.Row():
                    dictionary_lookup_button = gr.Button("Lookup", variant="primary")
                    dictionary_clear_button = gr.Button("Clear", variant="secondary")

                dictionary_output = gr.Markdown(
                    value=_dictionary_placeholder(None),
                    elem_classes=["dictionary-panel"],
                )
                dictionary_status = gr.Textbox(
                    label="Dictionary status",
                    value=READY_DICTIONARY_STATUS,
                    interactive=False,
                    lines=2,
                )

        translate_button.click(
            fn=on_translate,
            inputs=[input_text, engine_dropdown],
            outputs=[
                output_text,
                status_text,
                input_kind_text,
                translation_dictionary_preview,
                lookup_candidates,
                lookup_text,
                dictionary_input,
                dictionary_output,
                dictionary_status,
            ],
            show_progress="minimal",
        )

        clear_button.click(
            fn=on_clear,
            inputs=[],
            outputs=[
                input_text,
                output_text,
                status_text,
                input_kind_text,
                translation_dictionary_preview,
                lookup_candidates,
                lookup_text,
                dictionary_input,
                dictionary_output,
                dictionary_status,
            ],
            queue=False,
        )

        copy_button.click(
            fn=None,
            inputs=[output_text],
            outputs=[status_text],
            js=COPY_TO_CLIPBOARD_JS,
            queue=False,
        )

        lookup_button.click(
            fn=on_dictionary_lookup,
            inputs=[lookup_text],
            outputs=[
                lookup_text,
                translation_dictionary_preview,
                dictionary_input,
                dictionary_output,
                dictionary_status,
            ],
            queue=False,
        )

        dictionary_lookup_button.click(
            fn=on_dictionary_lookup,
            inputs=[dictionary_input],
            outputs=[
                lookup_text,
                translation_dictionary_preview,
                dictionary_input,
                dictionary_output,
                dictionary_status,
            ],
            queue=False,
        )

        lookup_candidates.change(
            fn=on_dictionary_lookup,
            inputs=[lookup_candidates],
            outputs=[
                lookup_text,
                translation_dictionary_preview,
                dictionary_input,
                dictionary_output,
                dictionary_status,
            ],
            queue=False,
        )

        dictionary_clear_button.click(
            fn=lambda: (
                "",
                _dictionary_placeholder(None),
                "",
                _dictionary_placeholder(None),
                READY_DICTIONARY_STATUS,
            ),
            inputs=[],
            outputs=[
                lookup_text,
                translation_dictionary_preview,
                dictionary_input,
                dictionary_output,
                dictionary_status,
            ],
            queue=False,
        )

    demo.queue(default_concurrency_limit=1)
    return demo


def _lookup_dictionary(
    dictionary_service: DictionaryService,
    query: str,
    empty_message: str,
) -> tuple[str, str]:
    if not query:
        return _dictionary_placeholder(None), READY_DICTIONARY_STATUS

    try:
        result = dictionary_service.lookup(query)
        if not result.entries:
            return (
                _empty_dictionary_result(result.normalized_query, empty_message),
                _build_dictionary_status(result),
            )
        return _format_dictionary_result(result), _build_dictionary_status(result)
    except AppError as error:
        LOGGER.warning("Handled dictionary lookup error: %s", error)
        return _dictionary_placeholder(None), error.user_message


def _build_success_status(result: TranslationResult, input_kind: InputKind) -> str:
    priority_hint = (
        " Dictionary-first behavior was enabled for this short input."
        if should_prioritize_dictionary(input_kind)
        else " Translation-first behavior was used for this input."
    )
    return (
        f"Translated with {result.engine_label} on {result.runtime_device_label}."
        f"{priority_hint}"
    )


def _build_dictionary_status(result: DictionaryLookupResult) -> str:
    return (
        f"Dictionary lookup for '{result.normalized_query}' returned {len(result.entries)} "
        f"result(s) from local providers."
    )


def _format_dictionary_result(result: DictionaryLookupResult) -> str:
    blocks = [f"### Dictionary: `{html.escape(result.normalized_query)}`"]
    for entry in result.entries:
        blocks.append(_format_dictionary_entry(entry))
    return "\n\n".join(blocks)


def _format_dictionary_entry(entry: DictionaryEntry) -> str:
    lines = [f"**{html.escape(entry.headword)}**  ", f"Source: {html.escape(entry.source_label)}  "]

    if entry.variants:
        escaped_variants = ", ".join(html.escape(variant) for variant in entry.variants)
        lines.append(f"Variants: {escaped_variants}  ")

    for index, sense in enumerate(entry.senses, start=1):
        pos = f"*{html.escape(sense.part_of_speech)}*" if sense.part_of_speech else "*sense*"
        escaped_meanings = ", ".join(html.escape(meaning) for meaning in sense.meanings)
        lines.append(f"{index}. {pos} -> {escaped_meanings}  ")
        if sense.domains:
            escaped_domains = ", ".join(
                html.escape(domain) for domain in sense.domains
            )
            lines.append(f"   Domains: {escaped_domains}  ")
        if sense.examples:
            lines.append(f"   Example: {html.escape(sense.examples[0])}  ")

    for note in entry.notes:
        lines.append(f"Note: {html.escape(note)}  ")

    return "\n".join(lines)


def _empty_dictionary_result(query: str, message: str) -> str:
    return f"### Dictionary: `{html.escape(query)}`\n\n{html.escape(message)}"


def _dictionary_placeholder(input_kind: InputKind | None) -> str:
    if input_kind is None:
        return "Dictionary senses will appear here."
    if should_prioritize_dictionary(input_kind):
        return "Short input detected. Dictionary senses will appear here."
    return "Dictionary preview is most useful for one word or a short phrase."


def _label_input_kind(input_kind: InputKind) -> str:
    if input_kind is InputKind.SINGLE_WORD:
        return "Single word"
    if input_kind is InputKind.SHORT_PHRASE:
        return "Short phrase"
    return "Sentence or paragraph"
