from __future__ import annotations


class AppError(Exception):
    def __init__(self, message: str, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message or message


class EmptyInputError(AppError):
    def __init__(self) -> None:
        super().__init__(
            message="Received an empty translation request.",
            user_message="Please enter English text before translating.",
        )


class ProviderNotFoundError(AppError):
    def __init__(self, provider_key: str) -> None:
        super().__init__(
            message=f"Unknown translation provider requested: {provider_key}",
            user_message="The selected translation engine is not available.",
        )


class ModelLoadError(AppError):
    def __init__(
        self,
        provider_label: str,
        model_name: str,
        detail: str,
        user_message: str | None = None,
    ) -> None:
        super().__init__(
            message=f"{provider_label} failed to load model '{model_name}': {detail}",
            user_message=user_message
            or (
                f"{provider_label} could not load its model. "
                "Check the model name and internet access for the first run."
            ),
        )


class TranslationFailedError(AppError):
    def __init__(self, provider_label: str, detail: str) -> None:
        super().__init__(
            message=f"{provider_label} failed during inference: {detail}",
            user_message=(
                f"{provider_label} could not complete the translation. "
                "Try again or switch to a different engine."
            ),
        )


class OfflineModelUnavailableError(AppError):
    def __init__(
        self,
        provider_label: str,
        model_name: str,
        cache_dir: str | None = None,
    ) -> None:
        cache_hint = f" Cache directory: {cache_dir}." if cache_dir else ""
        super().__init__(
            message=(
                f"{provider_label} could not find cached model '{model_name}' "
                "while offline mode is enabled."
            ),
            user_message=(
                f"{provider_label} is running in offline mode, but the selected model is not "
                "available "
                f"in the local cache.{cache_hint} Disable offline mode once to download it."
            ),
        )


class InputTooLongError(AppError):
    def __init__(self, actual_length: int, max_length: int) -> None:
        super().__init__(
            message=(
                f"Normalized input length {actual_length} exceeds configured maximum {max_length}."
            ),
            user_message=(
                f"Input is too long after normalization ({actual_length} characters). "
                f"The configured limit is {max_length} characters."
            ),
        )


class ConvertedModelNotAvailableError(AppError):
    def __init__(
        self,
        provider_label: str,
        converted_model_dir: str,
        conversion_command: str,
    ) -> None:
        super().__init__(
            message=(
                f"{provider_label} requires a converted CTranslate2 model at "
                f"'{converted_model_dir}', but it was not found."
            ),
            user_message=(
                f"{provider_label} requires a converted CTranslate2 model directory at "
                f"'{converted_model_dir}'. Convert the source model first, for example: "
                f"{conversion_command}"
            ),
        )


class MissingDependencyError(AppError):
    def __init__(self, dependency_name: str, provider_label: str) -> None:
        super().__init__(
            message=f"{provider_label} requires optional dependency '{dependency_name}'.",
            user_message=(
                f"{provider_label} requires the optional dependency '{dependency_name}'. "
                "Install the CTranslate2 extra before using this backend."
            ),
        )


class UnsupportedRuntimeConfigurationError(AppError):
    def __init__(self, provider_label: str, detail: str) -> None:
        message = (
            f"{provider_label} does not support the requested runtime configuration: {detail}"
        )
        super().__init__(
            message=message,
            user_message=message,
        )


class DictionaryInputError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message=message, user_message=message)


class DictionaryUnsupportedInputError(DictionaryInputError):
    def __init__(self) -> None:
        super().__init__(
            "Dictionary lookup works best for one English word or a short English phrase. "
            "Use translation for full sentences or paragraphs."
        )


class DictionaryDataLoadError(AppError):
    def __init__(self, provider_label: str, detail: str) -> None:
        super().__init__(
            message=f"{provider_label} failed to load dictionary data: {detail}",
            user_message=(
                f"{provider_label} could not load its dictionary dataset. "
                "Check the configured dictionary data path."
            ),
        )


class DictionaryLookupFailedError(AppError):
    def __init__(self, provider_label: str, detail: str) -> None:
        super().__init__(
            message=f"{provider_label} failed during dictionary lookup: {detail}",
            user_message=(
                f"{provider_label} could not complete the dictionary lookup. "
                "Try a shorter term or a different backend."
            ),
        )
