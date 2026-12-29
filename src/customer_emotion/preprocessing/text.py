import unicodedata


def _validate_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("Teks ulasan harus berupa string.")


def normalize_review(text: str, *, lowercase: bool = False, unicode_form: str = "NFKC") -> str:
    _validate_text(text)
    normalized = unicodedata.normalize(unicode_form, text)
    if lowercase:
        normalized = normalized.casefold()
    return " ".join(normalized.split())


def normalize_for_deduplication(text: str) -> str:
    _validate_text(text)
    return " ".join(text.casefold().split())
