"""Small helpers for counting tokens with tiktoken.

Token counts differ between model families, so treat these as a yardstick for
comparing *inputs* (raw HTML vs. parsed text vs. Markdown), not as an exact
bill for any one model.
"""

from functools import cache

import tiktoken

DEFAULT_ENCODING = "o200k_base"  # used by GPT-4o, GPT-4.1, o-series and newer OpenAI models


@cache
def get_encoding(model: str | None = None) -> tiktoken.Encoding:
    """Return the tiktoken encoding for ``model``, or the modern default.

    Unknown model names fall back to ``o200k_base`` instead of raising.
    """
    if model is None:
        return tiktoken.get_encoding(DEFAULT_ENCODING)
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding(DEFAULT_ENCODING)


def count_tokens(text: str, model: str | None = None) -> int:
    """Count the tokens in ``text``. Empty or ``None`` text counts as 0."""
    if not text:
        return 0
    # disallowed_special=() lets us count arbitrary web text that happens to
    # contain strings like "<|endoftext|>" without tiktoken raising.
    return len(get_encoding(model).encode(text, disallowed_special=()))
