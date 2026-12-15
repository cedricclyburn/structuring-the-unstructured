from token_count import DEFAULT_ENCODING, count_tokens, get_encoding


def test_empty_text_is_zero():
    assert count_tokens("") == 0
    assert count_tokens(None) == 0


def test_counts_tokens():
    assert count_tokens("Structuring the unstructured!") > 0


def test_unknown_model_falls_back_to_default():
    assert get_encoding("not-a-real-model").name == DEFAULT_ENCODING


def test_known_model_resolves():
    assert get_encoding("gpt-4o").name == "o200k_base"


def test_special_tokens_in_web_text_do_not_raise():
    assert count_tokens("some page that mentions <|endoftext|> literally") > 0
