"""Offline unit tests for constrained_translation.llama_cpp_backend."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from constrained_translation.llama_cpp_backend import LlamaCppBackend
from constrained_translation.protocol import BackendProtocol
from constrained_translation.vllm_backend import BackendError


def _mock_response(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = str(payload)
    return resp


def test_llama_cpp_backend_satisfies_protocol() -> None:
    backend = LlamaCppBackend(base_url="http://127.0.0.1:8080/", model="gemma-4-26b")
    assert isinstance(backend, BackendProtocol)
    assert backend.base_url == "http://127.0.0.1:8080"


def test_empty_grammar_raises_when_unconstrained_not_allowed() -> None:
    backend = LlamaCppBackend(base_url="http://127.0.0.1:8080", model="gemma-4-26b")
    with pytest.raises(BackendError, match="Empty grammar"):
        backend.generate(prompt="hello", grammar="", max_tokens=16)


def test_unconstrained_allowed_omits_grammar_field() -> None:
    backend = LlamaCppBackend(
        base_url="http://127.0.0.1:8080",
        model="gemma-4-26b",
        allow_unconstrained=True,
    )
    resp = _mock_response(
        200,
        {
            "choices": [{"text": "hola mundo"}],
            "usage": {
                "prompt_tokens": 14,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
            "timings": {"cache_n": 10, "predicted_per_second": 42.5},
        },
    )
    with patch("requests.post", return_value=resp) as mock_post:
        res = backend.generate(prompt="Translate:", grammar="", max_tokens=16, temperature=0.0)

    assert res.text == "hola mundo"
    assert res.prompt_tokens == 14
    assert res.output_tokens == 2
    assert res.token_ids == []
    assert backend.last_timings["cache_n"] == 10
    assert backend.last_timings["predicted_per_second"] == 42.5
    sent_payload = mock_post.call_args.kwargs["json"]
    assert "grammar" not in sent_payload
    assert sent_payload["cache_prompt"] is True
    assert sent_payload["stop"] == ["\n"]


def test_constrained_generate_sends_grammar_and_populates_ids_if_requested() -> None:
    backend = LlamaCppBackend(
        base_url="http://127.0.0.1:8080",
        model="gemma-4-26b",
        populate_token_ids=True,
    )
    gen_resp = _mock_response(
        200,
        {
            "choices": [{"text": "hola"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        },
    )
    tok_404 = _mock_response(404, {"error": "not found"})
    tok_ok = _mock_response(200, {"tokens": [123, 456]})

    with patch("requests.post", side_effect=[gen_resp, tok_404, tok_ok]) as mock_post:
        res = backend.generate(
            prompt="Translate:",
            grammar='root ::= "hola"\n',
            max_tokens=16,
        )

    assert res.text == "hola"
    assert res.token_ids == [123, 456]
    assert mock_post.call_args_list[0].kwargs["json"]["grammar"] == 'root ::= "hola"\n'
    assert mock_post.call_args_list[2].args[0].endswith("/upstream/gemma-4-26b/tokenize")


def test_decode_tokens_supports_content_key_and_upstream_fallback() -> None:
    backend = LlamaCppBackend(base_url="http://127.0.0.1:8080", model="gemma-4-26b")
    detok_404 = _mock_response(404, {"error": "not found"})
    detok_ok = _mock_response(200, {"content": "hola"})

    with patch("requests.post", side_effect=[detok_404, detok_ok]):
        text = backend.decode_tokens([123])
    assert text == "hola"


def test_is_available_checks_models_then_health() -> None:
    backend = LlamaCppBackend(base_url="http://127.0.0.1:8080", model="gemma-4-26b")
    ok_resp = _mock_response(200, {"data": []})
    with patch("requests.get", return_value=ok_resp):
        assert backend.is_available() is True


def test_to_llama_gbnf_converts_rule_names_without_corrupting_literals() -> None:
    from constrained_translation.llama_cpp_backend import _to_llama_gbnf

    ebnf = (
        'root           ::= translation\n'
        'translation    ::= (" ")* lex_core (" ")* "\\n"?\n'
        'lex_core       ::= tok_unit (" " tok_unit)*\n'
        'tok_unit       ::= PUNCT* (attested_token | unk_marker | morph_word) PUNCT*\n'
        'PUNCT          ::= "." | "PUNCT"\n'
        'attested_token ::= "attested_token" | "hello"\n'
        'morph_word     ::= morph_prefix? morph_stem morph_suffix?\n'
        'morph_prefix   ::= "re"\n'
        'morph_stem     ::= "crea"\n'
        'morph_suffix   ::= "dor"\n'
        'unk_marker     ::= "[UNK:Philemon]"\n'
    )
    gbnf = _to_llama_gbnf(ebnf)
    assert "lex-core" in gbnf
    assert "tok-unit" in gbnf
    assert "punct ::= " in gbnf or "punct          ::=" in gbnf
    assert "attested-token ::=" in gbnf
    assert "morph-word" in gbnf
    assert "morph-prefix?" in gbnf
    assert "morph-stem" in gbnf
    assert "morph-suffix?" in gbnf
    assert "unk-marker" in gbnf
    # Quoted literals with identical spelling must remain untouched
    assert '"PUNCT"' in gbnf
    assert '"attested_token"' in gbnf
