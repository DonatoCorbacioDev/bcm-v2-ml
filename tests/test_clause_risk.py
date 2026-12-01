from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.services.clause_risk import (
    MAX_OUTPUT_TOKENS, MAX_TEXT_CHARS, _build_prompt, _call_ollama, _is_grounded, analyze_clauses,
)


# ── _build_prompt ────────────────────────────────────────────────────────────

def test_build_prompt_includes_language_and_text():
    prompt = _build_prompt("Some contract clause", "italian")
    assert "italian" in prompt
    assert "Some contract clause" in prompt
    assert "clauses" in prompt


# ── _call_ollama ─────────────────────────────────────────────────────────────

def test_call_ollama_success():
    mock_response = MagicMock()
    mock_response.json.return_value = {"response": '{"clauses": []}'}
    with patch("app.services.clause_risk.httpx.post", return_value=mock_response) as mock_post:
        result = _call_ollama("some prompt")
    assert result == '{"clauses": []}'
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["json"]["format"] == "json"
    assert mock_post.call_args.kwargs["json"]["options"] == {"num_predict": MAX_OUTPUT_TOKENS}


def test_call_ollama_http_status_error():
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "error", request=MagicMock(), response=mock_response
    )
    with patch("app.services.clause_risk.httpx.post", return_value=mock_response):
        with pytest.raises(httpx.HTTPStatusError):
            _call_ollama("some prompt")


# ── analyze_clauses ──────────────────────────────────────────────────────────

def test_analyze_clauses_empty_text():
    result = analyze_clauses("")
    assert result == {"clauses": [], "error": "Nessun testo disponibile per l'analisi."}


def test_analyze_clauses_blank_text():
    result = analyze_clauses("   \n  ")
    assert result["clauses"] == []
    assert result["error"] == "Nessun testo disponibile per l'analisi."


def test_analyze_clauses_success():
    source_text = "Some contract text that renews automatically each year."
    fake_clauses = [
        {"category": "auto-renewal", "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "..."}
    ]
    with patch(
        "app.services.clause_risk._call_ollama",
        return_value='{"clauses": ' + str(fake_clauses).replace("'", '"') + "}",
    ):
        result = analyze_clauses(source_text)
    assert result["error"] is None
    assert result["clauses"] == fake_clauses


def test_analyze_clauses_ollama_unavailable():
    with patch("app.services.clause_risk._call_ollama", side_effect=httpx.ConnectError("refused")):
        result = analyze_clauses("Some contract text")
    assert result["clauses"] == []
    assert "Servizio AI non disponibile" in result["error"]


def test_analyze_clauses_malformed_json_response():
    with patch("app.services.clause_risk._call_ollama", return_value="not json"):
        result = analyze_clauses("Some contract text")
    assert result["clauses"] == []
    assert result["error"] == "Impossibile interpretare la risposta dell'AI."


def test_analyze_clauses_missing_clauses_key():
    with patch("app.services.clause_risk._call_ollama", return_value='{"foo": "bar"}'):
        result = analyze_clauses("Some contract text")
    assert result["clauses"] == []
    assert result["error"] == "Impossibile interpretare la risposta dell'AI."


def test_analyze_clauses_drops_entries_with_empty_excerpt():
    source_text = "Some contract text that renews automatically each year."
    raw_clauses = [
        {"category": "auto-renewal", "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "..."},
        {"category": "indemnification", "excerpt": "", "riskLevel": "", "reasoning": ""},
    ]
    with patch(
        "app.services.clause_risk._call_ollama",
        return_value='{"clauses": ' + str(raw_clauses).replace("'", '"') + "}",
    ):
        result = analyze_clauses(source_text)
    assert result["error"] is None
    assert len(result["clauses"]) == 1
    assert result["clauses"][0]["category"] == "auto-renewal"


def test_analyze_clauses_drops_fabricated_excerpt_not_in_source():
    source_text = "Some contract text that renews automatically each year."
    raw_clauses = [
        {"category": "auto-renewal", "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "..."},
        {"category": "penalty", "excerpt": "a clause the model invented", "riskLevel": "HIGH", "reasoning": "..."},
    ]
    with patch(
        "app.services.clause_risk._call_ollama",
        return_value='{"clauses": ' + str(raw_clauses).replace("'", '"') + "}",
    ):
        result = analyze_clauses(source_text)
    assert result["error"] is None
    assert len(result["clauses"]) == 1
    assert result["clauses"][0]["category"] == "auto-renewal"


def test_analyze_clauses_keeps_excerpt_with_different_whitespace():
    source_text = "Some contract text that\nrenews    automatically each year."
    raw_clauses = [
        {"category": "auto-renewal", "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "..."},
    ]
    with patch(
        "app.services.clause_risk._call_ollama",
        return_value='{"clauses": ' + str(raw_clauses).replace("'", '"') + "}",
    ):
        result = analyze_clauses(source_text)
    assert len(result["clauses"]) == 1


# ── _is_grounded ─────────────────────────────────────────────────────────────

def test_is_grounded_true_for_exact_substring():
    assert _is_grounded("hello world", "say hello world today")


def test_is_grounded_false_when_not_present():
    assert not _is_grounded("hello world", "completely different text")


def test_is_grounded_normalizes_whitespace():
    assert _is_grounded("hello   world", "say hello\nworld today")


def test_analyze_clauses_truncates_long_text():
    long_text = "a" * (MAX_TEXT_CHARS * 2)
    with patch("app.services.clause_risk._call_ollama", return_value='{"clauses": []}') as mock_call:
        analyze_clauses(long_text)
    prompt_arg = mock_call.call_args.args[0]
    assert long_text not in prompt_arg
    assert "a" * MAX_TEXT_CHARS in prompt_arg


# ── validation of what the model returns (OWASP API10) ──────────────────────

def _analyze(raw: str, source_text: str = "The contract renews automatically each year."):
    with patch("app.services.clause_risk._call_ollama", return_value=raw):
        return analyze_clauses(source_text)


def test_analyze_clauses_keeps_only_the_shown_fields_with_bounded_size():
    import json
    raw = json.dumps({"clauses": [{
        "category": "  Rinnovo automatico" + "x" * 200, "excerpt": "renews automatically",
        "riskLevel": " high ", "reasoning": "r" * 5000, "html": "<script>alert(1)</script>",
    }]})
    clause = _analyze(raw)["clauses"][0]
    assert set(clause) == {"category", "excerpt", "riskLevel", "reasoning"}
    assert clause["category"].startswith("Rinnovo automatico")
    assert len(clause["category"]) == 80
    assert clause["riskLevel"] == "HIGH"
    assert len(clause["reasoning"]) == 1000


@pytest.mark.parametrize("level, expected", [("ALTO", "HIGH"), ("medio", "MEDIUM"), ("Basso", "LOW")])
def test_analyze_clauses_maps_italian_risk_levels(level, expected):
    import json
    raw = json.dumps({"clauses": [{"category": "Penali", "excerpt": "renews automatically",
                                    "riskLevel": level, "reasoning": "..."}]})
    assert _analyze(raw)["clauses"][0]["riskLevel"] == expected


@pytest.mark.parametrize("clause", [
    "not an object",
    {"category": "Penali", "excerpt": "renews automatically", "riskLevel": "CRITICAL", "reasoning": "..."},
    {"category": "", "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "..."},
    {"category": ["Penali"], "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "..."},
    {"category": "Penali", "excerpt": 42, "riskLevel": "HIGH", "reasoning": "..."},
])
def test_analyze_clauses_drops_what_cannot_be_trusted(clause):
    import json
    result = _analyze(json.dumps({"clauses": [clause]}))
    assert result == {"clauses": [], "error": None}


def test_analyze_clauses_tolerates_a_missing_reasoning():
    import json
    raw = json.dumps({"clauses": [{"category": "Penali", "excerpt": "renews automatically", "riskLevel": "LOW"}]})
    assert _analyze(raw)["clauses"][0]["reasoning"] == ""


def test_analyze_clauses_refuses_clauses_that_are_not_a_list():
    result = _analyze('{"clauses": "none"}')
    assert result == {"clauses": [], "error": "Impossibile interpretare la risposta dell'AI."}


def test_ollama_failure_keeps_its_detail_out_of_the_answer():
    error = httpx.ConnectError("[Errno 111] Connection refused http://host.docker.internal:11434")
    with patch("app.services.clause_risk._call_ollama", side_effect=error):
        result = analyze_clauses("Some contract text")
    assert result["error"] == "Servizio AI non disponibile, riprova più tardi."
    assert "11434" not in result["error"]

# ── an answer cut off at MAX_OUTPUT_TOKENS ──────────────────────────────────

_WHOLE = '{"category": "Rinnovo automatico", "excerpt": "renews automatically", "riskLevel": "HIGH", "reasoning": "r"}'
_MADE_UP = '{"category": "Esclusiva", "excerpt": "not in the text", "riskLevel": "LOW", "reasoning": "r"}'


def test_a_cut_off_answer_keeps_the_clauses_written_in_full():
    raw = '{"clauses": [' + _WHOLE + ",\n " + _MADE_UP + ', {"category": "Manleva", "excerpt": "renews'
    result = _analyze(raw)
    assert result["error"] is None
    assert [c["category"] for c in result["clauses"]] == ["Rinnovo automatico"]


def test_a_cut_off_answer_with_no_whole_clause_cannot_be_read():
    result = _analyze('{"clauses": [{"category": "Rinnovo automatico", "excerpt": "ren')
    assert result == {"clauses": [], "error": "Impossibile interpretare la risposta dell'AI."}


def test_a_cut_off_answer_without_the_clauses_list_cannot_be_read():
    result = _analyze('{"summary": "the contract renews')
    assert result == {"clauses": [], "error": "Impossibile interpretare la risposta dell'AI."}


def test_a_complete_answer_is_read_as_before():
    result = _analyze('{"clauses": [' + _WHOLE + ', ' + _MADE_UP + ']}')
    assert [c["category"] for c in result["clauses"]] == ["Rinnovo automatico"]
