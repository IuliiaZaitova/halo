import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from idiom_rl import llm
from idiom_rl.judge import ApiJudge, parse_label
from idiom_rl.matching import idiom_key, match, tokens


def _hit(idiom, sentence):
    return match(idiom_key(idiom), tokens(sentence))


def test_matcher_finds_inflected_idiom():
    assert _hit("um den heißen Brei herumreden", "Rede nicht lange um den heißen Brei herum: komm zur Sache!")
    assert _hit("kalte Füße bekommen", "Tom bekommt kalte Füße.")


def test_matcher_rejects_literal_lookalikes():
    assert not _hit("zur Sprache kommen", "Er spricht mehrere Sprachen und kommt aus Wien.")
    assert not _hit("den Nagel auf den Kopf treffen", "Der Hund trifft den Ball.")


def test_parse_label():
    assert parse_label('{"label": "Literal", "reason": "x"}') == ("literal", "x")
    assert parse_label("nonsense")[0] is None
    assert parse_label('{"label": "great"}')[0] is None


def test_llm_client_against_mock_server(tmp_path, monkeypatch):
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["body"] = body
            if "response_format" in body and not seen.get("rejected"):
                seen["rejected"] = True          # simulate an endpoint without json mode: the client must drop it and retry
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "unsupported parameter: response_format"}')
                return
            out = {"choices": [{"message": {"content": '{"label": "figurative", "reason": "ok"}'}}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("COST_LOG", str(tmp_path / "cost.jsonl"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    j = ApiJudge("m", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="")
    assert j.label("s", "i", "r", "h")[0] == "figurative"
    assert seen["rejected"]
    log = [json.loads(line) for line in (tmp_path / "cost.jsonl").read_text().splitlines()]
    assert log[0]["usd"] == 0.0 and "response_format" in log[0]["dropped_params"]
    srv.shutdown()


def test_budget_guard(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("COST_LOG", str(tmp_path / "cost.jsonl"))
    monkeypatch.setenv("LLM_BUDGET_USD", "0.001")
    (tmp_path / "cost.jsonl").write_text(json.dumps({"usd": 0.01}) + "\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    with pytest.raises(llm.BudgetExceeded):
        llm.chat([{"role": "user", "content": "hi"}], model="m", purpose="t")
