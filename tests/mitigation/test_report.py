from __future__ import annotations

import json

from hallullm.mitigation.api.report import MitigationReport


def test_report_json_roundtrip(tmp_path) -> None:
    report = MitigationReport(
        method="cove",
        prompt="Q?",
        baseline="A.",
        response="B.",
        trace={"steps": 2},
        warnings=["w"],
        cost={"latency_seconds": 0.1},
        provenance={"provider": "callable"},
    )
    path = tmp_path / "report.json"
    payload = report.to_json(path)
    assert path.exists()
    data = json.loads(payload)
    assert data["schema_version"] == "hm/report/v1"
    assert data["response"] == "B."


def test_report_markdown_contains_baseline_and_response() -> None:
    report = MitigationReport(method="dola", prompt="Q?", baseline="A.", response="B.")
    text = report.to_markdown()
    assert "## Baseline" in text
    assert "## Mitigated" in text
    assert "A." in text and "B." in text


def test_save_and_print_summary(tmp_path, capsys):
    report = MitigationReport(
        method="dola", prompt="问题", baseline="原始回答", response="缓解回答",
        trace={"internal_step": 1}, warnings=["warning"], cost={"tokens": 2},
    )
    path = tmp_path / "nested" / "mitigation.json"
    assert report.save(path) is None
    assert json.loads(path.read_text(encoding="utf-8")) == report.to_dict()
    print(report)
    text = capsys.readouterr().out
    assert "dola" in text and "原始回答" in text and "缓解回答" in text
    assert "internal_step" not in text


def test_summary_without_baseline():
    report = MitigationReport(method="cove", prompt="Q?", response="answer")
    assert "Baseline response" not in str(report)
    assert "Mitigated response: answer" in str(report)
