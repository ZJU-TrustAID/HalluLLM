import json
import sys
from pathlib import Path

import yaml

from hallullm.detection import Detector
from hallullm.detection.api.report import DetectionReport
from hallullm.detection.backends.api import CallableLLMBackend
from hallullm.detection.core.results import DetectionResult, ScoreResult


def test_hub_method_and_model_source(tmp_path, monkeypatch):
    from hallullm import hub_adapter

    seen = {}

    class Backend:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def detect(self, prompt):
            return DetectionReport.from_result(
                DetectionResult(
                    score=0.8,
                    risk=0.2,
                    is_hallucinated=False,
                    threshold=0.5,
                    method_scores=[ScoreResult(method="mtp", score=0.8, risk=0.2)],
                ),
                prompt=prompt,
                response="answer",
            )

    monkeypatch.setattr("hallullm.detection.Detector", Backend)
    assert (
        hub_adapter.run_detection(
            {
                "chapter_params": {
                    "detection_method": "mtp",
                    "detection_prompt": "question",
                },
                "models": {"default": {"source": "local_path", "path": "/models/test"}},
            },
            tmp_path,
        )
        == 0
    )
    assert seen["method"] == "mtp" and seen["model"] == "/models/test"
    assert "preset" not in seen
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["data"]["method"] == "mtp"


def test_hub_benchmark_uses_nested_cli(tmp_path, monkeypatch):
    from hallullm import hub_adapter

    captured = []

    def fake_run(command):
        captured.extend(command)
        return 2, ""

    monkeypatch.setattr(hub_adapter, "_run_cli", fake_run)
    config = {
        "chapter_params": {"bench_detection_method": "mtp", "detection_dataset": "textbook_toy"},
        "models": {"default": {"source": "local_path", "path": "/models/test"}},
    }
    assert hub_adapter.run_benchmark_detection(config, tmp_path) == 2
    assert captured[:5] == [sys.executable, "-m", "hallullm", "detect", "benchmark"]
    assert captured[captured.index("--out") + 1] == str(tmp_path / "detection_benchmark.json")


def test_frontend_manifest_has_methods_not_backend_presets():
    root = Path(__file__).parents[1]
    for name in ("chapter.yaml", "chapter.en.yaml"):
        config = yaml.safe_load((root / name).read_text(encoding="utf-8"))
        keys = {p["key"] for p in config["params"]}
        assert "preset" not in keys and "bench_preset" not in keys
        assert {
            "detection_method",
            "bench_detection_method",
            "detection_prompt",
        } <= keys


def test_sentence_only_report_aggregates_selected_method():
    report = Detector(
        "selfcheck_ngram", backend=CallableLLMBackend(lambda *a, **k: "An answer.")
    ).detect(response="An answer.", samples=["An answer."])
    assert report.result.risk == sum(u.risk for u in report.result.units) / len(
        report.result.units
    )
    assert report.result.method_scores == []


def test_live_method_ids_match_public_registry():
    import re

    from hallullm.detection.methods import METHODS

    root = Path(__file__).parents[1]
    code = (root / "web_demo/static/real.js").read_text(encoding="utf-8")
    assert "PRINCIPLE_KEYS" not in code
    for old in ("exact_match", "response_cosine", "semantic_entropy", "bertscore"):
        assert not re.search(r"\b" + old + r": \{ titleKey:", code)
    for method in (
        "exact_match_consistency",
        "response_cosine_consistency",
        "response_semantic_entropy",
    ):
        assert method in METHODS and method + ": { titleKey:" in code


def test_api_transport_uses_explicit_client_configuration(monkeypatch):
    from hallullm.detection.backends.factory import create_backend

    captured = {}

    def client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setenv("TEST_MODEL_KEY", "test-key")
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    backend = create_backend(
        "served-model",
        "openai-compatible",
        api_base="http://127.0.0.1:8000/v1",
        api_key_env="TEST_MODEL_KEY",
    )
    assert captured == {"api_key": "test-key", "base_url": "http://127.0.0.1:8000/v1"}
    assert backend.model == "served-model"
