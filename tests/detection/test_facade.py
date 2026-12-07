import math

import pytest

from hallucination.detection import Detector, detect
from hallucination.detection.backends.demo import (
    DemoLLMBackend,
    HashingEmbeddingBackend,
)
from hallucination.detection.calibration import CalibrationBundle
from hallucination.detection.core.results import DetectionExample


class Tokens:
    def generate_detection_example(self, prompt, **kwargs):
        return DetectionExample(
            prompt=prompt,
            response="generated",
            token_logprobs=[math.log(0.25)],
            top_logprobs=[{"a": math.log(0.25), "b": math.log(0.75)}],
        )

    def score_response(self, prompt, response):
        example = self.generate_detection_example(prompt)
        example.response = response
        return example


@pytest.mark.parametrize("method", ["mtp", "lntp", "token_entropy"])
def test_explicit_method_only(method):
    detector = Detector(method, backend=Tokens())
    report = detector.detect("question")
    assert detector.available_methods() == [method]
    assert [s.method for s in report.result.method_scores] == [method]
    assert "preset" not in report.metadata
    assert report.to_json() and report.to_markdown()


def test_model_defaults_to_hf_without_preset(monkeypatch):
    calls = []

    def create(model, **kwargs):
        calls.append(model)
        return Tokens()

    monkeypatch.setattr(
        "hallucination.detection.backends.hf_whitebox.HuggingFaceWhiteBoxBackend.from_pretrained",
        create,
    )
    detector = Detector("mtp", "local-model")
    assert not calls
    assert detector.detect("question").result.risk == 0.75
    assert calls == ["local-model"]


def test_existing_answer_is_not_replaced():
    detector = Detector("mtp", backend=Tokens())
    assert detector.detect("question", response="original").responses == ["original"]


def test_missing_backend_capability_is_error():
    with pytest.raises(ValueError, match="generate_detection_example"):
        Detector("mtp", backend=DemoLLMBackend()).detect("question")
    with pytest.raises(ValueError, match="score_response"):
        Detector("mtp", backend=object()).detect("question", response="original")


def test_no_implicit_backend_or_legacy_preset():
    with pytest.raises(TypeError):
        Detector(preset="old")
    with pytest.raises(ValueError, match="model is required"):
        Detector("mtp").detect("question")
    with pytest.raises(ValueError, match="method must be"):
        Detector("unknown")


def test_response_only_uses_no_generation_model():
    report = Detector("exact_match_consistency").detect(
        response="answer", samples=["answer", "different"]
    )
    assert report.result.risk == 0.5
    assert report.result.cost["generation_calls"] == 0
    with pytest.raises(ValueError, match="samples"):
        Detector("exact_match_consistency").detect(response="answer")
    with pytest.raises(ValueError):
        Detector("exact_match_consistency").detect(response="answer", samples=[])


def test_reuses_pipeline_and_detect_many():
    detector = Detector(
        "response_cosine_consistency",
        backend=DemoLLMBackend(),
        embedding=HashingEmbeddingBackend(),
    )
    pipeline = detector.as_pipeline()
    report = detector.detect_many(["Q1", "Q2"])
    assert detector.as_pipeline() is pipeline
    assert len(report.results) == 2
    assert report.to_dict()["summary"]["count"] == 2
    with pytest.raises(ValueError):
        detector.detect_many([])


def test_calibration_matches_selected_method():
    bundle = CalibrationBundle.fit(
        [0.1, 0.9], [0, 1], score_name="mtp", probability_method="isotonic"
    )
    report = Detector("mtp", backend=Tokens(), calibration=bundle).detect("Q")
    assert report.result.method_scores[0].calibrated_risk is not None
    with pytest.raises(ValueError, match="does not match"):
        Detector("lntp", backend=Tokens(), calibration=bundle).detect("Q")


def test_convenience_function_routes_constructor_options():
    assert (
        detect(
            "Q", method="mtp", backend=Tokens(), detector_options={"threshold": 0.9}
        ).result.threshold
        == 0.9
    )


def test_auxiliary_failure_does_not_change_method(monkeypatch):
    def fail(*args, **kwargs):
        raise ImportError("NLI unavailable")

    monkeypatch.setattr(
        "hallucination.detection.backends.nli.BidirectionalNLIBackend", fail
    )
    with pytest.raises(ImportError, match="NLI unavailable"):
        Detector("response_semantic_entropy").detect(
            response="answer", samples=["answer"]
        )
