import json
from itertools import permutations

import pytest

from hallucination.detection.calibration import (
    CalibrationBundle,
    CalibrationRegistry,
    ProbabilityCalibrator,
    ThresholdCalibrator,
)
from hallucination.detection.cli import main
from hallucination.detection.core.results import (
    DetectionResult,
    ScoreResult,
    UnitResult,
)


def make_result():
    return DetectionResult(
        score=0.2,
        risk=0.8,
        is_hallucinated=True,
        threshold=0.5,
        method_scores=[ScoreResult(method="mtp", score=0.2, risk=0.8)],
    )


def test_specific_bundle_wins_regardless_of_order():
    specific = CalibrationBundle.fit(
        [0.1, 0.9], [1, 0], score_name="mtp", probability_method="isotonic"
    )
    generic = CalibrationBundle.fit(
        [0.1, 0.9], [0, 1], score_name="*", probability_method="isotonic"
    )
    for order in permutations([specific, generic]):
        result = make_result()
        registry = CalibrationRegistry(list(order))
        registry.apply_result(result)
        assert result.risk == pytest.approx(
            registry.for_score("mtp", "response").calibrate_risk(0.8)
        )


def test_unmatched_threshold_cannot_change_decision():
    unrelated = CalibrationBundle.fit([0.8, 0.9], [0, 1], score_name="other")
    result = make_result()
    CalibrationRegistry([CalibrationBundle(score_name="mtp"), unrelated]).apply_result(
        result
    )
    assert result.threshold == 0.5 and result.is_hallucinated


def test_conflicting_thresholds_keep_per_method_decisions():
    high = CalibrationBundle.fit([0.8, 0.9], [0, 1], score_name="mtp")
    low = CalibrationBundle.fit([0.1, 0.2], [0, 1], score_name="lntp")
    result = make_result()
    result.method_scores.append(ScoreResult(method="lntp", score=0.7, risk=0.3))
    CalibrationRegistry([high, low]).apply_result(result)
    assert result.threshold == 0.5
    assert result.method_scores[0].calibration["is_hallucinated"] is False
    assert result.method_scores[1].calibration["is_hallucinated"] is True


def test_sentence_aggregates_update_alongside_response():
    result = make_result()
    result.units = [
        UnitResult(
            text="sentence",
            index=0,
            unit_type="sentence",
            score=0.2,
            risk=0.8,
            method_scores=[
                ScoreResult(method="mtp", score=0.2, risk=0.8, level="sentence")
            ],
        )
    ]
    bundle = CalibrationBundle.fit(
        [0.1, 0.9], [1, 0], score_name="mtp", probability_method="isotonic"
    )
    bundle.apply_result(result, default_threshold=0.7)
    assert result.units[0].risk == 0.5
    assert result.units[0].label == "low_risk"
    assert result.threshold == 0.7


def test_duplicate_and_invalid_registry_rejected():
    bundle = CalibrationBundle(score_name="mtp")
    with pytest.raises(ValueError, match="duplicate"):
        CalibrationRegistry([bundle, bundle])
    with pytest.raises(TypeError):
        CalibrationRegistry([{}])


def test_boundary_threshold_survives_serialization(tmp_path):
    threshold = ThresholdCalibrator(
        objective="cost", false_positive_cost=10, false_negative_cost=1
    ).fit([1.0, 1.0], [0, 1])
    assert threshold.threshold > 1 and threshold.score == 1
    path = tmp_path / "nested" / "threshold.json"
    threshold.save(path)
    assert ThresholdCalibrator.load(path).predict([0, 1]) == [False, False]


@pytest.mark.parametrize("method", ["platt", "isotonic", "temperature"])
def test_confidence_and_risk_fit_equivalence(method):
    risks = [0.1, 0.2, 0.6, 0.9]
    labels = [0, 0, 1, 1]
    a = CalibrationBundle.fit(risks, labels, probability_method=method)
    b = CalibrationBundle.fit(
        [1 - x for x in risks],
        labels,
        score_kind="confidence",
        probability_method=method,
    )
    assert [a.calibrate_risk(x) for x in risks] == pytest.approx(
        [b.calibrate_risk(x) for x in risks]
    )
    for target in ("hallucination", "correct"):
        c = CalibrationBundle.fit(
            risks, labels, target=target, probability_method=method
        )
        assert all(0 <= c.calibrate_risk(x) <= 1 for x in risks)


@pytest.mark.parametrize(
    "payload",
    [
        {"method": "temperature", "params": {"temperature": 0}},
        {"method": "platt", "params": {"a": float("nan"), "b": 0}},
        {"method": "isotonic", "params": {"x": [0.8, 0.2], "y": [0, 1]}},
        {"method": "isotonic", "params": {"x": [0.2, 0.8], "y": [1, 0]}},
        {"method": "platt", "params": {"a": 1, "b": 0}, "split": " Test "},
    ],
)
def test_invalid_probability_artifacts_rejected(payload):
    with pytest.raises(ValueError):
        ProbabilityCalibrator.from_dict(payload)


def test_invalid_threshold_configuration_and_unfit_save(tmp_path):
    with pytest.raises(ValueError):
        ThresholdCalibrator(false_positive_cost=-1)
    with pytest.raises(ValueError):
        ThresholdCalibrator.from_dict({"threshold": float("nan")})
    with pytest.raises(ValueError):
        ThresholdCalibrator().save(tmp_path / "invalid.json")
    with pytest.raises(ValueError):
        CalibrationBundle.fit([[0.1], [0.8]], [0, 1])


def test_cli_confidence_fit_and_heldout_report(tmp_path, capsys):
    val = tmp_path / "val.jsonl"
    test = tmp_path / "test.jsonl"
    val.write_text(
        "".join(
            json.dumps({"confidence": v, "label": label}) + "\n"
            for v, label in zip([0.9, 0.8, 0.3, 0.1], [0, 0, 1, 1], strict=True)
        )
    )
    test.write_text(
        "".join(
            json.dumps({"confidence": v, "label": label, "split": "test"}) + "\n"
            for v, label in zip([0.85, 0.15], [0, 1], strict=True)
        )
    )
    output = tmp_path / "new" / "cal.json"
    evaluation = tmp_path / "new" / "eval.json"
    args = [
        "calibrate",
        "--scores",
        str(val),
        "--score-kind",
        "confidence",
        "--method",
        "platt",
        "--fit-threshold",
        "--score-name",
        "mtp",
        "--granularity",
        "response",
        "--out",
        str(output),
        "--evaluation-scores",
        str(test),
        "--evaluation-out",
        str(evaluation),
    ]
    assert main(args) == 0
    assert json.loads(evaluation.read_text())["calibrated_metrics"]["count"] == 2
    assert CalibrationBundle.load(output).metadata["n"] == 4
    assert (
        main(
            [
                "calibrate",
                "--scores",
                str(test),
                "--out",
                str(output),
                "--score-kind",
                "confidence",
            ]
        )
        == 2
    )
    assert "test split" in capsys.readouterr().err


def test_cli_rejects_orientation_and_same_file(tmp_path, capsys):
    assert (
        main(
            [
                "calibrate",
                "--scores",
                "missing",
                "--out",
                "missing",
                "--score-field",
                "risk",
                "--score-kind",
                "confidence",
            ]
        )
        == 2
    )
    assert "disagree" in capsys.readouterr().err
    assert (
        main(
            [
                "calibrate",
                "--scores",
                str(tmp_path / "same"),
                "--evaluation-scores",
                str(tmp_path / "same"),
                "--out",
                "missing",
            ]
        )
        == 2
    )
    assert "separate" in capsys.readouterr().err


def test_benchmark_uses_score_level_and_default_threshold():
    from hallucination.detection.datasets.schema import DatasetRecord
    from hallucination.detection.evaluation import BenchmarkRunner

    class Pipeline:
        def detect(self, example):
            result = make_result()
            result.method_scores[0].level = "token"
            return result

    bundle = CalibrationBundle(score_name="mtp", granularity="token")
    report = BenchmarkRunner(
        Pipeline(), granularity="response", threshold=0.7, calibration=bundle
    ).evaluate(
        [
            DatasetRecord(id="a", response="answer", response_label=True),
        ]
    )
    assert report.metrics["mtp"]["calibrated_threshold"] == 0.7


def test_unknown_bundle_does_not_erase_calibrated_result():
    result = make_result()
    fitted = CalibrationBundle.fit(
        [0.1, 0.9], [1, 0], score_name="mtp", probability_method="isotonic"
    )
    fitted.apply_result(result)
    assert CalibrationBundle(score_name="other").apply_result(result) == []
    assert result.method_scores[0].calibrated_risk == 0.5


def test_reapplication_does_not_keep_stale_sentence_calibration():
    result = make_result()
    result.units = [
        UnitResult(
            text="sentence",
            index=0,
            unit_type="sentence",
            score=0.2,
            risk=0.8,
            method_scores=[
                ScoreResult(method="mtp", score=0.2, risk=0.8, level="sentence")
            ],
        )
    ]
    all_levels = CalibrationBundle.fit(
        [0.1, 0.9], [1, 0], score_name="mtp", probability_method="isotonic"
    )
    all_levels.apply_result(result)
    assert result.units[0].risk == 0.5
    CalibrationBundle(score_name="mtp", granularity="response").apply_result(result)
    assert result.units[0].risk == 0.8
    assert result.units[0].method_scores[0].calibrated_risk is None


def test_cli_protects_input_file(tmp_path, capsys):
    path = tmp_path / "scores.jsonl"
    original = '{"risk":0.1,"label":false}\n'
    path.write_text(original)
    assert main(["calibrate", "--scores", str(path), "--out", str(path)]) == 2
    assert "overwrite" in capsys.readouterr().err
    assert path.read_text() == original


def test_threshold_cost_search_matches_exhaustive_decisions():
    import numpy as np

    risks = [0.0, 0.2, 0.2, 0.7, 1.0]
    labels = [0, 1, 0, 1, 0]
    for fp_cost, fn_cost in [(1, 1), (10, 1), (1, 10)]:
        result = ThresholdCalibrator(
            objective="cost", false_positive_cost=fp_cost, false_negative_cost=fn_cost
        ).fit(risks, labels)
        costs = []
        for threshold in [0, 0.1, 0.2, 0.3, 0.7, 0.8, 1, np.nextafter(1.0, np.inf)]:
            costs.append(
                sum(
                    fp_cost
                    if risk >= threshold and not label
                    else fn_cost
                    if risk < threshold and label
                    else 0
                    for risk, label in zip(risks, labels, strict=True)
                )
            )
        assert result.score == min(costs)
