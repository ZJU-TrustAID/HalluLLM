import pytest

from hallullm.detection.evaluation.metrics import binary_risk_metrics


def test_per_method_coverage_and_nested_export(tmp_path):
    import json

    from hallullm.detection.core.results import DetectionResult, ScoreResult
    from hallullm.detection.datasets.schema import DatasetRecord
    from hallullm.detection.evaluation import BenchmarkRunner

    class Pipeline:
        def detect(self, example):
            scores = [ScoreResult(method="only_first", score=0.8, risk=0.2)] if example.response == "first" else []
            return DetectionResult(score=0.8, risk=0.2, is_hallucinated=False,
                                   threshold=0.5, method_scores=scores)

    report = BenchmarkRunner(Pipeline(), granularity="response").evaluate([
        DatasetRecord(id="1", response="first", response_label=False),
        DatasetRecord(id="2", response="second", response_label=True),
    ])
    assert report.metrics["only_first"]["coverage"] == 0.5
    path = tmp_path / "nested" / "report.json"
    report.write_json(path)
    report.write_csv(path.with_suffix(".csv"))
    assert json.loads(path.read_text())["metrics"]["only_first"]["count"] == 1


def test_average_precision_is_invariant_to_tie_order():
    first = binary_risk_metrics([0.5, 0.5], [True, False])
    second = binary_risk_metrics([0.5, 0.5], [False, True])
    assert first["pr_auc"] == second["pr_auc"] == 0.5


def test_average_precision_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    risks = [0.1, 0.8, 0.8, 0.8, 0.3, 0.3]
    labels = [True, False, True, False, True, False]
    assert binary_risk_metrics(risks, labels)["pr_auc"] == pytest.approx(
        metrics.average_precision_score(labels, risks)
    )


def test_cli_local_dataset_exports_and_reports_empty_evaluation(tmp_path, capsys):
    import json

    from hallullm.cli import main

    path = tmp_path / "labeled.jsonl"
    row = {"id": "1", "response": "answer", "samples": ["answer"], "response_label": False}
    path.write_text(json.dumps(row) + "\n")
    output = tmp_path / "nested" / "report.json"
    args = ["detect", "benchmark", "--method", "exact_match_consistency", "--dataset", str(path),
            "--granularity", "response", "--out", str(output)]
    assert main(args) == 0
    assert output.exists()
    assert not output.with_suffix(".csv").exists()
    assert json.loads(output.read_text())["metadata"]["dataset_path"] == str(path)
    del row["response_label"]
    path.write_text(json.dumps(row) + "\n")
    assert main(args) == 2
    assert "no methods were evaluated" in capsys.readouterr().err


def test_cli_out_cannot_replace_dataset(tmp_path, capsys):
    from hallullm.cli import main

    source = tmp_path / "answers.json"
    source.write_text('[{"id":"1","response":"answer","response_label":false}]')
    assert main([
        "detect", "benchmark", "--dataset", str(source),
        "--method", "exact_match_consistency", "--out", str(source),
    ]) == 2
    assert "must not overwrite the dataset" in capsys.readouterr().err
    assert source.read_text().startswith('[{"id"')
