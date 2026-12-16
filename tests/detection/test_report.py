import json

from hallullm.detection.api.report import DetectionReport
from hallullm.detection.core.results import DetectionResult, ScoreResult


def make_report():
    result = DetectionResult(
        score=0.25, risk=0.75, is_hallucinated=True, threshold=0.5,
        method_scores=[ScoreResult(method="mtp", score=0.25, risk=0.75,
                                   raw={"min_token": "磷虾"})],
    )
    return DetectionReport.from_result(result, prompt="吃什么？", response="蓝鲸吃磷虾。")


def test_save_preserves_full_report_and_creates_directories(tmp_path):
    report = make_report()
    path = tmp_path / "nested" / "detection.json"
    assert report.save(path) is None
    assert json.loads(path.read_text(encoding="utf-8")) == report.to_dict()


def test_print_shows_answer_and_scores_without_raw_details(capsys):
    report = make_report()
    print(report)
    text = capsys.readouterr().out
    assert "蓝鲸吃磷虾。" in text
    assert "mtp" in text
    assert "Score: 0.2500 | Risk: 0.7500" in text
    assert "True (threshold 0.5)" in text
    assert "min_token" not in text


def test_batch_summary_and_missing_response():
    report = make_report()
    batch = DetectionReport(results=[report.result, report.result], responses=["first", "second"])
    text = str(batch)
    assert "1/2" in text and "2/2" in text
    assert "first" in text and "second" in text
    assert "Response:" in str(DetectionReport(results=[report.result]))
