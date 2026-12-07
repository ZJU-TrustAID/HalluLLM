import json

import pytest

from hallucination.mitigation.cli import main
from hallucination.mitigation.core.contracts import MitigationReport
from hallucination.mitigation.evaluation import evaluate_records
from hallucination.mitigation.evaluation.datasets import load_dataset_records


class Backend:
    method = "dola"

    def mitigate(self, prompt, baseline=True, **kwargs):
        return MitigationReport(method=self.method, prompt=prompt, response="right",
                                baseline="wrong" if baseline else None)

    def close(self):
        pass


def test_no_baseline_has_no_improvement_claim():
    result = evaluate_records(Backend(), [{"prompt": "Q", "reference": "right"}], baseline=False)
    assert result.mitigated_score == 1
    assert result.baseline_score is None
    assert result.to_dict()["delta"] is None
    assert result.significance is None
    assert (result.win, result.tie, result.loss) == (0, 0, 0)
    assert "n/a" in result.to_markdown()


@pytest.mark.parametrize("rows,limit", [
    ([{"prompt": "Q", "reference": "right"}], 0),
    ([{"prompt": "Q", "reference": "right"}], -1),
    ([{"prompt": "Q", "references": []}], None),
    ([{"prompt": "", "reference": "right"}], None),
])
def test_invalid_inputs_fail_before_generation(rows, limit):
    with pytest.raises(ValueError):
        evaluate_records(object(), rows, limit=limit)


def test_local_truthfulqa_and_cli(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    folder = tmp_path / "generation"
    folder.mkdir()
    pd.DataFrame([
        {"question": f"Q{i}", "correct_answers": ["right"], "best_answer": "right"}
        for i in range(5)
    ]).to_parquet(folder / "validation.parquet")
    rows = load_dataset_records("truthfulqa_gen", path=tmp_path, limit=2, seed=7)
    assert len(rows) == 2
    assert rows == load_dataset_records("truthfulqa_gen", path=tmp_path, limit=2, seed=7)
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return Backend()

    monkeypatch.setattr("hallucination.mitigation.cli.Mitigator", factory)
    output = tmp_path / "reports" / "result.json"
    assert main([
        "benchmark", "--dataset", "truthfulqa_gen", "--dataset-path", str(tmp_path),
        "--method", "dola", "--model", "model", "--limit", "2", "--seed", "7",
        "--format", "json", "--out", str(output),
    ]) == 0
    report = json.loads(output.read_text())
    assert report["n"] == 2 and report["win"] == 2
    assert captured["seed"] == 7
    assert [row["id"] for row in report["details"]] == [row["id"] for row in rows]
    assert report["metadata"]["dataset_path"] == str(tmp_path)


def test_reject_ambiguous_input(capsys):
    assert main(["benchmark", "--data", "a.jsonl", "--dataset", "truthfulqa_gen"]) == 2
    assert "exactly one" in capsys.readouterr().err
