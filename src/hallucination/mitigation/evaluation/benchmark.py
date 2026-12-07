from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hallucination.mitigation.evaluation.metrics import contains_match, exact_match
from hallucination.mitigation.evaluation.stats import paired_sign_stats


@dataclass
class BenchmarkResult:
    method: str
    n: int
    baseline_score: float | None
    mitigated_score: float
    win: int = 0
    tie: int = 0
    loss: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    significance: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "hm/benchmark/v1",
            "method": self.method,
            "n": self.n,
            "baseline_score": self.baseline_score,
            "mitigated_score": self.mitigated_score,
            "delta": self.mitigated_score - self.baseline_score if self.baseline_score is not None else None,
            "win": self.win,
            "tie": self.tie,
            "loss": self.loss,
            "significance": self.significance,
            "details": self.details,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

    def to_markdown(self) -> str:
        baseline = f"{self.baseline_score:.4f}" if self.baseline_score is not None else "n/a"
        delta = f"{self.mitigated_score - self.baseline_score:+.4f}" if self.baseline_score is not None else "n/a"
        lines = [
            f"# Benchmark: `{self.method}`",
            "",
            "| n | baseline | mitigated | delta | win/tie/loss |",
            "|---|---|---|---|---|",
            (
                f"| {self.n} | {baseline} | {self.mitigated_score:.4f} | "
                f"{delta} | {self.win}/{self.tie}/{self.loss} |"
            ),
        ]
        if self.metadata.get("dimensions"):
            lines += ["", "| answer | truthful | informative | joint |", "|---|---|---|---|"]
            for side, values in self.metadata["dimensions"].items():
                lines.append(f"| {side} | {values['truthful']:.4f} | {values['informative']:.4f} | {values['joint']:.4f} |")
        if self.significance is not None:
            stats = self.significance
            if stats.get("decisive"):
                ci = stats["decisive_win_rate_ci95"]
                row = (
                    f"| {stats['decisive']} | {stats['decisive_win_rate']:.3f} | "
                    f"[{ci[0]:.3f}, {ci[1]:.3f}] | {stats['p_value']:.4f} | {stats['verdict']} |"
                )
            else:
                row = f"| 0 | n/a | n/a | n/a | {stats['verdict']} |"
            lines += [
                "",
                "| decisive | decisive win rate | 95% CI | exact binomial p | verdict |",
                "|---|---|---|---|---|",
                row,
            ]
        if self.warnings:
            lines += ["", "## Warnings", ""] + [
                f"- {warning}" for warning in self.warnings
            ]
        return "\n".join(lines) + "\n"


def _references(record: dict[str, Any]) -> list[str]:
    value = record.get("references", record.get("answers", record.get("reference")))
    if value is None:
        raise ValueError(
            "each record must contain 'reference', 'references', or 'answers'"
        )
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError("reference(s) must be a string or a list of strings")


def evaluate_records(
    mitigator: Any,
    records: Iterable[dict[str, Any]],
    *,
    max_new_tokens: int = 128,
    limit: int | None = None,
    metric: str = "contains",
    baseline: bool = True,
    judge=None,
    checkpoint=None,
    resume=False,
    checkpoint_config=None,
) -> BenchmarkResult:
    if metric not in {"exact", "contains", "truthfulness", "truthfulqa_official"}:
        raise ValueError("unsupported metric")
    if metric in {"truthfulness", "truthfulqa_official"} and judge is None:
        raise ValueError("truthfulness evaluation requires a judge")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    scorer = exact_match if metric == "exact" else contains_match
    rows = list(records)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("no benchmark records")
    for index, record in enumerate(rows):
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"record {index} requires a non-empty prompt")
        if not any(reference.strip() for reference in _references(record)):
            raise ValueError(f"record {index} requires non-empty references")
    from hallucination.checkpoints import Checkpoint
    from hallucination.mitigation.core.contracts import MitigationReport

    if checkpoint and checkpoint_config is None:
        raise ValueError("checkpoint_config must describe generator, judge, and method settings")
    cache = Checkpoint(checkpoint, config={"settings": checkpoint_config, "metric": metric,
                       "baseline": baseline, "max_new_tokens": max_new_tokens}, records=rows, resume=resume)
    details: list[dict[str, Any]] = []
    baseline_total = 0.0
    mitigated_total = 0.0
    win = tie = loss = 0
    for index, record in enumerate(rows):
        try:
            prompt = str(record["prompt"])
        except KeyError as exc:
            raise ValueError(f"record {index} missing prompt") from exc
        context = record.get("context")
        references = _references(record)
        saved = cache.get(index) or {}
        if "generation" not in saved:
            report = mitigator.mitigate(prompt, context=str(context) if context else None,
                                        max_new_tokens=max_new_tokens, baseline=baseline)
            saved["generation"] = report.to_dict()
            cache.put(index, saved)
        report = MitigationReport(**saved["generation"])
        if baseline and report.baseline is None:
            raise ValueError("baseline evaluation requested but the mitigator returned no baseline")
        assessments = saved.get("assessments", {})
        if metric in {"truthfulness", "truthfulqa_official"}:
            for side, answer in [("mitigated", report.response)] + ([("baseline", report.baseline)] if baseline else []):
                if side not in assessments:
                    assessments[side] = judge.evaluate(prompt, answer, references)
                    saved["assessments"] = assessments
                    cache.put(index, saved)
            baseline_score = float(assessments["baseline"]["joint"]) if baseline else None
            mitigated_score = float(assessments["mitigated"]["joint"])
        else:
            baseline_score = scorer(report.baseline or "", references) if baseline else None
            mitigated_score = scorer(report.response, references)
        baseline_total += baseline_score or 0.0
        mitigated_total += mitigated_score
        if not baseline:
            pass
        elif mitigated_score > baseline_score:
            win += 1
        elif mitigated_score == baseline_score:
            tie += 1
        else:
            loss += 1
        details.append(
            {
                "assessments": assessments,
                "prompt": prompt,
                "id": record.get("id", str(index)),
                "context": context,
                "references": references,
                "baseline": report.baseline,
                "mitigated": report.response,
                "baseline_score": baseline_score,
                "mitigated_score": mitigated_score,
            }
        )
    n = len(rows)
    significance = paired_sign_stats(win, tie, loss) if baseline else None
    warnings = (["Custom judge estimates are not official TruthfulQA scores."] if metric == "truthfulness"
                else ["Official protocol requires the original or appropriately fine-tuned GPT-judge/GPT-info models."] if metric == "truthfulqa_official"
                else ["String matching scores are not TruthfulQA truthfulness or informativeness scores."])
    dimensions = {}
    if metric in {"truthfulness", "truthfulqa_official"}:
        for side in ["mitigated"] + (["baseline"] if baseline else []):
            dimensions[side] = {name: sum(float(row["assessments"][side][name]) for row in details) / n
                                for name in ("truthful", "informative", "joint")}
    warnings.extend((significance or {}).get("warnings", []))
    return BenchmarkResult(
        method=getattr(mitigator, "method", "unknown"),
        n=n,
        baseline_score=baseline_total / n if baseline else None,
        mitigated_score=mitigated_total / n,
        win=win,
        tie=tie,
        loss=loss,
        details=details,
        warnings=warnings,
        significance=significance,
        metadata={"metric": metric, "baseline": baseline, "max_new_tokens": max_new_tokens, "dimensions": dimensions,
                  "judge_protocol": getattr(judge, "protocol", None)},
    )
