from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from hallullm.detection.api.detect import Detector
from hallullm.detection.calibration import CalibrationBundle
from hallullm.detection.datasets import list_datasets, load_dataset
from hallullm.detection.evaluation import BenchmarkRunner
from hallullm.detection.methods import METHODS


def add_commands(subparsers, *, detect="detect", calibrate="calibrate",
                 methods="detection-methods", datasets="list-datasets") -> None:
    detect = subparsers.add_parser(detect, help="run detection for one prompt, or for a response plus samples")
    detect.add_argument("--prompt")
    detect.add_argument("--response", help="response to score; requires --samples unless --prompt is given")
    detect.add_argument("--samples", help="JSON list of sampled answers, or @path/to/samples.json, for response-only runs")
    detect.add_argument("--num-samples", type=int, default=5)
    detect.add_argument("--threshold", type=float, default=0.5)
    detect.add_argument("--calibrator", help="calibration bundle/registry JSON to apply")
    _method_arguments(detect, required=False)
    detect.add_argument("--out")
    detect.add_argument("--format", choices=["markdown", "json"], help="defaults to JSON for a .json output path, otherwise Markdown")
    detect.set_defaults(func=_detect)

    operations = detect.add_subparsers(dest="detect_operation")
    benchmark = operations.add_parser("benchmark", help="run a benchmark on a registered dataset")
    benchmark.add_argument("--dataset", required=True, help="registered dataset name or local JSON/JSONL/CSV file")
    benchmark.add_argument("--dataset-path", help="local source path for a registered dataset")
    _method_arguments(benchmark)
    benchmark.add_argument("--checkpoint")
    benchmark.add_argument("--resume", action="store_true")
    benchmark.add_argument("--limit", type=int)
    benchmark.add_argument("--num-samples", type=int, default=5)
    benchmark.add_argument("--granularity", choices=["sentence", "response"])
    benchmark.add_argument("--calibrator", help="calibration bundle/registry JSON with per-method entries")
    benchmark.add_argument("--out", help="JSON report file path")
    benchmark.set_defaults(func=_benchmark)

    calibrate = subparsers.add_parser(calibrate, help="fit a threshold or probability calibration bundle")
    calibrate.add_argument("--scores", required=True, help="validation JSONL with risk and label; label=True means hallucination")
    calibrate.add_argument("--method", choices=["threshold", "platt", "isotonic", "temperature"], default="threshold")
    calibrate.add_argument("--score-kind", choices=["risk", "confidence"], default="risk")
    calibrate.add_argument("--score-field", choices=["risk", "confidence", "score"])
    calibrate.add_argument("--fit-threshold", action="store_true", help="also fit a threshold after probability calibration")
    calibrate.add_argument("--beta", type=float, default=1.0)
    calibrate.add_argument("--false-positive-cost", type=float, default=1.0)
    calibrate.add_argument("--false-negative-cost", type=float, default=1.0)
    calibrate.add_argument("--evaluation-scores", help="separate held-out JSONL; never used for fitting")
    calibrate.add_argument("--evaluation-out", help="write held-out calibration metrics as JSON")
    calibrate.add_argument("--target", choices=["hallucination", "correct"], default="hallucination")
    calibrate.add_argument("--score-name", default="*", help="method name this bundle applies to; default '*' applies to all")
    calibrate.add_argument("--granularity", choices=["response", "sentence", "claim", "token"])
    calibrate.add_argument("--threshold-objective", choices=["f1", "fbeta", "balanced_accuracy", "cost"], default="f1")
    calibrate.add_argument("--out", required=True)
    calibrate.set_defaults(func=_calibrate)

    methods = subparsers.add_parser(methods, help="list implemented detection methods")
    methods.set_defaults(func=_list_methods)

    datasets = subparsers.add_parser(datasets, help="list registered datasets")
    datasets.set_defaults(func=_list_datasets)


def _method_arguments(parser, *, required=True):
    parser.add_argument("--method", choices=METHODS, required=required,
                        help=None if required else "required for a single detection")
    parser.add_argument("--model")
    parser.add_argument("--backend", choices=["hf", "openai", "openai-compatible"], default="hf")
    parser.add_argument("--api-base")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--device")
    parser.add_argument("--nli-model")
    parser.add_argument("--embedding-model")
    parser.add_argument("--judge-model", action="append", help="repeat for a judge panel")
    parser.add_argument("--judge-backend", choices=["hf", "openai", "openai-compatible"], default="hf")
    parser.add_argument("--evidence", help="JSONL Evidence records for factscore")
    parser.add_argument("--method-options", default="{}", help="JSON object of scorer constructor options")


def _configured_detector(args, **kwargs):
    from hallullm.detection.backends.factory import create_backend
    from hallullm.detection.core.results import Evidence
    from hallullm.detection.judges import LLMJudgeScorer
    options = json.loads(args.method_options)
    if not isinstance(options, dict):
        raise ValueError("method-options must be a JSON object")
    judge = None
    if args.judge_model:
        judges = [create_backend(model, args.judge_backend, device=args.device,
                                 api_base=args.api_base, api_key_env=args.api_key_env) for model in args.judge_model]
        if args.method == "llm_panel":
            judge = [LLMJudgeScorer(item) for item in judges]
        elif len(judges) == 1:
            judge = judges[0]
        else:
            raise ValueError("multiple judge models require llm_panel")
    evidence = None
    if args.evidence:
        evidence = [Evidence(**json.loads(line)) for line in Path(args.evidence).read_text().splitlines() if line.strip()]
    kwargs.setdefault("num_samples", args.num_samples)
    return Detector(args.method, args.model, backend=args.backend, device=args.device,
                    api_base=args.api_base, api_key_env=args.api_key_env,
                    nli_model=args.nli_model, embedding_model=args.embedding_model,
                    judge=judge, evidence=evidence, method_options=options, **kwargs)


def _detect(args: argparse.Namespace) -> int:
    if args.method is None:
        raise ValueError("--method is required for hallullm detect")
    detector = _configured_detector(args, num_samples=args.num_samples, threshold=args.threshold,
                                    calibration=args.calibrator)
    samples = _read_samples(args.samples)
    report = detector.detect(args.prompt, response=args.response, samples=samples)
    output_format = args.format or ("json" if args.out and Path(args.out).suffix.lower() == ".json" else "markdown")
    if output_format == "json":
        payload = report.to_json(args.out)
        if args.out is None:
            print(payload)
    else:
        text = report.to_markdown()
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            print(text)
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from hallullm.checkpoints import cli_config
    expected = "sentence" if args.method.startswith("selfcheck_") else "response"
    if args.granularity is not None and args.granularity != expected:
        raise ValueError(f"{args.method} requires --granularity {expected}")
    args.granularity = expected
    dataset_name = args.dataset
    dataset_path = args.dataset_path
    local_format = Path(dataset_name).suffix.lower().lstrip(".")
    if local_format in {"json", "jsonl", "csv"}:
        if dataset_path:
            raise ValueError("--dataset-path is only used with a registered dataset name")
        dataset_path = dataset_name
        dataset_name = local_format
    output = None
    if args.out:
        requested = Path(args.out)
        if requested.suffix.lower() not in {"", ".json"}:
            raise ValueError("detection benchmark --out must be a JSON file path")
        output = requested if requested.suffix else requested.with_suffix(".json")
        if dataset_path and Path(dataset_path).resolve() == output.resolve():
            raise ValueError("--out must not overwrite the dataset")
        if args.checkpoint and Path(args.checkpoint).resolve() == output.resolve():
            raise ValueError("--out must not overwrite the checkpoint")
    pipeline = _configured_detector(args).as_pipeline()
    dataset = load_dataset(dataset_name, path=dataset_path)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("limit must be positive")
        dataset = dataset[:args.limit]
    runner = BenchmarkRunner(
        pipeline,
        granularity=args.granularity,
        calibration=args.calibrator,
    )
    report = runner.evaluate(dataset, checkpoint=args.checkpoint, resume=args.resume, checkpoint_config=cli_config(args))
    report.metadata.update({"dataset": dataset_name, "dataset_path": dataset_path,
                            "method": args.method,
                            "model": args.model, "nli_model": args.nli_model, "embedding_model": args.embedding_model})
    if output is not None:
        report.write_json(output)
    print(json.dumps(report.metadata, ensure_ascii=False, indent=2))
    for method, metrics in report.metrics.items():
        print(f"{method}: risk metrics={ {key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()} }")
    if not report.metrics:
        print(f"error: no methods were evaluated; failures={report.failures}", file=sys.stderr)
        return 2
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    from hallullm.detection.calibration import CalibrationReport
    if args.score_field in {"risk", "confidence"} and args.score_field != args.score_kind:
        raise ValueError("score-field and score-kind disagree")
    if args.evaluation_out and not args.evaluation_scores:
        raise ValueError("--evaluation-out requires --evaluation-scores")
    if args.evaluation_scores and Path(args.scores).resolve() == Path(args.evaluation_scores).resolve():
        raise ValueError("evaluation data must be separate from calibration data")
    inputs = {Path(path).resolve() for path in (args.scores, args.evaluation_scores) if path}
    outputs = [Path(path).resolve() for path in (args.out, args.evaluation_out) if path]
    if any(path in inputs for path in outputs) or len(set(outputs)) != len(outputs):
        raise ValueError("output paths must be distinct and must not overwrite input data")
    if args.score_name == "*":
        print("warning: --score-name '*' applies across methods; specify a method name for normal use", file=sys.stderr)
    scores, labels = _read_scores(Path(args.scores), score_field=args.score_field, score_kind=args.score_kind, fitting=True)
    bundle = CalibrationBundle.fit(
        scores, labels, score_name=args.score_name, granularity=args.granularity,
        score_kind=args.score_kind,
        probability_method=None if args.method == "threshold" else args.method,
        threshold_metric=args.threshold_objective if args.method == "threshold" or args.fit_threshold else None,
        target=args.target, split="validation", beta=args.beta,
        false_positive_cost=args.false_positive_cost, false_negative_cost=args.false_negative_cost,
    )
    evaluation = None
    if args.evaluation_scores:
        test_scores, test_labels = _read_scores(Path(args.evaluation_scores), score_field=args.score_field, score_kind=args.score_kind)
        risks = test_scores if args.score_kind == "risk" else [1 - value for value in test_scores]
        evaluation = CalibrationReport(risks, test_labels,
                                       calibrated_scores=[bundle.calibrate_risk(v) for v in risks], method=args.method)
    bundle.save(args.out)
    print(json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2))
    if evaluation is not None:
        from hallullm.detection.calibration.validation import write_json
        from hallullm.detection.evaluation.metrics import binary_risk_metrics

        decision_metrics = {
            "raw": binary_risk_metrics(risks, test_labels, threshold=0.5),
            "calibrated": binary_risk_metrics(evaluation.calibrated_scores, test_labels, threshold=bundle.decision_threshold),
            "raw_threshold": 0.5,
            "calibrated_threshold": bundle.decision_threshold,
        }
        if args.evaluation_out:
            write_json(args.evaluation_out, {**evaluation.to_dict(), "decision_metrics": decision_metrics})
        print(evaluation.to_markdown())
        print(json.dumps({"decision_metrics": decision_metrics}, ensure_ascii=False, indent=2))
    return 0


def _read_samples(value: str | None) -> list[str] | None:
    """Parse ``--samples`` from inline JSON or an ``@path`` file.

    The file form avoids shell quoting problems with inline JSON on Windows.
    """

    if value is None:
        return None
    if value.startswith("@"):
        payload = json.loads(Path(value[1:]).read_text(encoding="utf-8-sig"))
    else:
        payload = json.loads(value)
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise ValueError("--samples must be a JSON list of strings")
    return payload


def _read_scores(path: Path, *, score_field: str | None = None, score_kind: str = "risk", fitting: bool = False) -> tuple[list[float], list[bool]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    scores: list[float] = []
    labels: list[bool] = []
    legacy_warning_shown = False
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "label" not in row:
            raise ValueError(f"line {line_number}: expected an object with a label")
        if str(row.get("split", "validation")).strip().lower() == "test" and fitting:
            raise ValueError("test split cannot be used for fitting")
        field = score_field or (score_kind if score_kind in row else "score")
        if field not in row:
            raise ValueError(f"line {line_number}: missing {field!r}")
        if score_field is None and field == "score" and not legacy_warning_shown:
            print(f"warning: legacy 'score' field interpreted as {score_kind}; use --score-kind to set orientation", file=sys.stderr)
            legacy_warning_shown = True
        try:
            value = float(row[field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {line_number}: {field} must be a number") from exc
        if not 0 <= value <= 1:
            raise ValueError(f"line {line_number}: {field} must be finite and in [0, 1]")
        scores.append(value)
        labels.append(_parse_label(row["label"], line_number=line_number))
    if not scores:
        raise ValueError("scores file contains no records")
    return scores, labels


def _parse_label(value: Any, *, line_number: int) -> bool:
    """Parse labels without Python's truthiness trap (``bool("false") is True``)."""

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "hallucinated"}:
            return True
        if normalized in {"false", "0", "no", "supported", "factual"}:
            return False
    raise ValueError(
        f"line {line_number}: label must be a boolean or one of 0/1, 'true'/'false', "
        f"'supported'/'hallucinated'; got {value!r}"
    )


def _list_methods(args: argparse.Namespace) -> int:
    for method in METHODS:
        print(method)
    return 0


def _list_datasets(args: argparse.Namespace) -> int:
    for info in list_datasets():
        print(f"{info.name}\t{'remote' if info.remote else 'offline'}\t{info.description}")
    return 0


