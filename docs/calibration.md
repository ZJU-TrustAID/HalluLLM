# Detection score calibration

Calibration learns a decision threshold or a probability mapping from labeled validation data. It does not change the model's answer or establish factual correctness. Fit separately for the detection method, model, task, language, and score level used at inference time, and measure the result on independent held-out data.

## Prepare validation and evaluation data

Use JSONL with one score and one hallucination label per row. `label=true` (or 1) means hallucinated; false (or 0) means factual. For the default risk orientation, obtain the value from the selected method's `ScoreResult.risk`, not from `ScoreResult.score` or an aggregate across different methods.

Example schema (the numbers illustrate the format):

```json
{"id":"q1-a","risk":0.15,"label":false,"split":"validation"}
{"id":"q2-a","risk":0.85,"label":true,"split":"validation"}
```

Calibration needs finite scores in [0,1] and both label classes. Split questions or documents before collecting validation and test scores, so related answers do not leak across splits. The CLI rejects fitting rows marked `split="test"`, rejects using the same file for fitting and evaluation, and prevents output files from overwriting the inputs. It cannot establish that two different files contain independent samples; that remains the dataset owner's responsibility. Small samples are useful for checking the workflow, not for claiming reliable probabilities.

For confidence values (for example MTP's `score`), use a `confidence` field and `--score-kind confidence`. A legacy field named `score` is still accepted; it is interpreted according to `--score-kind` (default: risk) and emits a warning. Use `--score-field score --score-kind confidence` when explicitly reading confidence from that field. Named `risk` and `confidence` fields cannot be combined with the opposite orientation.

## CLI

Fit a probability mapping and then a decision threshold on the calibrated validation risks:

```bash
hallucination-detection calibrate \
  --scores validation_risks.jsonl --score-field risk \
  --score-name mtp --granularity response \
  --method isotonic --fit-threshold --threshold-objective f1 \
  --evaluation-scores heldout_risks.jsonl \
  --out runs/calibration/mtp.json \
  --evaluation-out runs/calibration/mtp-heldout.json
```

- `--method threshold` fits a threshold only; raw risk values are preserved.
- `platt`, `isotonic`, and `temperature` fit probability mappings. Add `--fit-threshold` to also tune the decision threshold; otherwise the application uses its default threshold.
- Threshold objectives are `f1`, `fbeta`, `balanced_accuracy`, and `cost`. Set `--beta`, `--false-positive-cost`, and `--false-negative-cost` as needed.
- `--evaluation-scores` is used only for evaluation. The output reports raw/calibrated ECE, MCE, Brier, NLL, reliability bins, and classification metrics with their decision thresholds. It may show worse held-out performance: calibration is not guaranteed to improve a new distribution.
- `--target correct` fits P(correct) internally and converts it back to P(hallucination) when applied. Input orientation is still controlled separately by `--score-kind`.

Apply the artifact to the same detection method:

```bash
hallucination-detection detect --method mtp \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What do blue whales eat?" \
  --calibrator runs/calibration/mtp.json \
  --format json --out detection.json
```

Only reuse an artifact trained on a matching model and scoring protocol. Teacher-forced curated answers and newly generated answers can have different score distributions. The artifact enforces method and score-level binding; model/task/language provenance may be stored in metadata but is not automatically enforced.

## Python API

```python
import json
from pathlib import Path

from hallucination.detection.calibration import CalibrationBundle

rows = [json.loads(line) for line in Path("validation_risks.jsonl").read_text().splitlines() if line.strip()]
bundle = CalibrationBundle.fit(
    [row["risk"] for row in rows], [row["label"] for row in rows],
    score_name="mtp", granularity="response", score_kind="risk",
    probability_method="isotonic", threshold_metric="f1",
    split="validation", metadata={"model": "Qwen/Qwen2.5-1.5B-Instruct"},
)
bundle.save("runs/calibration/mtp.json")
print(bundle.summary())
```

Pass the file as `Detector(..., calibration="runs/calibration/mtp.json")`, or use `benchmark --calibrator ...`. The direct probability calibrator fits P(label=1); `CalibrationBundle` additionally handles confidence/risk orientation and method binding. Use actual boolean or 0/1 labels in the Python API; CLI string labels are parsed separately.

Saving creates parent directories and atomically replaces the JSON file. Existing valid bundle/registry files and legacy single-calibrator files remain supported. Malformed fitted parameters, non-finite values, duplicate registry bindings, unfitted components, and artifacts marked as fitted on test data are rejected.

## Matching and decisions

A `CalibrationRegistry` selects exactly one bundle per score: a method-specific binding wins over `*`, then a specified score level wins over an unspecified level. Identical method/level bindings are rejected. Detection and benchmark use the same selection rule. An unmatched artifact cannot change the decision threshold. A supplied calibrator that matches no evaluated scores raises an error rather than silently claiming calibrated results.

Match the scorer's `level`, not just the evaluation unit: MTP and LNTP scores are response-level; `token_entropy` scores are token-level even when benchmark metrics are collected per answer. Benchmarks track the actual emitted level and use it for calibration matching.

Each calibrated method retains its raw score/risk and records calibrated values plus `calibration.decision_threshold` and `calibration.is_hallucinated` in detection reports. Sentence results are updated even when response scores are also present. The report's overall risk remains the mean of matched calibrated risks. If those methods share a threshold, the overall decision uses it; if they use different thresholds, it uses the caller's default threshold. This aggregate is a summary, not a separately learned joint probability. Assess individual methods through the benchmark metrics when comparing calibrated methods.

Threshold decisions use `risk >= threshold`. To represent the valid “predict no hallucinations” strategy when an observed risk equals 1, a fitted threshold can equal the next representable floating-point number above 1 (`1.0000000000000002`). This finite sentinel is preserved during save/load.

## Verification

Regression tests cover registry order independence, unrelated and conflicting thresholds, simultaneous sentence/response updates, threshold boundaries, malformed artifacts, confidence/risk equivalence, CLI save/load/application, score-level matching, and held-out reporting. A local smoke run used Qwen2.5-0.5B MTP scores on eight TruthfulQA questions: four questions (eight curated answers) for calibration, four different questions (eight answers) for evaluation. All four calibration methods completed. Artifacts are in the local, Git-ignored `runs/calibration_release/` directory; these small-sample results validate execution, not statistical calibration quality.
