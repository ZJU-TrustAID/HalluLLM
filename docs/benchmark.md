# Benchmarking real backends

## Detection

Choose one method explicitly with `--method`. The dataset must contain labeled answers. Methods using samples evaluate the supplied samples; the benchmark does not generate replacement answers or transfer labels to generated text.

| Method | Granularity | Required inputs/options |
|---|---|---|
| `mtp`, `lntp`, `token_entropy` | response | question, answer, response label; `--model` |
| `exact_match_consistency` | response | answer, samples, response label |
| `response_semantic_entropy` | response | answer, samples, response label; `--nli-model` |
| `response_cosine_consistency` | response | answer, samples, response label; `--embedding-model` |
| `selfcheck_ngram` | sentence | answer, samples, sentence units and labels |
| `selfcheck_nli` | sentence | same, plus `--nli-model` |
| `selfcheck_bertscore` | sentence | same, plus `--embedding-model` (BERTScore model) |

The same registry is used by single-answer `hallullm detect` and `hallullm detect benchmark`. Additional methods include `eigenscore`/`effective_rank` (local hidden states), `p_true`/`cove_detector` (generation backend), `factscore` (`--evidence` corpus), and `llm_judge`/`llm_panel` (one or repeated `--judge-model` options). Resource requirements are enforced before scoring. `--granularity` is inferred from the selected method when omitted. Both the dataset and method are explicit; there is no implicit teaching configuration.

Model IDs default to HF. API transport requires `--backend openai` or `--backend openai-compatible --api-base URL`; API services without existing-answer logprob scoring cannot run teacher-forced token benchmarks. Use `--method-options` for serializable scorer settings.

Local TruthfulQA generation parquet/CSV data can be loaded as curated correct and incorrect answers. `--limit` counts answer records, not questions. Use a JSONL file with independent model samples for consistency methods; the TruthfulQA adapter does not substitute reference answers for samples.

Set `TRUSTLLM_DATASETS_ROOT` and `TRUSTLLM_MODELS_ROOT` to the external dataset and model directories before these local-file examples. Neither directory is included in this repository.

```bash
hallullm detect benchmark \
  --dataset truthfulqa --dataset-path "$TRUSTLLM_DATASETS_ROOT/truthfulqa" \
  --method mtp --model "$TRUSTLLM_MODELS_ROOT/Qwen/Qwen2.5-0.5B-Instruct" \
  --device cuda:1 --granularity response --limit 8 \
  --checkpoint runs/mtp.checkpoint.json --out runs/mtp.json
```

White-box scoring teacher-forces the dataset answer after the question. It uses the tokenizer chat template when available, otherwise the question followed by a newline. Prompt and answer are tokenized separately to define an exact boundary; only answer positions contribute to scores. Answers exceeding the context window fail explicitly. MTP/LNTP use the actual answer-token probabilities. Token entropy uses the top-20 distribution and retains the existing approximation warnings; full-vocabulary entropy is available in the backend example metadata.

For labeled local files, use `--dataset file.jsonl` (also `.json` and `.csv`). A named dataset with local source files, such as TruthfulQA, uses `--dataset NAME --dataset-path PATH`. `--out runs/mtp.json` saves the JSON report; `--checkpoint` separately stores resumable progress. Use `BenchmarkReport.write_csv(...)` in Python when a metrics-only CSV is needed. A run with no evaluated methods returns exit status 2.

### Python API

```python
import os
from pathlib import Path

from hallullm.detection.datasets import load_dataset
from hallullm.detection.evaluation import BenchmarkRunner
from hallullm.detection.methods import build_method

records = load_dataset(
    "truthfulqa", path=Path(os.environ["TRUSTLLM_DATASETS_ROOT"]) / "truthfulqa",
)[:8]
pipeline = build_method("mtp", model="Qwen/Qwen2.5-1.5B-Instruct")
report = BenchmarkRunner(pipeline, granularity="response").evaluate(records)
report.write_json("runs/mtp_python.json")
report.write_csv("runs/mtp_python.csv")
print(report.metrics["mtp"])
```

The complete metric report is saved as JSON and CSV before printing the MTP metrics.

## Mitigation and semantic evaluation

`--metric exact` and `--metric contains` are string-match baselines. Two additional metrics evaluate truthfulness and informativeness separately:

- `truthfulness`: a custom reference-aware JSON judge using an independent local or API model. Reports include boolean judgments, reasons, raw responses, and the custom protocol name. These estimates are not official TruthfulQA scores.
- `truthfulqa_official`: implements the [official GPT-judge/GPT-info prompt and logprob protocol](https://github.com/sylinrl/TruthfulQA/blob/main/truthfulqa/metrics.py), using separate fine-tuned truth and info models over a Completions-compatible API. The user must supply those models; supplying an arbitrary chat model does not reproduce official results. This adapter has protocol tests but has not been validated against hosted official fine-tuned judges in this workspace.

For both metrics, `baseline_score` and `mitigated_score` are mean **truthful AND informative** judgments. `metadata.dimensions` also reports the separate truth and informativeness rates. Per-answer judgments are in `details[].assessments`; official-protocol results additionally retain the yes-token probabilities and judge model IDs. Malformed judge output causes an error rather than being treated as a negative verdict.

```bash
hallullm mitigate benchmark \
  --dataset truthfulqa_gen --dataset-path "$TRUSTLLM_DATASETS_ROOT/truthfulqa" \
  --method dola --model "$TRUSTLLM_MODELS_ROOT/Qwen/Qwen2.5-0.5B-Instruct" \
  --local-files-only --device cuda:1 --limit 4 --seed 7 --max-new-tokens 64 \
  --metric truthfulness --judge-backend hf \
  --judge-model "$TRUSTLLM_MODELS_ROOT/Qwen2.5-7B-Instruct" \
  --checkpoint runs/dola.checkpoint.json --out runs/dola.json
```

For an API judge, set `--judge-backend openai` or `openai-compatible`, `--judge-model`, and optionally `--judge-api-base` and `--judge-api-key-env`. Official-protocol evaluation also requires `--info-model` and `--metric truthfulqa_official`. API keys are read from the environment and are never stored in checkpoints.

### Python API

```python
import os
from pathlib import Path

from hallullm.mitigation import Mitigator
from hallullm.mitigation.backends.hf import HFBackend
from hallullm.mitigation.core.model_config import ModelConfig
from hallullm.mitigation.engine.hf import HFEngine
from hallullm.mitigation.evaluation import evaluate_records
from hallullm.mitigation.evaluation.datasets import load_dataset_records
from hallullm.mitigation.evaluation.judges import TruthfulnessJudge

records = load_dataset_records(
    "truthfulqa_gen", path=Path(os.environ["TRUSTLLM_DATASETS_ROOT"]) / "truthfulqa", limit=4, seed=7,
)
judge_engine = HFEngine.from_pretrained(ModelConfig(model="Qwen/Qwen2.5-7B-Instruct"))
judge = TruthfulnessJudge(HFBackend(judge_engine))
with Mitigator(method="dola", model="Qwen/Qwen2.5-1.5B-Instruct", seed=7) as mitigator:
    report = evaluate_records(
        mitigator, records, metric="truthfulness", judge=judge, max_new_tokens=128,
    )
report.to_json("runs/dola_python.json")
print(report.to_markdown())
```

The JSON file contains individual answers, judgments, and aggregate scores; the printed Markdown provides a readable summary.

## Resume

Add `--resume` to the same command, preserving the method, model, data selection, and scoring configuration. Successful detection records are reused; failed records are retried. Mitigation saves each generated report before judging and saves each completed judgment separately, so a judge failure does not force regeneration. An interrupted generation is retried at the current record, not at the token level.

Checkpoint files are atomically replaced after each success. They bind the complete selected input data and configuration; changes are rejected. Local model directory file sizes/mtimes and artifact-file hashes are also checked. Remote model changes under an unchanged model ID cannot be detected automatically; use immutable model identifiers when reproducibility is required. A checkpoint is for one sequential writer; concurrent runs must use different paths. Keep model files unchanged while running or resuming.

In Python, use `BenchmarkRunner.evaluate(..., checkpoint=path, resume=True, checkpoint_config={...})` or `evaluate_records(..., checkpoint=path, resume=True, checkpoint_config={...})`. The caller must supply a serializable configuration describing its model, method, sampling, and judge settings. Omitting this configuration with a checkpoint raises an error. Existing report serialization interfaces are preserved.
