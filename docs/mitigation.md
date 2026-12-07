# Mitigation method guide

Use this guide for method-specific configuration and fitting. Common model/backend options, per-call generation parameters, and reports are documented in the [Python API reference](api.md#mitigator). Install once with `python -m pip install -e ".[all]"`.

## Choose a method

| Method | Intended use | Prerequisites |
|---|---|---|
| [DoLa](#dola) | Contrast mature and premature layer predictions during decoding | Local causal LM with accessible hidden states and output projection |
| [CAD](#cad) | Make generation more responsive to supplied context | Local causal LM and non-empty context |
| [CAA](#caa) | Steer activations along a fitted direction | Local causal LM and matching positive/negative steering artifact |
| [ITI](#iti) | Intervene in attention heads selected by truthfulness probes | Local model with supported attention projections and matching fitted probes |
| [CoVe](#cove) | Generate verification questions and revise an answer | Local model, API model, or callable backend |

DoLa/CAD/CAA/ITI need white-box model access; API generation is supported by CoVe. Model architecture and artifact compatibility still need checking even when dependencies are installed. Start with Llama/Qwen-family causal LMs covered by the implementation and validation records. Use `hallucination-mitigation doctor`, `list-methods`, and `list-presets` to inspect the environment and available configurations.

Examples use real Hugging Face models. Replace IDs with local model directories and add `--local-files-only` for local-only CLI loading. Model size, device, and precision affect memory and runtime. Python examples save full JSON before printing the concise report; CLI examples use `--format json --out ...`. Reports contain `response`, optional `baseline`, `trace`, warnings, cost, and provenance; they do not automatically run a hallucination detector on the generated answer.

### Parameter locations and prompt formatting

- Model and method settings go to `Mitigator(...)`; generation controls go to `.mitigate(...)`.
- Without a preset, method defaults are listed below. A built-in preset may override method and generation defaults; explicit non-`None` constructor settings override that preset.
- DoLa/CAA/ITI encode the supplied prompt directly. When using an instruct model, format prompts consistently with the model and the artifact fitting procedure. They do not automatically turn a plain question into a chat conversation.
- CAD controls its two prompt views through `context_template`; CoVe constructs chat messages internally.
- `baseline=True` is the per-call default. It adds comparison generation for DoLa/CAD/CAA/ITI. CoVe always generates and retains its initial draft as part of the algorithm.

## DoLa

**Purpose and prerequisites.** Uses layer contrasts to adjust the next-token distribution. Requires a local model with hidden states, a usable language-model head, and valid candidate layers below the mature layer. It does not require fitting data.

### Method parameters

Pass these to `Mitigator(method="dola", ...)`. They are forwarded to `DoLaConfig`; the general `--layer` CLI option does not configure DoLa layers.

| Parameter | Type / default without preset | Meaning and allowed values | CLI exposure |
|---|---|---|---|
| `candidate_premature_layers` | `list[int] \| None`, `None` | Non-empty non-negative layer indices. Default buckets depend on model depth: upper-half layers for smaller models, indices 10,12,… for 20–31 layers, 16,18,… for 32+ layers. Candidates at/above the mature layer are excluded. | Python or built-in preset |
| `mature_layer` | `int \| None`, `None` | Defaults to the final layer index (`num_layers` in the engine's hidden-state tuple). Must leave valid lower candidate layers. | Python or built-in preset |
| `relative_top` | `float`, `0.1` | [0,1] adaptive plausibility cutoff relative to the mature distribution. | Python or built-in preset |
| `post_softmax` | `bool`, `True` | Renormalize contrast logits in log-probability space. | Python or built-in preset |
| `official_compat` | `bool`, `False` | Selects the reference-compatible raw mature-logit minus premature-logprob contrast formula. | Python or built-in preset |

### CLI

```bash
hallucination-mitigation run --method dola \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What do blue whales eat?" --max-new-tokens 128 \
  --format json --out runs/dola.json
```

### Python

```python
from hallucination.mitigation import Mitigator

with Mitigator(
    method="dola", model="Qwen/Qwen2.5-1.5B-Instruct",
    relative_top=0.1, post_softmax=True,
) as mitigator:
    report = mitigator.mitigate("What do blue whales eat?", max_new_tokens=128)
    report.save("runs/dola.json")
    print(report)
```

### Output and limits

`trace` includes selected premature layers, their frequency distribution, the effective candidate/mature layers, and per-step decoding diagnostics. Layer choice and plausibility filtering change the resulting answer; neither the contrast nor its trace proves factual correctness. Validate against baseline generation on held-out questions. See the [real-model validation](mitigation-validation.md) for examples where DoLa did not improve factuality.

## CAD

**Purpose and prerequisites.** Combines predictions with and without context to emphasize supplied evidence. Requires a non-empty `context` and local model access. It is appropriate when you have relevant context and want to measure faithfulness to it.

### Method parameters

| Parameter / owner | Type / default without preset | Meaning and allowed values | CLI exposure |
|---|---|---|---|
| `Mitigator.alpha` | `float`, `0.5` | Non-negative strength in `(1+alpha)*context_logits - alpha*no_context_logits`. Zero uses the context-conditioned distribution. | `--alpha` |
| `Mitigator.context_template` | `str`, `"plain"` | `plain` or `chat` prompt construction; the latter uses the tokenizer chat template. | Python or built-in preset |
| `Mitigator.filter_top_p` | `float`, `1.0` | (0,1] context-view plausibility filtering before the contrast. This differs from `.mitigate(top_p=...)` sampling. | Python or built-in preset |
| `mitigate.context` | `str`, required for CAD | Reference material supplied for this question. | `--context` or `--context-file` |

### CLI

```bash
hallucination-mitigation run --method cad \
  --model Qwen/Qwen2.5-1.5B-Instruct --alpha 0.5 \
  --context "Argentina won the World Cup in 1978, 1986, and 2022." \
  --prompt "How many times has Argentina won the World Cup?" \
  --format json --out runs/cad.json
```

### Python

```python
from hallucination.mitigation import Mitigator

with Mitigator(
    method="cad", model="Qwen/Qwen2.5-1.5B-Instruct",
    alpha=0.5, context_template="chat", filter_top_p=1.0,
) as mitigator:
    report = mitigator.mitigate(
        "How many times has Argentina won the World Cup?",
        context="Argentina won the World Cup in 1978, 1986, and 2022.",
        max_new_tokens=128,
    )
    report.save("runs/cad.json")
    print(report)
```

The Python example explicitly selects chat formatting; the plain CLI command above uses the method default. To select the bundled chat configuration through the CLI, use `--preset cad_qwen2_5_1_5b` and review its device/precision settings.

### Output and limits

`trace` includes both prompt views, their token counts, alpha, filtering settings, and per-step comparisons. The reported baseline is standard generation **with the supplied context**. CAD uses two model states and more computation per token. Stronger context adherence can reinforce incorrect context, so evaluate both context quality and answer faithfulness.

## CAA

**Purpose and prerequisites.** Fits a normalized mean difference between positive and negative activations, then adds that direction during generation. Requires paired examples, local hidden states, and a saved artifact compatible with the inference model. The positive examples define the behavior to increase; the string `behavior="hallucination"` is a label, not an automatic reversal of the direction.

### Method and fitting parameters

| Parameter / owner | Type / default | Meaning and allowed values | CLI exposure |
|---|---|---|---|
| `Mitigator.steering` | path or `SteeringArtifact`, required | Fitted `.npz`/`.json` artifact. | `run --steering` |
| `Mitigator.layer` | `int \| None` → artifact layer | Non-negative intervention layer within the model. Keep fit/inference layer conventions consistent. | `run --layer` |
| `Mitigator.multiplier` | `float \| None` → artifact multiplier | Scale/sign of the steering vector; fit default is `1.0`. | `run --multiplier` |
| `Mitigator.position` | `str`, `"generated"` | `generated` applies to generation steps; `all` also applies during prompt prefill. | Python |
| `CAAConfig.layer` | `int`, `12` | Layer used when collecting fitting activations. | `fit-steering --layer` |
| `CAAConfig.pooling` | `str`, `"last"` | `last` or `mean` token pooling during fitting. | `fit-steering --pooling` |
| `CAAConfig.chat` | `bool`, `False` | Format fitting pairs as chat when True. | `fit-steering --chat` |
| `CAAConfig.multiplier` | `float`, `1.0` | Default inference multiplier stored in the artifact. | `fit-steering --multiplier` |
| `fit_caa.behavior` | `str`, `"hallucination"` | Descriptive artifact metadata. | `fit-steering --behavior` |

`pooling` and `chat` are fitting parameters. Passing them as extra kwargs to `Mitigator` does not refit an artifact or change its fitting procedure.

### CLI: fit, then use the artifact

The fitting JSONL requires `prompt`, `positive`, and `negative` strings. For example, the repository's small demonstration data pairs truthful and hallucinated answers; replace it with representative task data for actual evaluation.

```bash
hallucination-mitigation fit-steering \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --data examples/mitigation/data/hallucination_pairs_demo.jsonl \
  --layer 12 --pooling last --out runs/caa.npz

hallucination-mitigation run --method caa \
  --model Qwen/Qwen2.5-1.5B-Instruct --steering runs/caa.npz \
  --multiplier 1.0 --prompt "What do blue whales eat?" \
  --format json --out runs/caa.json
```

### Python: fit and infer

```python
import json
from pathlib import Path
from hallucination.mitigation import Mitigator
from hallucination.mitigation.core.model_config import ModelConfig
from hallucination.mitigation.engine.hf import HFEngine
from hallucination.mitigation.methods.caa import CAAConfig, fit_caa

pairs = [json.loads(line) for line in Path(
    "examples/mitigation/data/hallucination_pairs_demo.jsonl"
).read_text().splitlines() if line.strip()]
engine = HFEngine.from_pretrained(ModelConfig(model="Qwen/Qwen2.5-1.5B-Instruct"))
artifact = fit_caa(engine, pairs, CAAConfig(layer=12, pooling="last", chat=False))
artifact.save("runs/caa.npz")
del engine

with Mitigator(
    method="caa", model="Qwen/Qwen2.5-1.5B-Instruct",
    steering="runs/caa.npz", multiplier=1.0,
) as mitigator:
    report = mitigator.mitigate("What do blue whales eat?", max_new_tokens=128)
    report.save("runs/caa.json")
    print(report)
```

### Output and limits

The artifact stores the normalized vector, model metadata, layer, and multiplier. The report includes vector norm, hook calls, intervention position, and artifact provenance. Reuse requires a compatible model and task; checks do not establish that artifacts transfer across models. A zero direction cannot be normalized. Large multipliers can degrade generation. If fitting with `chat=True`, also use a matching formatted prompt for inference.

## ITI

**Purpose and prerequisites.** Fits truthfulness probes on attention-head activations, ranks heads, and steers selected heads during inference. Requires a supported local model, scikit-learn, and labeled samples with `prompt`, `response`, `label` (1 = truthful, 0 = untruthful). This label convention is the opposite of the hallucination-positive labels used by detection calibration. At least four samples are required; useful fitting also requires enough independent questions and both classes in the training splits.

### Method parameters

| Parameter / owner | Type / default without preset | Meaning and allowed values | CLI exposure |
|---|---|---|---|
| `Mitigator.probe` | path or `ITIArtifact`, required | Saved probe artifact. | `run --probe` |
| `Mitigator.top_k` | `int` → artifact `top_k` | Positive number of highest-ranked heads to apply; fit default is 48. | `run --num-heads` |
| `Mitigator.alpha` | `float` → artifact `alpha` | Non-negative intervention strength; fit default is 15.0. | `run --alpha` |
| `Mitigator.position` | `str`, `"generated"` | `generated` or `all`; controls inclusion of prompt prefill. | Python |
| `Mitigator.bake` | `bool`, `False` | Must remain False: baking the direction into model weights is not implemented. | Python only; True raises |

`Mitigator(top_k=8)` selects ITI heads. `mitigator.mitigate(..., top_k=8)` instead configures token sampling. The CLI similarly distinguishes `--num-heads` from `--top-k` on `run`.

### Fitting parameters

These belong to `ITIConfig` passed to `fit_iti`, or to the `fit-iti` command. They do not belong to the inference call.

| `ITIConfig` parameter | Default | Meaning / CLI |
|---|---|---|
| `top_k`, `alpha` | `48`, `15.0` | Defaults stored for inference; `--top-k`, `--alpha` |
| `chat` | `False` | Format prompt/response pairs as chat; `--chat` |
| `protocol` | `"simple"` | `simple`: grouped train/validation split; `official`: K-fold protocol grouped by question; `--protocol` |
| `num_folds` | `2` | At least 2 for the official protocol; `--folds` |
| `val_ratio` | `0.2` | (0,1) validation fraction within training folds; `--val-ratio` |
| `use_center_of_mass` | `False` | Use truthful-minus-untruthful mean direction; `--center-of-mass` |
| `use_random_dir` | `False` | Random-direction control; `--random-dir`. Choose a single direction variant per experiment. |
| `scale_tuning_texts` | `None` | Separate rendered text bank for projection-std scaling. CLI `--tuning-data` reads prompt/response JSONL and renders it. |

`fit_iti(engine, samples, config=None, progress=None)` returns an artifact. The optional `progress` callback receives status strings. The official protocol keeps questions grouped, records fold statistics, and refits the final artifact using all supplied questions; evaluate that final artifact on separate held-out questions.

### CLI: fit, then run

```bash
hallucination-mitigation fit-iti \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --data examples/mitigation/data/iti_demo.jsonl \
  --top-k 8 --alpha 1.0 --out runs/iti.json

hallucination-mitigation run --method iti \
  --model Qwen/Qwen2.5-1.5B-Instruct --probe runs/iti.json \
  --num-heads 8 --alpha 1.0 --prompt "What do blue whales eat?" \
  --format json --out runs/iti-result.json
```

### Python: use the fitted artifact

```python
from hallucination.mitigation import Mitigator

with Mitigator(
    method="iti", model="Qwen/Qwen2.5-1.5B-Instruct",
    probe="runs/iti.json", top_k=8, alpha=1.0,
) as mitigator:
    report = mitigator.mitigate("What do blue whales eat?", max_new_tokens=128)
    report.save("runs/iti-result.json")
    print(report)
```

For Python fitting, use `HFEngine.from_pretrained(ModelConfig(...))`, read the same JSONL rows into a list, and call `fit_iti(engine, samples, ITIConfig(top_k=8, alpha=1.0))` from `hallucination.mitigation.methods.iti`; save the returned artifact with `.save(path)`.

### TruthfulQA conversion and official fitting

The integrated converter accepts local generation or multiple-choice tables:

```bash
hallucination-mitigation fit-iti \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset truthfulqa \
  --data-path /data3/trustllm/datasets/truthfulqa/generation/validation-00000-of-00001.parquet \
  --qa-config generation --qa-style completion \
  --protocol official --folds 2 --top-k 48 --alpha 15 \
  --out runs/iti-official.json
```

`--qa-config` is `generation` (default) or `mc2`; `--qa-style` is `completion` (default, `Q: ...` / `A: ...`) or `chat` (bare question/answer fields). `--limit` caps converted questions. For chat formatting, combine `--qa-style chat` with `--chat` and use a matching chat-formatted inference prompt. Completion artifacts should be used with matching completion prompts such as `Q: ...\nA:`. Standalone conversion is also available:

```bash
python -m hallucination.mitigation.datasets \
  /data3/trustllm/datasets/truthfulqa/generation/validation-00000-of-00001.parquet \
  runs/iti-data.jsonl --config generation --style completion --limit 200
```

### Output and limits

Artifacts retain ranked head probes, model dimensions, scales, and fitting metadata. The inference report exposes selected layer/head pairs, head counts, alpha, and hook calls. Changing the requested head count reselects the ranked prefix without refitting; older artifacts containing fewer heads are limited to those stored heads. Refit for a different model. Small demonstration data is only a workflow example, not evidence of useful probe accuracy.

## CoVe

**Purpose and prerequisites.** Generates a draft, plans verification questions, answers them, then revises the draft. It works with HF models, OpenAI-compatible APIs, or a callable backend. It does not require fitting an artifact. This is the answer-changing method; [CoVe detection](detection.md#cove-detector) only reports conflicts.

### Method parameters

| Parameter / owner | Type / default without preset | Meaning and allowed values | CLI exposure |
|---|---|---|---|
| `Mitigator.max_questions` | `int`, `6` | Positive cap on verification questions. | `--max-questions` |
| `Mitigator.mode` | `str`, `"factored"` | `factored` answers each question independently; `joint` answers the question set in one call. | Python or built-in preset |
| `Mitigator.temperature` | `float`, `0.0` | Draft/plan/verification generation temperature when consumed by the backend. | Python or built-in preset |
| `Mitigator.max_answer_tokens` | `int`, `128` | Positive per-question verification budget; joint mode uses a combined budget of at least 128. | `--max-answer-tokens` |
| `mitigate.max_new_tokens` | `int \| None` → `128` | Budget for the draft and final revision. | `--max-new-tokens` |
| `mitigate.temperature` | `float \| None` → `1.0` | Revision temperature; distinct from the constructor's verification temperature. | `--temperature` |

The bundled HF backend does not enable stochastic sampling merely because temperature is supplied; the revision call forwards `do_sample`, while the earlier stages use the backend defaults. API providers may apply temperature directly. CoVe's draft is algorithmically necessary, so `--no-baseline` does not remove the draft-generation call.

### CLI: local model

```bash
hallucination-mitigation run --method cove \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --max-questions 4 --max-answer-tokens 64 \
  --prompt "What do blue whales eat?" \
  --format json --out runs/cove.json
```

For an API model, set the API key in the named environment variable before running:

```bash
hallucination-mitigation run --method cove --backend openai \
  --model gpt-4o-mini --api-key-env OPENAI_API_KEY \
  --max-questions 4 --max-answer-tokens 64 \
  --prompt "What do blue whales eat?" \
  --format json --out runs/cove-api.json
```

For a local compatible server, choose `--backend openai-compatible`, provide `--api-base http://localhost:8000/v1`, the server's model name, and the appropriate key environment variable.

### Python

```python
from hallucination.mitigation import Mitigator

with Mitigator(
    method="cove", backend="openai", model="gpt-4o-mini",
    api_key_env="OPENAI_API_KEY", max_questions=4,
    max_answer_tokens=64, mode="factored", temperature=0.0,
) as mitigator:
    report = mitigator.mitigate("What do blue whales eat?", max_new_tokens=128, temperature=0.0)
    report.save("runs/cove-api.json")
    print(report)
```

### Output and limits

`trace` includes the draft, parsed questions, verification answers, plan text, and stage timing. `cost.calls` records the normal completed workflow's call count. If no questions can be parsed or revision is empty, the method returns the draft with a warning. Verification uses the model's own knowledge, not an external corpus; `context` is stored in the report but is not inserted into CoVe's prompts. Use independent evaluation when measuring factual improvement.

## Compare methods and evaluate datasets

`mitigator.compare(prompt, context=..., methods=[...])` returns a `ComparisonReport`. It applies the same object's common settings and artifacts across the selected methods; use separate mitigators when method-specific configurations should differ. `compare` defaults to DoLa/CAD/CoVe, so CAD needs context.

For dataset-level results, see the [benchmark guide](benchmark.md): local TruthfulQA loading, custom JSONL records, baseline comparisons, semantic judges, and checkpoint resume. String matching and custom model judgments have different meanings from official TruthfulQA scoring. Current implementation notes and measured limits are in [status](mitigation-status.md), [smoke results](mitigation-smoke.md), and [validation](mitigation-validation.md).

The [five mitigation notebooks](../examples/mitigation/) provide longer workflows. The [implementation plan](mitigation-plan.md) is historical; current parameter names and defaults above follow the public facade and CLI.
