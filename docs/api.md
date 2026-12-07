# Python API reference

This reference describes the public Python interfaces in the current repository. Start with the [README](../README.en.md), then use the [detection methods](detection.md) or [mitigation methods](mitigation.md) guide for method-specific settings. Install runtime and test dependencies with `python -m pip install -e ".[all]"`.

## Where to pass parameters

| Call | Parameters belong here |
|---|---|
| `Detector(...)` | Method, model transport, sample count, auxiliary resources, threshold, calibration |
| `detector.detect(...)` | Question or existing answer/samples, optional units, generation options |
| `Mitigator(...)` | Method, model/backend, artifacts, method-specific settings |
| `mitigator.mitigate(...)` | Question, context, generation settings, baseline switch |
| Scorer constructors | Parameters specific to an individual detection algorithm |

Constructor settings are reused between calls. Generation settings are passed to each call. Python keyword names and CLI options are not interchangeable; the method guides identify the options exposed by the CLI.

## Detector

```python
from hallucination.detection import Detector

detector = Detector(
    method="mtp",
    model="Qwen/Qwen2.5-1.5B-Instruct", device="cuda:0",
)
report = detector.detect("What do blue whales eat?", max_new_tokens=64)
report.save("runs/detection.json")
print(report)
```

### Constructor parameters

`Detector(method, model=None, *, ...)` selects one method. A model ID or local directory uses the HF backend by default. API services require explicit transport configuration; no provider is guessed from the model's spelling. There is no detection `preset` parameter.

| Parameter | Type / default | Meaning |
|---|---|---|
| `method` | `str`, required | Exact method ID from `hallucination-detection list-methods`; chooses the required evidence and scorer. |
| `model` | `str`, optional | HF ID/local directory, or API model name. Required when input generation/scoring needs a model and no backend object is supplied. |
| `backend` | name or object, `"hf"` | `hf`, `openai`, `openai-compatible`, or injected backend. API token methods require actual logprob support. |
| `api_base`, `api_key_env` | `None`, `"OPENAI_API_KEY"` | API URL and credential environment variable. Compatible services require a URL. |
| `device` | `str` or `None` | Explicit local device, e.g. `cuda:0`; `None` leaves backend placement unchanged. |
| `num_samples` | `int`, `5` | Independent response samples; hidden-state methods require at least 2. |
| `threshold` | `float`, `0.5` | Risk decision boundary in [0,1]. |
| `nli`, `embedding` | backend objects, `None` | Explicit auxiliary backends. |
| `nli_model`, `embedding_model` | model IDs/paths, `None` | Defaults are selected only for methods needing them. Missing auxiliary model capabilities fail rather than substituting a method. |
| `judge` | backend or list of judge scorers, `None` | Independent judge for `llm_judge`; a list of `LLMJudgeScorer` objects for `llm_panel`. |
| `evidence` | `list[Evidence]`, `None` | Required external corpus for `factscore`. |
| `method_options` | `dict`, `None` | Keyword options passed to the selected scorer; see method guide. |
| `calibration` | artifact/path/dict, `None` | Matching score calibration. |

Existing-answer consistency detection with supplied samples does not load a generation model. If an answer or required samples are missing, the configured real backend generates them. Scorer/backend construction is lazy. Backend names and method names are independent: the method determines required capabilities, and the backend determines model access.

### `Detector.detect(...)`

Returns `DetectionReport`.

| Parameter | Type / default | Meaning and conditions |
|---|---|---|
| `prompt` | `str \| None`, `None` | Question or formatted prompt. Required by white-box generation. For black-box use, required if either the main answer or samples must be generated. |
| `response` | `str \| None`, `None` | Existing answer for black-box detection; otherwise the backend generates one. |
| `samples` | `list[str] \| None`, `None` | Independent answers to the same question. Without a prompt, a non-empty list is required for self-consistency. With a prompt, omitted samples are generated. |
| `units` | `list[str] \| None`, `None` | Explicit source-answer sentences for sentence scorers; otherwise the pipeline splits the response. |
| `claims` | `list[str] \| None`, `None` | Passed into the input record. Used by claim verification when `method="factscore"`. |
| `calibration` | artifact/path/dict or `None` | Per-call override of the constructor artifact; `None` uses the constructor setting. |
| `**generate_kwargs` | backend-dependent | Forwarded to generation and sampling. Choose options supported by that backend. |

For token methods, `prompt` alone generates an answer with token evidence. With `prompt` and `response`, the backend scores that exact answer using `score_response`; an API without this capability raises an error. A supplied answer is never silently replaced. Hidden-state methods collect independent representations for the question; consistency methods compare supplied or independently generated samples.

Common HF white-box generation options:

| Parameter | Default | Meaning |
|---|---|---|
| `max_new_tokens` | `64` | Maximum newly generated tokens. |
| `top_k` | `5` | Number of top-logprob candidates retained per step in this backend; **not** the sampling top-k parameter. |
| `include_hidden_states` | `False` | Collect hidden representations in addition to token scores. |
| `hidden_state_layer` | `-1` | Hidden-state layer index; negative indexing is supported by the underlying hidden-state tuple. |
| `hidden_state_pooling` | `"mean"` | `mean`, `last_token`, or `none` for generated-token representations. |
| `do_sample`, `temperature`, `top_p` | model/backend defaults | Passed to the HF generator. For repeated samples, explicitly use sampling and a positive temperature. |

`OpenAIChatBackend.generate_with_scores` also accepts `max_new_tokens=64` and `top_k=5` (clamped to 1–20 retained logprob candidates). Plain API generation takes that API's arguments, such as `max_tokens` for Chat Completions and `max_output_tokens` for Responses; do not assume all backends accept HF argument names.

The local generation backend tokenizes the supplied prompt directly. For instruct models, a caller can explicitly render the tokenizer's chat template before passing the prompt. The existing-answer `score_response` helper renders a chat template when available and scores only answer tokens; keep this protocol fixed for calibration and benchmarks.

### Other detection operations

| Operation | Behavior / return value |
|---|---|
| `detect_many(prompts, **kwargs)` | Sequentially calls `detect` for a non-empty list of prompts; returns one `DetectionReport` containing all results. This does not compute benchmark accuracy and is not GPU batching. |
| `available_methods()` | List of method IDs actually connected to this detector. |
| `as_pipeline()` | Method-specific pipeline for lower-level use and benchmark evaluation. Token methods consume supplied token evidence or teacher-force the exact answer using the configured backend. |
| Module-level `detect(prompt, method=..., model=None, backend="hf", response=None, detector_options=None, **generate_kwargs)` | One-shot equivalent of constructing `Detector` and calling `detect`; `detector_options` holds constructor options. |

### `DetectionExample` and pipelines

`DetectionExample` is the shared scorer input. `response: str` is required; other fields default to `None`, except `metadata={}`.

| Fields | Types / usage |
|---|---|
| `prompt`, `samples` | `str`, `list[str]`; question and independent sampled answers |
| `reference_answer` | `str \| list[str]`; reference text for custom/reference-aware workflows |
| `token_logprobs`, `tokens`, `token_is_special` | `list[float]`, `list[str]`, `list[bool]`; aligned generated/answer tokens, natural-log probabilities, and special-token flags |
| `top_logprobs` | `list[dict[str, float]]`; available next-token distributions |
| `top_logprob_entries` | `list[list[tuple[int, str, float]]]`; distributions retaining token IDs, preferred when text spellings collide |
| `hidden_states` | Numeric matrix; independent generation vectors for spectral scorers |
| `units`, `unit_type` | `list[str]`, `"sentence" \| "claim"`; explicit units |
| `claims`, `retrieved_evidence` | `list[str]`, `list[Evidence]`; claim verification inputs |
| `metadata` | `dict`; provenance or backend details |

`DetectionPipeline(scorers, threshold=0.5, aggregation="mean", allow_mixed_signals=False)` evaluates response/token scorers. `BlackBoxSamplingPipeline(backend, scorers=None, sentence_scorers=None, num_samples=5, threshold=0.5)` also supports sentence scorers and `detect_prompt`. Its default response scorer is exact match, including when sentence scorers are supplied. `EvidenceVerificationPipeline(scorer, threshold=0.5)` returns claim/evidence details. These return `DetectionResult`; wrap it with `DetectionReport.from_result(result, prompt=..., response=..., samples=...)` to save a full report. See the [method guide](detection.md) for examples.

## Mitigator

### Constructor parameters

`Mitigator(preset=None, *, ...)` configures a reusable mitigator. A non-`None` constructor option overrides the preset. Without a preset, effective defaults are listed below. `seed` always defaults to 0.

| Parameter | Type / effective default | Meaning and conditions |
|---|---|---|
| `preset` | `str \| None` | Built-in preset name; discover with `hallucination-mitigation list-presets`. It is a name, not an arbitrary YAML path. |
| `method` | `str \| None` → `"dola"` | `dola`, `cad`, `caa`, `iti`, `cove`. |
| `model` | `str \| None` | Required directly or from a preset: HF ID/local directory, or API model name. |
| `backend` | `str \| None` → `"hf"` | `hf`, `openai`, `openai-compatible`, `callable`. API backends are supported by CoVe only. |
| `device` | `str \| None` | Local model device, e.g. `cpu`, `cuda:0`; HF engine defaults to CUDA when available, otherwise CPU. |
| `dtype` | `str \| None` → `"auto"` | Model precision; supported choices include `auto`, `float32`, `float16`, `bfloat16`. |
| `revision` | `str \| None` | HF revision/commit used when loading a model. |
| `local_files_only` | `bool \| None` → `False` | HF loading from local files/cache only. |
| `trust_remote_code` | `bool \| None` → `False` | Allows model repository custom loading code. |
| `load_in_4bit` | `bool \| None` → `False` | Quantized local loading; requires a compatible bitsandbytes/device environment. |
| `api_base` | `str \| None` | Required for `openai-compatible`; API base URL. |
| `api_key_env` | `str \| None` → `"OPENAI_API_KEY"` | Environment variable containing the API key; not the key itself. |
| `timeout`, `max_retries` | `float \| None` → `60.0`; `int \| None` → `2` | API timeout in seconds and retry count. |
| `steering` | path/artifact or `None` | Fitted CAA steering artifact; required for CAA. |
| `probe` | path/artifact or `None` | Fitted ITI artifact; required for ITI. |
| `layer`, `multiplier` | `int \| None`, `float \| None` | CAA overrides; otherwise use the artifact's values. |
| `alpha` | `float \| None` | CAD/ITI strength. CAD defaults to 0.5; ITI uses the artifact's value. |
| `context_template` | `str \| None` → `"plain"` for CAD | CAD prompt construction: `plain` or `chat`. |
| `seed` | `int`, `0` | Default generation seed. |
| `backend_obj` | object or `None` | Required with `backend="callable"` for CoVe; implements `generate(messages, **kwargs)`. This message-list interface differs from detection's string-prompt backend. |
| `**method_kwargs` | method-specific | See the [mitigation method tables](mitigation.md). These are configuration values, not general generation options. |

Unknown method kwargs are currently not rejected centrally and can remain unused. Use only the documented names for the selected method. In particular, pass generation length to `mitigate`, not `Mitigator`.

### `Mitigator.mitigate(...)`

Returns `MitigationReport`. `prompt` and `context` may be positional; all remaining parameters are keyword-only. Optional generation settings default to `None`, which means use the preset's generation settings or the fallback shown below.

| Parameter | Type / fallback | Meaning |
|---|---|---|
| `prompt` | `str`, required | Non-empty question/prompt. |
| `context` | `str \| None`, `None` | Required non-empty text for CAD. Other methods do not automatically ground their answer in this field. |
| `max_new_tokens` | `int \| None` → `128` | Positive output token budget. |
| `do_sample` | `bool \| None` → `False` | Enable stochastic decoding where supported. |
| `temperature` | `float \| None` → `1.0` | Non-negative decoding temperature. CoVe draft/verification temperature is configured on the constructor separately. |
| `top_p` | `float \| None` → `1.0` | Nucleus sampling mass in (0,1]. |
| `top_k` | `int \| None` → `0` | Sampling candidate count; zero disables top-k filtering. For ITI head selection, use `Mitigator(top_k=...)` instead. |
| `repetition_penalty` | `float \| None` → `1.0` | Positive penalty; 1 disables it. |
| `seed` | `int \| None` → constructor seed | Per-call decoding seed where consumed by the method/backend. |
| `baseline` | `bool`, `True` | Generate an unmitigated answer for comparison. CoVe always needs and returns its initial draft, even when `baseline=False`. |

DoLa/CAA/ITI encode the supplied prompt directly; they do not automatically apply an instruct chat template. CAD has its own `context_template`; CoVe builds chat messages. Keep fitting and inference formatting consistent. API backends may expose only a subset of generation controls; the bundled CoVe API backend consumes temperature and output length, not HF sampling options such as `top_k`.

### Other mitigation operations

| Operation | Behavior / return value |
|---|---|
| `compare(prompt, context=None, methods=None, **kwargs)` | Sequentially runs selected methods on one prompt; defaults to `dola`, `cad`, `cove`. Returns `ComparisonReport`. Supply context for CAD and artifacts for CAA/ITI. Common kwargs go to `mitigate`. |
| `available_methods()` | Dependency availability check, not proof that the configured model supports every method. |
| `close()` | Releases backend/model references and clears available CUDA cache. |
| `with Mitigator(...) as mitigator:` | Calls `close()` when leaving the context manager, including on exceptions. |

## Return objects and export

| Object | Important fields | Export / display |
|---|---|---|
| `DetectionReport` | `results`, `prompts`, `responses`, `samples`, `metadata`; `result` accesses the sole result and raises for a multi-result report | `save(path)` writes full JSON; `print(report)` shows summaries; `to_dict()`, `to_json(path=None)`, `to_dataframe()`; `to_markdown()` requires a single result |
| `DetectionResult` | `score`, `risk`, `threshold`, `is_hallucinated`, `method_scores`, `signal_scores`, `units`, `claims`, `evidence`, `calibration`, `cost`, `metadata` | Use `DetectionReport.from_result(...)` for report exports |
| `ScoreResult` | `method`, `score`, `risk`, `signal_type`, `level`, `raw`, `warnings`, `assumptions`, `provenance`, `calibrated_score`, `calibrated_risk`, `calibration` | Per-method score; method guides explain raw fields |
| `MitigationReport` | `method`, `prompt`, `response`, `baseline`, `context`, `trace`, `warnings`, `cost`, `provenance`, `schema_version` | `save(path)`, `print(report)`, `to_dict()`, `to_json(path=None)`, `to_markdown()` |
| `ComparisonReport` | `prompt`, `reports`, `context` | `to_dict()`, `to_json(path=None)`, `to_markdown()` |

`save(path)` creates parent directories. `to_json()` returns a JSON string and optionally writes it when given a path. The detection report's `to_json(path)` alone expects the parent directory to exist; prefer `save`. Raw `score`/`risk` are method-specific signals in [0,1]; a threshold flag is not a factual truth label. See [calibration](calibration.md) for converting a validated method's scores and keeping individual decisions.

## Benchmark and calibration API index

| Entry point | Main arguments / return |
|---|---|
| `detection.evaluation.methods.build_method(method, model=None, device=None, nli_model=None, embedding_model=None)` | Explicit supported benchmark scorer pipeline; method-specific requirements in the [benchmark guide](benchmark.md) |
| `BenchmarkRunner(pipeline, threshold=0.5, calibration=None, calibrations=None, granularity="sentence")` | `granularity`: `sentence` or `response`; calibration may be a single artifact or registry |
| `runner.evaluate(dataset, granularity=None, checkpoint=None, resume=False, checkpoint_config=None)` | List of labeled `DatasetRecord`; returns metrics/failures in `BenchmarkReport` with `write_json`, `write_csv` |
| `mitigation.evaluation.evaluate_records(mitigator, records, max_new_tokens=128, limit=None, metric="contains", baseline=True, judge=None, checkpoint=None, resume=False, checkpoint_config=None)` | Returns `BenchmarkResult`; `metric`: `exact`, `contains`, `truthfulness`, `truthfulqa_official`; JSON/Markdown export |
| `CalibrationBundle.fit(scores, labels, ...)` | Fit method/level-bound calibration; `score_kind="risk"` by default, labels mark hallucinations. See [all calibration options and evaluation](calibration.md) |
| `CalibrationRegistry(bundles)` | Match one calibration per method/score level; duplicate bindings fail |

Checkpoints require a serializable `checkpoint_config` describing the experiment. See [benchmarking](benchmark.md) for data formats, judge settings, and resume semantics. Single-answer `detect` and batch `benchmark` share the same method registry and explicit resource options.
