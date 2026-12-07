# Detection method guide

Use this guide to select and configure a detection method. Common constructor/call parameters and return objects are documented in the [Python API reference](api.md#detector). Install once with `python -m pip install -e ".[all]"`.

## Choose a method and entry point

| Method | Signal / score level | Main prerequisite | CLI entry |
|---|---|---|---|
| [MTP](#mtp) | Generation confidence / response | Token logprobs | `detect`, `benchmark` |
| [LNTP](#lntp) | Generation confidence / response | Token logprobs | `detect`, `benchmark` |
| [Token entropy](#token-entropy) | Generation confidence / token | Next-token distributions | `detect`, `benchmark` |
| [EigenScore](#eigenscore) | Generation confidence / response | Hidden states from independent generations | `detect`, `benchmark` |
| [Effective rank](#effective-rank) | Generation confidence / response | Hidden-state matrix | `detect`, `benchmark` |
| [Exact match](#exact-match-consistency) | Self-consistency / response | Independent sampled answers | `benchmark` |
| [Cosine consistency](#cosine-consistency) | Self-consistency / response | Samples and embedding model | `benchmark` |
| [Semantic entropy](#semantic-entropy) | Self-consistency / response | Samples and NLI model | `benchmark` |
| [SelfCheck n-gram](#selfcheck-n-gram) | Self-consistency / sentence | Sampled passages | `benchmark` |
| [SelfCheck BERTScore](#selfcheck-bertscore) | Self-consistency / sentence | Samples and BERTScore model | `benchmark` |
| [SelfCheck NLI](#selfcheck-nli) | Self-consistency / sentence | Samples and NLI model | `benchmark` |
| [FActScore-style verification](#factscore-style-verification) | Evidence support / claim | Corpus/retriever and verifier | `detect`, `benchmark` |
| [P(True)](#ptrue) | Self-reported confidence / response | Model capable of logprobs or true/false answers | `detect`, `benchmark` |
| [CoVe detector](#cove-detector) | Self-reported confidence / response | Verification-generation backend | `detect`, `benchmark` |
| [LLM judge and panel](#llm-judge-and-panel) | Judge assessment / response | Independent judge backend(s) | `detect`, `benchmark` |

Both `detect` and `benchmark` use the same explicit `--method` registry. The method determines required inputs and auxiliary models; local model IDs default to HF. API models use `--backend openai` or `--backend openai-compatible --api-base URL`. `--nli-model`, `--embedding-model`, `--judge-model`, and `--evidence` supply method resources. Repeat `--judge-model` for `llm_panel`. Serializable scorer settings can be passed as `--method-options '{"normalize":false}'`; Python objects such as `TokenFilter` remain Python-only.

For example, `Detector(method="response_semantic_entropy", model="Qwen/Qwen2.5-1.5B-Instruct")` loads the generation and NLI models when required. `Detector(method="exact_match_consistency").detect(response=answer, samples=samples)` needs no generation model. Missing capabilities raise an error; no fallback changes the selected method.

## Inputs and reports used in the examples

The following setups use real models. Run only the setup required by your chosen method. Model IDs may be replaced with local model directories. API examples require an API key in the environment and a model/service supporting the requested operation.

**Local token scores and hidden states:**

```python
from hallucination.detection.backends.hf_whitebox import HuggingFaceWhiteBoxBackend

local_backend = HuggingFaceWhiteBoxBackend.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", device="cuda:0",
)
question = "What do blue whales eat?"
prompt = local_backend.tokenizer.apply_chat_template(
    [{"role": "user", "content": question}],
    tokenize=False, add_generation_prompt=True,
)
token_example = local_backend.generate_detection_example(prompt, max_new_tokens=64, top_k=20)
```

For an existing answer, use `local_backend.score_response(question, response)` to obtain answer-token probabilities without replacing the answer. This uses teacher forcing with an explicit question/answer boundary; do not mix scoring protocols when calibrating.

**Independent sampled answers over an API:**

```python
from hallucination.detection import DetectionExample
from hallucination.detection.backends.api import OpenAIChatBackend

llm = OpenAIChatBackend("gpt-4o-mini")
question = "What do blue whales eat?"
sampled_example = DetectionExample(
    prompt=question,
    response=llm.generate(question, temperature=0.0, max_tokens=128),
    samples=llm.sample(question, 5, temperature=0.8, max_tokens=128),
)
```

Each sample should answer the same question independently. A local generation service can be used by constructing `OpenAIChatBackend` with a configured client. See [backend parameters](api.md#detector).

**Saving scorer/pipeline results:** the examples reuse this small helper, defined here for the guide. It wraps the lower-level `DetectionResult` in the public report object.

```python
from hallucination.detection import DetectionReport
from hallucination.detection.pipelines.ensemble import DetectionPipeline


def save_detection(result, example, path):
    report = DetectionReport.from_result(
        result, prompt=example.prompt, response=example.response, samples=example.samples,
    )
    report.save(path)
    print(report)
```

`score` and `risk` are in [0,1]; higher risk is less favorable for that method's signal. Read `signal_type`, warnings, and `raw` details before interpreting a score. Self-consistency does not verify factual correctness. Pipelines reject averaging incompatible signal types unless explicitly configured otherwise. [Calibration](calibration.md) and [benchmarking](benchmark.md) describe validation and comparison.

For the benchmark commands below, prepare `answers.jsonl` containing `id`, `prompt`, `response`, `samples`, and `response_label` (true means hallucinated). Sentence methods additionally need aligned `units`, `unit_labels`, and `unit_type="sentence"`. These are actual labeled answers and model samples, not placeholder generated labels. The [benchmark guide](benchmark.md) gives the complete data contract.

## MTP

**Purpose and prerequisites.** Minimum token probability identifies the least confident selected token. It requires `token_logprobs`; it does not require multiple answers. The output score level is `response`, with the minimum token identified in `raw`.

| Parameter / owner | Type and default | Effect |
|---|---|---|
| `Detector(method=...)` | `"mtp"` | Selects only MTP. |
| `MTPScorer(token_filter=...)` | `TokenFilter \| None`, `None` | Direct scorers include all tokens when no filter is supplied. The white-box facade uses a filter that skips special tokens when metadata is available. |
| `TokenFilter.skip_special` | `bool`, `True` | Exclude special tokens using flags. |
| `TokenFilter.skip_punctuation` | `bool`, `False` | Exclude tokens consisting of punctuation using token text. |
| `TokenFilter.skip_first`, `skip_last` | `int`, `0` | Exclude leading/trailing token counts; must be non-negative. Removing every token raises an error. |

```bash
hallucination-detection detect --method mtp \
  --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 \
  --prompt "What do blue whales eat?" --format json --out mtp.json
```

```python
from hallucination.detection.whitebox.token_probability import MTPScorer
from hallucination.detection.whitebox.tokens import TokenFilter

scorer = MTPScorer(TokenFilter(skip_special=True, skip_punctuation=True))
result = DetectionPipeline([scorer]).detect(token_example)
save_detection(result, token_example, "runs/mtp.json")
```

**Output and limits.** `score=min(token probability)`, `risk=1-score`; `raw` includes `min_token`, `min_token_index`, `min_logprob`, and selected indices. An unusual name or token can lower confidence without being factually wrong. Custom token filters are Python-only settings.

## LNTP

**Purpose and prerequisites.** Length-normalized token probability summarizes the sequence as the geometric mean of its token probabilities. It uses the same token input and `TokenFilter` options as MTP.

| Parameter / owner | Type and default | Effect |
|---|---|---|
| `Detector(method=...)` | `"lntp"` | Selects LNTP for the selected model. |
| `LNTPScorer(token_filter=...)` | `TokenFilter \| None`, `None` | Token selection; see [MTP](#mtp). |

```bash
hallucination-detection detect --method lntp \
  --model Qwen/Qwen2.5-1.5B-Instruct --prompt "What do blue whales eat?" \
  --format json --out lntp.json
```

```python
from hallucination.detection.whitebox.token_probability import LNTPScorer
from hallucination.detection.whitebox.tokens import TokenFilter

result = DetectionPipeline([LNTPScorer(TokenFilter(skip_special=True))]).detect(token_example)
save_detection(result, token_example, "runs/lntp.json")
```

**Output and limits.** `score=exp(mean_logprob)` and `risk=1-score`; `raw` includes `mean_logprob` and token counts. Length normalization does not make scores calibrated probabilities of correctness.

## Token entropy

**Purpose and prerequisites.** Measures uncertainty in each next-token distribution. Requires `top_logprobs` or token-ID-preserving `top_logprob_entries`, not just the chosen token's probability.

| `TokenEntropyScorer` parameter | Type / default | Effect |
|---|---|---|
| `aggregation` | `str`, `"mean"` | `mean`, `max`, or `p95` over normalized step entropies. |
| `min_coverage` | `float`, `0.0` | [0,1]; warns if mean retained probability mass is below this value. |
| `single_candidate_policy` | `str`, `"skip"` | `skip` excludes steps with only one exposed candidate; `zero` explicitly assigns zero entropy. If every step is skipped, scoring fails. |

```bash
hallucination-detection detect --method token_entropy \
  --model Qwen/Qwen2.5-1.5B-Instruct --prompt "What do blue whales eat?" \
  --format json --out entropy.json
```

```python
from hallucination.detection.whitebox.entropy import TokenEntropyScorer

result = DetectionPipeline([
    TokenEntropyScorer(aggregation="mean", min_coverage=0.9),
]).detect(token_example)
save_detection(result, token_example, "runs/entropy.json")
```

**Output and limits.** `raw` records entropies, normalized entropies, distribution coverage, and skipped steps. The score level is `token`; a report can aggregate these scores per answer. Top-k entropy is an approximation. The CLI uses scorer defaults unless overridden by `--method-options`. API token scoring uses `Detector(method="token_entropy", backend="openai", model=...)`; the service must support token logprobs and the retained window is limited by the backend.

## EigenScore

**Purpose and prerequisites.** Measures diversity of hidden representations across independent generations. Requires a local model and a matrix shaped `[n_samples, hidden_dim]`, with at least two vectors from the same layer and pooling protocol. It is an experimental uncertainty signal.

| Parameter / owner | Type / default | Effect |
|---|---|---|
| `EigenScoreScorer.variant` | `str`, `"mean_log"` | `mean_log`: mean log10 of regularized eigenvalues; `logdet`: sum of natural logs. |
| `alpha` | `float`, `0.001` | Positive eigenvalue regularizer. |
| `feature_clip` | `bool`, `False` | Removes the first principal component of centered features. |
| `generate_hidden_states.n_samples` | `int`, `5` | At least 2 independent generations. |
| `hidden_state_layer`, `hidden_state_pooling` | `int`, `-1`; `str`, `"mean"` | Pooling is `mean` or `last_token` for one vector per generation. |

**CLI:** use `--method eigenscore --model MODEL --num-samples 5`; `--method-options` accepts the scorer settings above. See also the [notebook](../examples/detection/01_real_whitebox_hidden_states_local.ipynb).

```python
from hallucination.detection import DetectionExample
from hallucination.detection.whitebox.eigenscore import EigenScoreScorer

states = local_backend.generate_hidden_states(
    prompt, n_samples=5, hidden_state_layer=-1, hidden_state_pooling="mean",
    max_new_tokens=64, do_sample=True, temperature=0.8,
)
hidden_example = DetectionExample(prompt=question, response=token_example.response, hidden_states=states)
result = DetectionPipeline([EigenScoreScorer(variant="mean_log", alpha=0.001)]).detect(hidden_example)
save_detection(result, hidden_example, "runs/eigenscore.json")
```

**Output and limits.** Inspect `raw_score`, `eigenvalues`, `num_samples`, and `hidden_dim`. `risk` is an uncalibrated sigmoid of the raw score. The spectral signal describes diversity across the sampled generations, not proof about the particular answer displayed in the report. Keep sampling, layer, and pooling fixed when comparing runs.

## Effective rank

**Purpose and prerequisites.** Measures the diversity of a hidden-state matrix through its singular-value spectrum. Use `hidden_example` from the EigenScore setup, with at least two vectors.

| `EffectiveRankScorer` parameter | Type / default | Effect |
|---|---|---|
| `normalize` | `bool`, `True` | Normalize `(effective_rank-1)/(max_rank-1)` for risk; false uses `effective_rank/max_rank`. |

**CLI:** use `--method effective_rank --model MODEL --num-samples 5`.

```python
from hallucination.detection.whitebox.effective_rank import EffectiveRankScorer

result = DetectionPipeline([EffectiveRankScorer(normalize=True)]).detect(hidden_example)
save_detection(result, hidden_example, "runs/effective_rank.json")
```

**Output and limits.** `raw` contains `spectral_entropy`, `effective_rank=exp(spectral_entropy)`, and singular values. Higher rank produces higher risk in this implementation; all-zero matrices produce a warning and high risk. The display normalization needs validation and is sensitive to sample count and representation extraction.

## Exact-match consistency

**Purpose and prerequisites.** Measures literal agreement with independently sampled answers to the same question. Best suited to short, canonical answers. Requires non-empty `samples`.

| `ExactMatchConsistencyScorer` parameter | Type / default | Effect |
|---|---|---|
| `normalize` | `bool`, `True` | Normalize case, whitespace, and punctuation. False compares stripped strings. |

```bash
hallucination-detection benchmark --dataset jsonl --dataset-path answers.jsonl \
  --method exact_match_consistency --granularity response --out-prefix runs/exact
```

```python
from hallucination.detection.blackbox.exact_match import ExactMatchConsistencyScorer

result = DetectionPipeline([ExactMatchConsistencyScorer(normalize=True)]).detect(sampled_example)
save_detection(result, sampled_example, "runs/exact.json")
```

**Output and limits.** `score` is the matching fraction; `raw.matches` and prepared strings show each comparison. Synonymous answers may disagree literally, and repeated wrong answers can agree perfectly. The benchmark CLI uses default normalization unless overridden by `--method-options`.

## Cosine consistency

**Purpose and prerequisites.** Compares the complete answer with complete sampled answers using sentence embeddings. Requires independent samples and an embedding backend supporting the answer language.

| `ResponseCosineConsistencyScorer` parameter | Type / default | Effect |
|---|---|---|
| `embedding_fn` | callable, required | Maps `list[str]` to equally sized vectors. |
| `normalize` | `bool`, `True` | Maps cosine similarity from [-1,1] to [0,1]. |
| `ignore_empty_samples` | `bool`, `True` | Drops blank samples; at least one usable sample must remain. |

```bash
hallucination-detection benchmark --dataset jsonl --dataset-path answers.jsonl \
  --method response_cosine_consistency --granularity response \
  --embedding-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --out-prefix runs/cosine
```

```python
from hallucination.detection.backends.embeddings import SentenceTransformerEmbeddingBackend
from hallucination.detection.blackbox.response_cosine import ResponseCosineConsistencyScorer

embedding = SentenceTransformerEmbeddingBackend("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
result = DetectionPipeline([ResponseCosineConsistencyScorer(embedding)]).detect(sampled_example)
save_detection(result, sampled_example, "runs/cosine.json")
```

**Output and limits.** `raw.cosine_similarities` and normalized similarities expose the pair scores. High textual similarity can coexist with contradictory facts. Use Python constructor arguments or CLI `--method-options` to tune the scorer.

## Semantic entropy

**Purpose and prerequisites.** Groups complete sampled answers into semantic clusters and measures their entropy. Requires non-empty samples and a bidirectional NLI model.

| `ResponseSemanticEntropyScorer` parameter | Type / default | Effect |
|---|---|---|
| `nli_backend` | NLI backend, required | Returns entailment, contradiction, neutral probabilities. |
| `include_response` | `bool`, `True` | Include the main answer in the clustering set. |
| `equivalence` | `str`, `"official"` | `official`: neither direction contradicts and not both neutral; `strict`: entailment in both directions; `threshold`: use the probability thresholds. |
| `entailment_threshold`, `contradiction_threshold` | `float`, `0.5`, `0.5` | [0,1]; used only by `threshold` equivalence. |
| `base` | `float`, `2.0` | `2.0` for bits or `math.e` for nats. |

```bash
hallucination-detection benchmark --dataset jsonl --dataset-path answers.jsonl \
  --method response_semantic_entropy --granularity response \
  --nli-model MoritzLaurer/mDeBERTa-v3-base-mnli-xnli --out-prefix runs/semantic
```

```python
from hallucination.detection.backends.nli import BidirectionalNLIBackend
from hallucination.detection.blackbox.response_semantic_entropy import ResponseSemanticEntropyScorer

nli = BidirectionalNLIBackend("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
result = DetectionPipeline([
    ResponseSemanticEntropyScorer(nli, equivalence="official", base=2.0),
]).detect(sampled_example)
save_detection(result, sampled_example, "runs/semantic.json")
```

**Output and limits.** `raw` contains semantic entropy, cluster assignments/probabilities, and NLI pair comparisons. Clustering uses sample frequencies, not token-probability weighting. NLI errors and consistent wrong answers can yield misleading confidence. Custom clustering options are available through Python or CLI `--method-options`.

## SelfCheck n-gram

**Purpose and prerequisites.** Scores each sentence by n-gram likelihood learned from the answer and sampled passages. Requires non-empty samples; no auxiliary neural scorer is needed.

| `SelfCheckNgramScorer` parameter | Type / default | Effect |
|---|---|---|
| `n` | `int`, `1` | N-gram order, at least 1. |
| `lowercase` | `bool`, `True` | Lowercase before tokenization. |
| `smoothing` | `float`, `0.0` | Non-negative additive smoothing. |
| `unseen_floor` | `float`, `1e-12` | Probability floor for unseen n-grams, in (0,1]. |

```bash
hallucination-detection benchmark --dataset jsonl --dataset-path sentences.jsonl \
  --method selfcheck_ngram --granularity sentence --out-prefix runs/ngram
```

```python
from hallucination.detection.blackbox.selfcheck_ngram import SelfCheckNgramScorer
from hallucination.detection.pipelines.short_answer import BlackBoxSamplingPipeline

pipeline = BlackBoxSamplingPipeline(llm, sentence_scorers=[SelfCheckNgramScorer(n=1)])
result = pipeline.detect(sampled_example)
save_detection(result, sampled_example, "runs/ngram.json")
```

**Output and limits.** Read `result.units` for sentence scores and each score's `raw.avg_neg_logprob`, `max_neg_logprob`, and unseen counts. `BlackBoxSamplingPipeline` also includes an exact-match response scorer by default; its overall response score is not the SelfCheck sentence score. N-gram overlap is a lexical consistency signal. The method-specific benchmark pipeline evaluates only the requested sentence scorer.

## SelfCheck BERTScore

**Purpose and prerequisites.** Matches each source sentence to the most similar sentence within each sampled passage using BERTScore. Requires samples and a BERTScore-compatible language model.

| Parameter / owner | Type / default | Effect |
|---|---|---|
| `SelfCheckBERTScoreScorer.similarity_fn` | callable, required | Scores aligned candidate/reference sentence pairs. |
| `min_sentence_length` | `int`, `0` | Non-negative character-length filter for candidate sampled sentences. |
| `BERTScoreSimilarityBackend.model_type` | `str \| None`, `None` | Model ID/path; set explicitly for reproducibility. |
| `lang` | `str`, `"en"` | Language used by BERTScore when selecting defaults. |
| `rescale_with_baseline` | `bool`, `True` | Requires a compatible BERTScore baseline; disable for a custom model without one. |
| `num_layers`, `device` | `int \| None`, `str \| None` | Overrides for the auxiliary scorer model. |

```bash
hallucination-detection benchmark --dataset jsonl --dataset-path sentences.jsonl \
  --method selfcheck_bertscore --granularity sentence \
  --embedding-model roberta-large --out-prefix runs/bertscore
```

```python
from hallucination.detection.backends.embeddings import BERTScoreSimilarityBackend
from hallucination.detection.blackbox.selfcheck_bertscore import SelfCheckBERTScoreScorer
from hallucination.detection.pipelines.short_answer import BlackBoxSamplingPipeline

similarity = BERTScoreSimilarityBackend(model_type="roberta-large", rescale_with_baseline=False)
pipeline = BlackBoxSamplingPipeline(llm, sentence_scorers=[SelfCheckBERTScoreScorer(similarity)])
result = pipeline.detect(sampled_example)
save_detection(result, sampled_example, "runs/bertscore.json")
```

**Output and limits.** Sentence scores retain best sampled-sentence matches. The CLI factory disables baseline rescaling to allow explicit model paths; the Python backend's general default is True. Scores are similarity proxies and sensitive to the auxiliary model. Read `units` for SelfCheck results; the generic sampling pipeline also provides its default exact-match response score.

## SelfCheck NLI

**Purpose and prerequisites.** Measures contradiction between each source sentence and independently sampled passages. Requires samples and an NLI backend.

| `SelfCheckNLIScorer` parameter | Type / default | Effect |
|---|---|---|
| `nli_backend` | NLI backend, required | Auxiliary contradiction model. |
| `premise` | `str`, `"sentence"` | `sentence`: source sentence → sample; `sample`: reverse direction. |
| `aggregation` | `str`, `"mean"` | `mean` or `max` of contradiction probabilities across samples. |

```bash
hallucination-detection benchmark --dataset jsonl --dataset-path sentences.jsonl \
  --method selfcheck_nli --granularity sentence \
  --nli-model MoritzLaurer/mDeBERTa-v3-base-mnli-xnli --out-prefix runs/selfcheck_nli
```

```python
from hallucination.detection.backends.nli import BidirectionalNLIBackend
from hallucination.detection.blackbox.selfcheck_nli import SelfCheckNLIScorer
from hallucination.detection.pipelines.short_answer import BlackBoxSamplingPipeline

nli = BidirectionalNLIBackend("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
pipeline = BlackBoxSamplingPipeline(
    llm, sentence_scorers=[SelfCheckNLIScorer(nli, premise="sentence", aggregation="mean")],
)
result = pipeline.detect(sampled_example)
save_detection(result, sampled_example, "runs/selfcheck_nli.json")
```

**Output and limits.** `units` contains per-sentence risk; raw comparisons retain contradiction probabilities and direction. The generic sampling pipeline also includes exact-match response consistency. Low contradiction is not external evidence of correctness. The benchmark CLI uses default direction and aggregation unless overridden by `--method-options`.

## FActScore-style verification

**Purpose and prerequisites.** Decomposes an answer into claims and checks them against retrieved evidence. Requires a retriever/corpus or `retrieved_evidence`, plus a verifier. This is a local, inspectable FActScore-style workflow, not a reproduction of the complete original retrieval/LLM stack.

| Parameter / owner | Type / default | Effect |
|---|---|---|
| `FActScoreScorer.verifier` | verifier, required | Implements `verify(claim, evidence)`. |
| `retriever` | retriever or `None` | Required unless evidence is already supplied in the example. |
| `decomposer` | decomposer or `None` | Defaults to `ClaimDecomposer`; explicit `example.claims` can supply reviewed atomic claims. |
| `evidence_per_claim` | `int`, `5` | Positive retrieval limit per claim. |
| `unknown_policy` | `str`, `"unsupported"` | `unsupported`: risk is `1-supported_ratio`; `contradicted`: risk counts only explicit contradictions. |
| `NLIEvidenceVerifier.support_threshold`, `contradiction_threshold` | `float`, `0.5`, `0.5` | NLI decision thresholds. |

**CLI:** use `--method factscore --evidence evidence.jsonl` with an NLI model; provide `--response` to evaluate an existing answer. Supply an evidence JSONL file with `Evidence` fields (`source`, `title`, `url`, `snippet`, optional `metadata`); it must contain relevant reference material for the tested answer.

```python
import json
from pathlib import Path
from hallucination.detection import Evidence
from hallucination.detection.backends.nli import BidirectionalNLIBackend
from hallucination.detection.evidence import FActScoreScorer, LocalCorpusRetriever, NLIEvidenceVerifier
from hallucination.detection.pipelines import EvidenceVerificationPipeline

documents = [Evidence(**json.loads(line)) for line in Path("evidence.jsonl").read_text().splitlines() if line.strip()]
verifier = NLIEvidenceVerifier(BidirectionalNLIBackend("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"))
pipeline = EvidenceVerificationPipeline(FActScoreScorer(
    verifier, retriever=LocalCorpusRetriever(documents), evidence_per_claim=5,
))
result = pipeline.detect(sampled_example)
save_detection(result, sampled_example, "runs/factscore.json")
```

**Output and limits.** The full JSON includes `claims`, their support/contradiction/unknown labels, and evidence snippets. `raw` exposes supported, contradicted, unknown, and unsupported ratios. No extracted claims is treated as high risk. Local lexical retrieval and NLI accuracy constrain the result; unknown means the configured evidence cannot establish a verdict. With `unknown_policy="contradicted"`, `score` remains the supported ratio while `risk` counts contradictions, so they need not sum to one.

## P(True)

**Purpose and prerequisites.** Asks a model whether the supplied answer is true. Requires a question, answer, and backend supporting candidate logprobs or a verbal true/false reply. Reuse `llm` and `sampled_example` from the API setup.

| `PTrueScorer` parameter | Type / default | Effect |
|---|---|---|
| `backend` | backend, required | Prefer `OpenAIChatBackend` with logprob support. |
| `use_samples_as_brainstorm` | `bool`, `True` | Include sampled answers as brainstorming context. |
| `max_brainstorm` | `int`, `4` | Non-negative cap on brainstorming samples. |
| `normalize_ab` | `bool`, `True` | Normalize True/False token mass over A/B; false reads the True-token probability without A/B normalization. |

**CLI:** use `--method p_true --model MODEL`; an API backend must be configured explicitly when used.

```python
from hallucination.detection import PTrueScorer

result = DetectionPipeline([PTrueScorer(llm, normalize_ab=True)]).detect(sampled_example)
save_detection(result, sampled_example, "runs/p_true.json")
```

**Output and limits.** `score` is estimated P(True), `risk=1-score`. Inspect `raw.method` (`logprob` or `verbalized`) and any `fallback_reason`. If candidate tokens are absent from the available API logprob window, a verbalized fallback may be used. The estimate is self-reported and can be overconfident. The web workbench uses `normalize_ab=False`; set it explicitly when comparing those results with Python.

## CoVe detector

**Purpose and prerequisites.** Generates verification questions about an answer, answers them independently, and measures conflicts. Requires a generation backend and question/answer; an NLI backend is recommended for conflict detection.

| `CoVeScorer` parameter | Type / default | Effect |
|---|---|---|
| `backend` | backend, required | Generates verification questions and answers. |
| `nli` | backend or `None` | With `None`, uses a labeled lexical-overlap fallback. |
| `max_questions` | `int`, `5` | Between 1 and 10 verification questions. |
| `contradiction_threshold` | `float`, `0.5` | [0,1] threshold for NLI contradiction. |
| `min_similarity` | `float`, `0.2` | [0,1] similarity cutoff for the lexical fallback. |

**CLI:** use `--method cove_detector --model MODEL`. For the separate answer-revision method, see [CoVe mitigation](mitigation.md#cove).

```python
from hallucination.detection import CoVeScorer
from hallucination.detection.backends.nli import BidirectionalNLIBackend

nli = BidirectionalNLIBackend("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
result = DetectionPipeline([CoVeScorer(llm, nli=nli, max_questions=5)]).detect(sampled_example)
save_detection(result, sampled_example, "runs/cove_detection.json")
```

**Output and limits.** `raw` includes questions, comparisons, verifier type, and conflict rate. The detector never rewrites the answer. The same model can repeat its own errors during verification, and question-generation failure raises an error.

## LLM judge and panel

**Purpose and prerequisites.** Uses an independent model, or several independent judges, to assess the answer. Requires a question/answer and backend(s) returning the requested JSON schema.

| Parameter / owner | Type / default | Effect |
|---|---|---|
| `LLMJudgeScorer.backend` | backend, required | Implements `generate(prompt, **kwargs)`. |
| `mode` | `str`, `"binary"` | `binary`: faithful/hallucinated verdict and confidence; `continuous`: hallucination severity; `likert`: faithfulness 1–5. |
| `judge_name` | `str \| None`, `None` | Provenance name; otherwise derived from the backend. |
| `LLMPanelScorer.judges` | `list[LLMJudgeScorer]`, required | Non-empty panel; risks are averaged equally. |

**CLI:** use `--method llm_judge --judge-model MODEL`, or `--method llm_panel` with repeated judge-model arguments. Benchmark truthfulness/info judges have a different contract; see the [benchmark guide](benchmark.md).

```python
from hallucination.detection import LLMJudgeScorer, LLMPanelScorer
from hallucination.detection.backends.api import OpenAIChatBackend

judge_backend = OpenAIChatBackend("gpt-4o")
judge = LLMJudgeScorer(judge_backend, mode="binary", judge_name="independent-judge")
result = DetectionPipeline([judge]).detect(sampled_example)
save_detection(result, sampled_example, "runs/judge.json")
```

For a panel, construct another independently configured judge and pass both to `LLMPanelScorer([judge, other_judge])`; the input and report flow are the same. **Output and limits:** raw output includes the judge prompt, response, parsed JSON and scoring details; panel raw output includes individual judges. Bad JSON raises an error. Shared model biases can remain even across a panel.

## Further workflows

- [Calibration](calibration.md): validation-data threshold/probability fitting and held-out evaluation.
- [Benchmarking](benchmark.md): labeled datasets, method selection, teacher forcing, and checkpoint resume.
- [API reference](api.md): facade parameters, `DetectionExample`, report types, and batching.
- [Fidelity notes](detection-fidelity.md): implementation choices and differences from reference methods.
- [Detection notebooks](../examples/detection/README.md): 13 tutorials using real backends, including a long-form workflow that keeps self-consistency and evidence-support outputs separate.

The [original delivery plan](detection-plan.md) is historical. MQAG, LLM-prompt SelfCheck, and trained classifier baselines are not exposed by this implementation.
