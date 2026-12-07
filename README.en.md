# Hallucination Detection and Mitigation Toolkit

[Chinese version](README.md)

`hallucination-toolkit` accompanies the hallucination chapter of *Trustworthy LLM*. One installation provides two Python packages and two command-line programs:

| Task | Python API | CLI | Purpose |
|---|---|---|---|
| Detection | `hallucination.detection.Detector` | `hallucination-detection` | Assess generation confidence, self-consistency, or evidence support without changing the answer |
| Mitigation | `hallucination.mitigation.Mitigator` | `hallucination-mitigation` | Change generation at inference time, or produce a revised answer after verification |

Detection methods include white-box signals (MTP, LNTP, token entropy, EigenScore, effective rank), black-box signals (exact match, cosine consistency, semantic entropy, SelfCheck), FActScore-style evidence verification, P(True), the CoVe detector, and LLM judges. Mitigation methods include DoLa, CAD, CAA, ITI, and CoVe. See the [detection guide](docs/detection.md) and [mitigation guide](docs/mitigation.md) for inputs, dependencies, and applicability. **Self-consistency does not establish factual correctness**, and mitigation cannot guarantee a correct answer.

## Installation and tests

Python 3.10 or newer is required. Clone the repository, enter the hallucination toolkit directory, and install all runtime and test dependencies:

```bash
git clone https://github.com/ZJU-TrustAID/HalluLLM.git
cd HalluLLM
python -m pip install -e ".[all]"
```

Run the tests with:

```bash
python -m pytest tests
```

## Quick start

The examples below use a real Hugging Face model. The first run may download model weights; you can use a local model directory instead of the model ID.

See the [Python API reference](docs/api.md) for parameter types, defaults, and where to pass them. Method-specific parameters, prerequisites, and examples are in the [detection guide](docs/detection.md#choose-a-method-and-entry-point) and [mitigation guide](docs/mitigation.md#choose-a-method).

### Command-line usage

#### Detection

Assess generation confidence with MTP (minimum token probability):

```bash
# model: model ID or local directory; prompt: input question
hallucination-detection detect --method mtp \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What do blue whales eat?"
```

#### Mitigation

Generate a mitigated answer with DoLa layer-contrast decoding:

```bash
hallucination-mitigation run --method dola \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What do blue whales eat?"
```

For a local model directory, the mitigation command also accepts `--local-files-only`.

### Python API

#### Detection

```python
from hallucination.detection import Detector

detector = Detector(
    method="mtp",  # MTP detection
    model="Qwen/Qwen2.5-1.5B-Instruct",  # Model ID or local directory
)
report = detector.detect("What do blue whales eat?")
report.save("detection_report.json")  # Save complete results as JSON
print(report)  # Display a concise summary
```

Reports contain method scores, risks, and signal types. See the [detection guide](docs/detection.md) for other real backends and result interpretation.

#### Mitigation

```python
from hallucination.mitigation import Mitigator

mitigator = Mitigator(
    method="dola",  # DoLa mitigation
    model="Qwen/Qwen2.5-1.5B-Instruct",  # Model ID or local directory
)
report = mitigator.mitigate("What do blue whales eat?")
report.save("mitigation_report.json")  # Save complete results as JSON
print(report)  # Display a concise summary
```

CAD accepts a `context` argument. CoVe can use an API backend such as `backend="openai"`. See the [mitigation guide](docs/mitigation.md) for method parameters and report formats, and the [validation results](docs/mitigation-validation.md) for measured outcomes.

**Batch evaluation:** The toolkit also evaluates detection and mitigation across datasets, produces aggregate metrics and reports, and supports resumable runs. Use `hallucination-detection benchmark` for detection and `hallucination-mitigation benchmark` for mitigation. See the [benchmark guide](docs/benchmark.md) for data requirements, Python APIs, and complete examples.

**Score calibration:** Fit detection thresholds or probability mappings on labeled validation data and assess calibration on independent data with `hallucination-detection calibrate`. See the [calibration guide](docs/calibration.md) for data requirements and complete examples.

## Supported methods

Use these IDs with the Python `method` parameter or the CLI `--method` option. Each guide explains the required models, auxiliary resources, and method-specific parameters.

### Detection

| Method | Type | `method` value | Usage |
|---|---|---|---|
| MTP (minimum token probability) | White-box | `mtp` | [Guide](docs/detection.md#mtp) |
| LNTP (length-normalized token probability) | White-box | `lntp` | [Guide](docs/detection.md#lntp) |
| Token entropy | White-box | `token_entropy` | [Guide](docs/detection.md#token-entropy) |
| EigenScore | White-box | `eigenscore` | [Guide](docs/detection.md#eigenscore) |
| Effective rank | White-box | `effective_rank` | [Guide](docs/detection.md#effective-rank) |
| Exact-match consistency | Black-box | `exact_match_consistency` | [Guide](docs/detection.md#exact-match-consistency) |
| Cosine consistency | Black-box | `response_cosine_consistency` | [Guide](docs/detection.md#cosine-consistency) |
| Semantic entropy | Black-box | `response_semantic_entropy` | [Guide](docs/detection.md#semantic-entropy) |
| SelfCheck n-gram | Black-box | `selfcheck_ngram` | [Guide](docs/detection.md#selfcheck-n-gram) |
| SelfCheck BERTScore | Black-box | `selfcheck_bertscore` | [Guide](docs/detection.md#selfcheck-bertscore) |
| SelfCheck NLI | Black-box | `selfcheck_nli` | [Guide](docs/detection.md#selfcheck-nli) |
| FActScore-style evidence verification | Black-box | `factscore` | [Guide](docs/detection.md#factscore-style-verification) |
| P(True) self-reported confidence | Black-box | `p_true` | [Guide](docs/detection.md#ptrue) |
| CoVe detection | Black-box | `cove_detector` | [Guide](docs/detection.md#cove-detector) |
| LLM judge | Black-box | `llm_judge` | [Guide](docs/detection.md#llm-judge-and-panel) |
| LLM judge panel | Black-box | `llm_panel` | [Guide](docs/detection.md#llm-judge-and-panel) |

### Mitigation

| Method | `method` value | Usage |
|---|---|---|
| DoLa (layer-contrast decoding) | `dola` | [Guide](docs/mitigation.md#dola) |
| CAD (context-aware decoding) | `cad` | [Guide](docs/mitigation.md#cad) |
| CAA (activation steering) | `caa` | [Guide](docs/mitigation.md#caa) |
| ITI (inference-time intervention) | `iti` | [Guide](docs/mitigation.md#iti) |
| CoVe (verification and revision) | `cove` | [Guide](docs/mitigation.md#cove) |

`cove_detector` assesses conflicts in an answer; `cove` generates a revised answer.

## Repository layout

| Path | Contents |
|---|---|
| `src/hallucination/detection/` | Detection API, methods, backends, evaluation, and calibration |
| `src/hallucination/mitigation/` | Mitigation API, methods, backends, and inference engine |
| `examples/detection/`, `examples/mitigation/` | Tutorials and example data |
| `configs/`, `docs/` | Configuration and detailed documentation |
| `tests/` | Detection, mitigation, and web demo tests |
| `web_demo/` | Standalone web server and frontend |

## Run the web demo

After installing the dependencies above, start the server from the repository root:

```bash
python web_demo/server.py
```

Open <http://127.0.0.1:8765>. The web demo offers two modes that you can switch between on the page:

- **Preset mode**: Explore built-in teaching scenarios and view method steps, results, and visualizations to understand how detection and mitigation work, without loading a model.
- **Live model**: Configure a real model, enter your own questions, select a detection or mitigation method, adjust its parameters, and inspect detection results or compare baseline and mitigated answers.

See [web_demo/README.md](web_demo/README.md) for the two modes and live-backend setup.
