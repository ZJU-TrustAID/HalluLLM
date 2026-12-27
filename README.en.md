# HalluLLM: Hallucination Detection and Mitigation Toolkit

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[中文版](README.md)

`HalluLLM` is the companion toolkit for Chapter 6, Hallucination Detection and Mitigation, of the open-source textbook *Trustworthy LLM*. It covers a growing set of hallucination detection and mitigation methods. The toolkit offers two ways to use them:

- **Code interface:** Run detection and mitigation methods from the command line or a Python package and save result reports. This is useful for experiment scripts and processing sets of questions.
- **Web demo:** Switch between preset replay and live-model modes in a browser, select methods suited to interactive demonstrations, adjust parameters, and inspect answers and results. This is useful for examining detection signals and intervention steps in specific cases.

Detection methods include white-box signals (MTP, LNTP, token entropy, EigenScore, effective rank), black-box signals (exact match, cosine consistency, semantic entropy, SelfCheck), FActScore-style evidence verification, P(True), the CoVe detector, and LLM judges. Mitigation methods include DoLa, CAD, CAA, ITI, and CoVe. See the [detection guide](docs/detection.md) and [mitigation guide](docs/mitigation.md) for inputs, dependencies, and applicability. Detection scores indicate risk according to their respective signals; mitigation cannot guarantee a correct answer.

## Install the toolkit

One-click updates install dependencies in the running service's Python environment after fetching new code, then restart only on success. Installation failures keep a log in the Git directory (`trustllm-update-dependencies.log`); clicking update again retries installation even without a new commit. The installer has a 30-minute timeout and does not roll back code or partially changed dependencies. The default extras match `setup.sh` and can be overridden with `HUB_EXTRAS`.

The hub can clone and install this chapter on its first launch, or you can clone it separately and run `bash setup.sh`. The standalone frontend starts with `conda run -n hallullm python web_demo/server.py` from the chapter directory. Its update button updates only the HalluLLM Git repository and requires a clean `main` branch.

Model weights and external datasets are not included. By default, standalone runs use this chapter's `models/` and `datasets/` directories; when installed beside `hub/`, they use the shared sibling directories. Set `TRUSTLLM_MODELS_ROOT` and `TRUSTLLM_DATASETS_ROOT` to override them. The ITI dataset field accepts a path relative to the dataset root, such as `truthfulqa/generation/validation-00000-of-00001.parquet`. Small preset replay data remains in this repository.

Python 3.10 or newer and Conda are required. This example clones the repository, creates and activates a Python 3.11 environment, then installs all runtime and test dependencies:

```bash
git clone https://github.com/ZJU-TrustAID/HalluLLM.git
cd HalluLLM
conda create -n hallullm python=3.11 -y
conda activate hallullm
python -m pip install -e ".[all]"
```

## Code interface

After installation, you can call HalluLLM through the CLI or Python API:

| Task | Python API | CLI | Purpose |
|---|---|---|---|
| Detection | `hallullm.detection.Detector` | `hallullm detect` | Assess generation confidence, self-consistency, or evidence support without changing the answer |
| Mitigation | `hallullm.mitigation.Mitigator` | `hallullm mitigate` | Change generation at inference time, or produce a revised answer after verification |

The examples below use a real Hugging Face model. Using a model ID for the first time downloads its weights; you can use a local model directory instead.

### Command-line usage

#### Detection

Assess generation confidence with MTP (minimum token probability):

```bash
# model: model ID or local directory; prompt: input question
# Omitting --device is equivalent to --device auto; use cuda:0 for a GPU
# A .json --out path saves JSON; without --out, only a Markdown report is printed
hallullm detect \
  --method mtp \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What do blue whales eat?" \
  --device auto \
  --out result.json
```

#### Mitigation

Generate a mitigated answer with DoLa layer-contrast decoding:

```bash
hallullm mitigate \
  --method dola \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What do blue whales eat?" \
  --device auto \
  --out result.json
```

### Python API

You can also call HalluLLM directly from Python with `Detector` for detection and `Mitigator` for mitigation.

#### Detection

```python
from hallullm.detection import Detector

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
from hallullm.mitigation import Mitigator

mitigator = Mitigator(
    method="dola",  # DoLa mitigation
    model="Qwen/Qwen2.5-1.5B-Instruct",  # Model ID or local directory
)
report = mitigator.mitigate("What do blue whales eat?")
report.save("mitigation_report.json")  # Save complete results as JSON
print(report)  # Display a concise summary
```

See the [mitigation guide](docs/mitigation.md) for method parameters and report formats.

**Batch evaluation:** The toolkit also evaluates detection and mitigation across datasets, produces aggregate metrics and reports, and supports resumable runs. Use `hallullm detect benchmark` for detection and `hallullm mitigate benchmark` for mitigation. See the [benchmark guide](docs/benchmark.md) for data requirements, Python APIs, and complete examples.

Both benchmark commands use `--dataset` for the input dataset, `--checkpoint` to save resumable progress, and `--out` for the final report. A `.json` output path writes JSON.

**Score calibration:** Fit detection thresholds or probability mappings on labeled validation data and assess calibration on independent data with `hallullm calibrate`. See the [calibration guide](docs/calibration.md) for data requirements and complete examples.

See the [Python API reference](docs/api.md) for parameter types, defaults, and where to pass them. Method-specific parameters, prerequisites, and examples are in the [detection guide](docs/detection.md#choose-a-method-and-entry-point) and [mitigation guide](docs/mitigation.md#choose-a-method).

## Web demo

HalluLLM also provides a web demo for exploring how the toolkit works and seeing its results. After installation, start the server from the toolkit directory:

```bash
python web_demo/server.py
```

Open <http://127.0.0.1:8765>. You can switch between two modes on the page:

- **Preset mode:** Explore built-in teaching scenarios and view method steps, results, and visualizations without loading a model.
- **Live Model:** Configure and call a real model, enter your own questions, select a detection or mitigation method, adjust parameters, and inspect detection results or compare answers before and after mitigation.

See [web_demo/README.md](web_demo/README.md) for both modes and live-backend setup.

## Supported methods

The toolkit covers the following detection and mitigation methods. See the linked guides for required models, auxiliary resources, and method-specific parameters.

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
| `src/hallullm/detection/` | Detection API, methods, backends, evaluation, and calibration |
| `src/hallullm/mitigation/` | Mitigation API, methods, backends, and inference engine |
| `examples/detection/`, `examples/mitigation/` | Tutorials and example data |
| `configs/`, `docs/` | Configuration and detailed documentation |
| `tests/` | Detection, mitigation, and web demo tests |
| `web_demo/` | Standalone web server and frontend |

## License

Unless otherwise noted, the code is distributed under the [Apache License 2.0](LICENSE). Third-party code, models and datasets retain their own licenses. See [NOTICE](NOTICE).
