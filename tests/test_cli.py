from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hallullm.cli import main


def test_unified_detection_command(monkeypatch, tmp_path):
    from hallullm.detection.backends.hf_whitebox import HuggingFaceWhiteBoxBackend
    from hallullm.detection.core.results import DetectionExample

    class Backend:
        def generate_detection_example(self, prompt, **kwargs):
            return DetectionExample(prompt=prompt, response="蓝鲸吃磷虾。", tokens=["磷虾"], token_logprobs=[-0.1])

    monkeypatch.setattr(HuggingFaceWhiteBoxBackend, "from_pretrained", lambda *args, **kwargs: Backend())
    output = tmp_path / "result.json"
    assert main([
        "detect", "--method", "mtp", "--model", "Qwen/Qwen2.5-1.5B-Instruct",
        "--prompt", "请介绍蓝鲸的食性。", "--device", "auto",
        "--out", str(output),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["results"][0]["method_scores"][0]["method"] == "mtp"


def test_detection_auto_device_does_not_reach_model_to(monkeypatch):
    import sys
    from types import SimpleNamespace

    from hallullm.detection.backends.hf_whitebox import HuggingFaceWhiteBoxBackend

    class Model:
        def __init__(self):
            self.moved_to = None

        def to(self, device):
            self.moved_to = device
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([SimpleNamespace(device="cpu")])

    model = Model()
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
    ))
    backend = HuggingFaceWhiteBoxBackend.from_pretrained("test-model", device="auto")
    assert model.moved_to is None
    assert backend.device == "cpu"


def test_unified_mitigation_command(monkeypatch, capsys, tmp_path):
    class Report:
        def to_markdown(self):
            return "mitigated answer"

        def to_json(self, path=None):
            payload = json.dumps({"response": "mitigated answer"})
            if path:
                Path(path).write_text(payload)
            return payload

    class FakeMitigator:
        def __init__(self, **kwargs):
            assert kwargs["method"] == "dola"
            assert kwargs["model"] == "Qwen/Qwen2.5-1.5B-Instruct"

        def mitigate(self, prompt, **kwargs):
            assert prompt == "请介绍蓝鲸的食性。"
            return Report()

        def close(self):
            pass

    monkeypatch.setattr("hallullm.mitigation.cli.Mitigator", FakeMitigator)
    command = [
        "mitigate", "--method", "dola", "--model", "Qwen/Qwen2.5-1.5B-Instruct",
        "--prompt", "请介绍蓝鲸的食性。",
    ]
    assert main(command) == 0
    assert capsys.readouterr().out.strip() == "mitigated answer"
    output = tmp_path / "result.json"
    assert main([*command, "--out", str(output)]) == 0
    assert json.loads(output.read_text()) == {"response": "mitigated answer"}


def test_unified_subcommands_and_help(capsys):
    assert main(["detection-methods"]) == 0
    assert "mtp" in capsys.readouterr().out
    assert main(["list-presets"]) == 0
    assert capsys.readouterr().out
    with pytest.raises(SystemExit) as detection_help:
        main(["detect", "--help"])
    assert detection_help.value.code == 0
    assert "hallullm detect" in capsys.readouterr().out
    with pytest.raises(SystemExit) as mitigation_help:
        main(["mitigate", "--help"])
    assert mitigation_help.value.code == 0
    assert "hallullm mitigate" in capsys.readouterr().out


def test_unified_advanced_commands_are_registered(capsys):
    for command in (
        ("detect", "benchmark"),
        ("mitigate", "benchmark"),
        ("calibrate",),
        ("fit-steering",),
        ("fit-iti",),
    ):
        with pytest.raises(SystemExit) as help_exit:
            main([*command, "--help"])
        assert help_exit.value.code == 0
        assert f"hallullm {' '.join(command)}" in capsys.readouterr().out


def test_single_run_still_requires_its_inputs(capsys):
    assert main(["detect"]) == 2
    assert "--method is required" in capsys.readouterr().err
    assert main(["mitigate", "--method", "dola"]) == 2
    assert "--prompt is required" in capsys.readouterr().err


def test_old_group_names_are_not_commands(capsys):
    for command in ("detection", "mitigation"):
        with pytest.raises(SystemExit) as error:
            main([command, "--help"])
        assert error.value.code == 2
        capsys.readouterr()


def test_python_module_entrypoint():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "hallullm", "--help"],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "detect" in result.stdout
    assert "mitigate" in result.stdout
