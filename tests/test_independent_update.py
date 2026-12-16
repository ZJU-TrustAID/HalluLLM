"""The chapter updater advances only an independent HalluLLM checkout."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CHAPTER = Path(__file__).resolve().parents[1]


def _git(directory: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=directory, check=True, capture_output=True, text=True)


def test_updater_fast_forwards_its_own_repository(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    remote.mkdir()
    _git(remote, "init", "-b", "main")
    _git(remote, "config", "user.name", "Test")
    _git(remote, "config", "user.email", "test@example.org")
    (remote / "scripts").mkdir()
    shutil.copy2(CHAPTER / "scripts" / "one_click_update.py", remote / "scripts" / "one_click_update.py")
    version = remote / "versions.json"
    version.write_text('{"hallullm": "1.0.2"}\n', encoding="utf-8")
    _git(remote, "add", ".")
    _git(remote, "commit", "-m", "initial")
    local = tmp_path / "HalluLLM"
    _git(tmp_path, "clone", "--branch", "main", str(remote), str(local))
    version.write_text('{"hallullm": "1.0.3"}\n', encoding="utf-8")
    _git(remote, "add", ".")
    _git(remote, "commit", "-m", "update")

    fake_modules = tmp_path / "fake-modules"
    pip = fake_modules / "pip"
    pip.mkdir(parents=True)
    (pip / "__init__.py").write_text("")
    (pip / "__main__.py").write_text(
        "import sys, json\nfrom pathlib import Path\n"
        f"Path({str(tmp_path / 'pip-args.json')!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    # Git for Windows may normalize the separators in a local clone URL.
    origin = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=local, text=True).strip()
    assert Path(origin).resolve() == remote.resolve()
    env = dict(os.environ, TRUSTLLM_UPDATE_REMOTE=origin, PYTHONPATH=str(fake_modules))
    env.pop("HUB_EXTRAS", None)
    result = subprocess.run(
        [sys.executable, str(local / "scripts" / "one_click_update.py"), "--report-url", ""],
        cwd=local, capture_output=True, text=True, env=env, check=True,
    )
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["ok"] and payload["updated"]
    assert payload["dependencies_installed"]
    args = json.loads((tmp_path / "pip-args.json").read_text())
    assert args == ["install", "--disable-pip-version-check", "-e",
                    str(local) + "[hf,nli,embeddings,selfcheck-bertscore,openai,datasets,calibration,pca,iti,dataframe]"]
    assert payload["changed"] == [{"component": "hallullm", "from_version": "1.0.2", "to_version": "1.0.3"}]
    assert version.read_text(encoding="utf-8") == '{"hallullm": "1.0.3"}\n'
