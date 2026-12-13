# Release Process

This repository ships a single distribution, `HalluLLM`, containing
both subpackages (`hallullm.detection`, `hallullm.mitigation`).
Version source: `src/hallullm/_version.py`. Keep `pyproject.toml`,
`chapter.yaml`, `versions.json`, and the web demo version in sync.

Tag scheme: `hallullm-vX.Y.Z` in the independent HalluLLM repository. (The historical
`detection-v0.3.0` / `mitigation-v0.1.0` tags refer to the pre-merge
two-package layout and are kept for history.)

## Pre-release checklist

Run from the repository root (CI runs the same steps on every push):

```bash
python -m ruff check src tests web_demo
python -m pytest tests
```

## Cutting a release

1. Update `__version__` in `src/hallullm/_version.py`, then sync
   `pyproject.toml`, `chapter.yaml`, `versions.json` and `DEMO_VERSION` in `web_demo/server.py`.
2. Move the CHANGELOG section from *Unreleased* to a dated section. The date
   is the day the tag is cut, even if the PyPI upload happens later.
3. Build and validate locally:

   ```bash
   python -m pip install -U build twine
   python -m build            # wheel + sdist
   python -m twine check dist/*
   ```

4. Commit the version bump and changelog, then tag:

   ```bash
   git tag -a hallullm-vX.Y.Z -m "HalluLLM X.Y.Z"
   git push origin main hallullm-vX.Y.Z
   ```

5. Upload to PyPI from a clean tree:

   ```bash
   python -m twine upload dist/*
   ```

   PyPI requires a verified e-mail address on the uploading account and an
   API token (`--username __token__`).

## Notes

- Never publish from a dirty tree, and never publish artifacts built from a
  commit that is not tagged.
- Before the first public upload, confirm the `HalluLLM` name is
  available (or reserved) on PyPI.
