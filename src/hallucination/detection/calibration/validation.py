"""Validation and persistence shared by calibration artifacts."""
import json
import os
from pathlib import Path


def validate_split(split):
    if split is None:  # Legacy artifacts did not record a split.
        return None
    if not isinstance(split, str) or not split.strip():
        raise ValueError('split must be a non-empty string')
    split = split.strip().lower()
    if split == 'test':
        raise ValueError('calibration on the test split is not allowed; fit on validation')
    return split


def write_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary names also avoid collisions between independent writers.
    import tempfile
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(text + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
