"""Atomic, configuration-bound JSON checkpoints for sequential benchmarks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class Checkpoint:
    def __init__(self, path, *, config, records, resume=False):
        if resume and path is None:
            raise ValueError('resume requires a checkpoint path')
        self.path = Path(path) if path else None
        identity = json.dumps({'config': config, 'records': records}, sort_keys=True, ensure_ascii=False, allow_nan=False)
        self.digest = hashlib.sha256(identity.encode()).hexdigest()
        self.items: dict[str, Any] = {}
        if self.path and self.path.exists():
            if not resume:
                raise ValueError('checkpoint exists; use --resume or a new path')
            data = json.loads(self.path.read_text())
            if data.get('version') != 1 or data.get('digest') != self.digest:
                raise ValueError('checkpoint does not match dataset/configuration')
            self.items = data['items']
        elif resume:
            raise ValueError('checkpoint does not exist')
        else:
            self._write()

    def get(self, index):
        return self.items.get(str(index))

    def put(self, index, value):
        self.items[str(index)] = value
        self._write()

    def _write(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + '.tmp')
            with temp.open('w', encoding='utf-8') as stream:
                json.dump({'version': 1, 'digest': self.digest, 'items': self.items}, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)


def cli_config(args):
    config = {k: v for k, v in vars(args).items()
              if k not in {'func', 'resume', 'checkpoint', 'out', 'out_prefix', 'format'}}
    fingerprints = {}
    for key in ('model', 'judge_model', 'nli_model', 'embedding_model', 'steering', 'probe', 'calibrator'):
        value = config.get(key)
        if not value:
            continue
        path = Path(value)
        if path.is_file():
            fingerprints[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        elif path.is_dir():
            fingerprints[key] = [(str(file.relative_to(path)), file.stat().st_size, file.stat().st_mtime_ns)
                                 for file in sorted(path.rglob('*')) if file.is_file()]
    config['local_files'] = fingerprints
    return config
