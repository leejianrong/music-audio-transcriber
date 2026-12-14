"""Stage cache (MUS-28): a stage's output is addressed by what went into it.

The key hashes the stage name, model id and version, parameters and the content hashes of every
input. Change a transcriber's version and only that stage misses; a downstream stage misses only if
its input bytes actually changed. Entries are immutable files, written atomically, so a crashed run
never leaves a half-written artifact. A local directory cache; a shared cache is out of scope.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def audio_to_bytes(audio: npt.NDArray[np.float32]) -> bytes:
    buf = io.BytesIO()
    np.save(buf, audio, allow_pickle=False)
    return buf.getvalue()


def audio_from_bytes(data: bytes) -> npt.NDArray[np.float32]:
    out = np.load(io.BytesIO(data), allow_pickle=False)
    return np.asarray(out, dtype=np.float32)


@dataclass(frozen=True)
class StageResult:
    data: bytes
    sha256: str  # feed this to the next stage as its input hash
    hit: bool


class StageCache:
    def __init__(self, root: Path) -> None:
        self._root = root

    def key(
        self,
        stage: str,
        model_id: str,
        model_version: str,
        input_hashes: Sequence[str],
        params: Mapping[str, object] | None = None,
    ) -> str:
        spec = {
            "stage": stage,
            "model_id": model_id,
            "model_version": model_version,
            "inputs": list(input_hashes),
            "params": dict(params or {}),
        }
        return sha256_hex(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode())

    def _path(self, key: str) -> Path:
        return self._root / key[:2] / key

    def run(
        self,
        stage: str,
        model_id: str,
        model_version: str,
        input_hashes: Sequence[str],
        compute: Callable[[], bytes],
        params: Mapping[str, object] | None = None,
    ) -> StageResult:
        """Return the cached output for these inputs, or compute, store and return it."""
        path = self._path(self.key(stage, model_id, model_version, input_hashes, params))
        if path.is_file():
            data = path.read_bytes()
            return StageResult(data, sha256_hex(data), hit=True)
        data = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return StageResult(data, sha256_hex(data), hit=False)
