"""Checksummed JSON artifacts written with same-directory atomic replacement."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class ArtifactError(RuntimeError):
    """Base class for explicit local artifact-storage failures."""


class ArtifactNotFoundError(ArtifactError):
    """The exact requested artifact does not exist."""


class CorruptedArtifactError(ArtifactError):
    """An artifact is malformed or its checksum does not match."""


class IncompatibleArtifactError(ArtifactError):
    """An artifact is valid JSON but incompatible with the requested loader."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def write_json_artifact(
    path: Path,
    *,
    artifact_type: str,
    format_version: int,
    payload: dict[str, Any],
    overwrite: bool = True,
) -> None:
    """Atomically write a checksummed artifact, optionally refusing replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    envelope = {
        "artifact_type": artifact_type,
        "format_version": format_version,
        "sha256": digest,
        "payload": payload,
    }
    encoded = _canonical_json(envelope)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def read_json_artifact(
    path: Path,
    *,
    artifact_type: str,
    format_version: int,
) -> dict[str, Any]:
    """Read and validate an artifact envelope and its content checksum."""
    if not path.is_file():
        raise ArtifactNotFoundError(f"artifact does not exist: {path}")
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CorruptedArtifactError(f"cannot read artifact: {path}") from error
    if not isinstance(envelope, dict):
        raise CorruptedArtifactError("artifact envelope must be a JSON object")
    if envelope.get("artifact_type") != artifact_type:
        raise IncompatibleArtifactError("artifact type does not match requested loader")
    if envelope.get("format_version") != format_version:
        raise IncompatibleArtifactError("artifact format version is not supported")
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        raise CorruptedArtifactError("artifact payload must be a JSON object")
    digest = envelope.get("sha256")
    try:
        actual_digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    except (TypeError, ValueError) as error:
        raise CorruptedArtifactError("artifact payload is not canonical JSON") from error
    if not isinstance(digest, str) or digest != actual_digest:
        raise CorruptedArtifactError("artifact checksum does not match its contents")
    return payload
