"""Shared paths, configuration, class ordering and serialization."""
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Accident_severity"
CLASSES = ("Slight Injury", "Serious Injury", "Fatal Injury")
LABELS = tuple(range(len(CLASSES)))


def atomic_bytes(path: Path, value: bytes) -> None:
    """Publish a complete file with atomic replacement."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        source = Path(temporary.name)
        try:
            temporary.write(value)
            temporary.close()
            source.replace(path)
        finally:
            temporary.close()
            source.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    """Serialize strict JSON."""
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def read_json(path: Path) -> Any:
    """Read JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Run:
    """Keep smoke outputs isolated from full runs."""
    smoke: bool = False

    @property
    def base(self) -> Path:
        return ROOT / "smoke" if self.smoke else ROOT

    @property
    def raw(self) -> Path:
        return ROOT / "data/raw/RTA Dataset.csv"

    def path(self, relative: str) -> Path:
        """Return the path to a run artifact."""
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def config(self, name: str) -> dict:
        """Read a YAML configuration."""
        return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf-8"))

