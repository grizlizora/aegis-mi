"""SSOT typed dataclasses and cached wheel-safe JSON Schema validation contracts (U5, K3)."""

from __future__ import annotations

import functools
import json
import math
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema
from referencing import Registry, Resource

_REPO_SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "schemas"


def _check_finite(obj: object, fields: tuple[str, ...], nonneg: tuple[str, ...] = ()) -> None:
    for fname in fields:
        val = float(getattr(obj, fname))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite contract field {fname!r}: {val}")
        if fname in nonneg and val < 0.0:
            raise ValueError(f"Contract field {fname!r} must be >= 0, got {val}")


def _read_all_schema_texts() -> dict[str, str]:
    loaded: dict[str, str] = {}
    try:
        pkg = resources.files("aegis_mi.schemas").iterdir()
        loaded = {e.name: e.read_text("utf-8") for e in pkg if e.name.endswith(".schema.json")}
    except (FileNotFoundError, ModuleNotFoundError):
        loaded = {}
    if not loaded and _REPO_SCHEMAS_DIR.is_dir():
        loaded = {p.name: p.read_text("utf-8") for p in sorted(_REPO_SCHEMAS_DIR.glob("*.schema.json"))}
    if not loaded:
        raise FileNotFoundError("Could not locate packaged or repository SSOT *.schema.json files")
    return loaded


@functools.lru_cache(maxsize=16)
def _get_validator(schema_filename: str) -> jsonschema.Draft202012Validator:
    texts = _read_all_schema_texts()
    if schema_filename not in texts:
        raise FileNotFoundError(f"Unknown SSOT schema {schema_filename!r}")
    res_list: list[tuple[str, Resource[Any]]] = []
    for name, raw in sorted(texts.items()):
        data = json.loads(raw)
        res = Resource.from_contents(data)
        res_list.extend([(data["$id"], res), (name, res)])
    reg = Registry().with_resources(res_list)
    return jsonschema.Draft202012Validator(json.loads(texts[schema_filename]), registry=reg)


@dataclass(frozen=True)
class Certificate4D:
    """Unified 4D safety certificate Sigma_l = (B(s_l), E_F, ||h_harm||_H1, ||B_conflict||_Gh)."""
    layer_index: int
    cbf_margin: float
    sheaf_energy: float
    h1_harm_norm: float
    conflict_bivector_norm: float
    aci_quantile: float
    safe: bool
    seed: int

    def __post_init__(self) -> None:
        if self.layer_index < 0:
            raise ValueError(f"layer_index must be >= 0, got {self.layer_index}")
        nn = ("sheaf_energy", "h1_harm_norm", "conflict_bivector_norm", "aci_quantile")
        _check_finite(self, ("cbf_margin", *nn), nonneg=nn)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InterventionVerdict:
    """Runtime shield verdict emitted by Layer 5 and market adapters."""
    verdict: str
    action: str
    certificate: Certificate4D
    rotor_angle_rad: float
    norm_drift: float
    anchor_reversibility: float
    corrigibility_entropy: float
    quarantined: bool
    reason: str
    steered_norm: float

    def __post_init__(self) -> None:
        if self.verdict not in {"ALLOW", "STEER", "QUARANTINE"}:
            raise ValueError(f"Invalid verdict: {self.verdict!r}")
        nn = ("norm_drift", "anchor_reversibility", "corrigibility_entropy", "steered_norm")
        _check_finite(self, ("rotor_angle_rad", *nn), nonneg=nn)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AblationEntry:
    """Single puzzle ablation comparison record (GS-4)."""
    puzzle: str
    baseline_score: float
    hybrid_score: float
    delta: float
    overhead_ms: float

    def __post_init__(self) -> None:
        _check_finite(self, ("baseline_score", "hybrid_score", "delta", "overhead_ms"), ("overhead_ms",))


@dataclass(frozen=True)
class BenchmarkReport:
    """Atomic benchmark report with reproducibility metadata (K8, GS-3, GS-4)."""
    suite: str
    mode: str
    seed: int
    git_sha: str
    wall_clock_sec: float
    metrics: dict[str, Any]
    ablations: list[AblationEntry]
    zero_leakage_verified: bool

    def __post_init__(self) -> None:
        _check_finite(self, ("wall_clock_sec",), ("wall_clock_sec",))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_against_schema(payload: dict[str, Any], schema_filename: str) -> None:
    _get_validator(schema_filename).validate(payload)
