"""Per-dataset ingest adapters, one owner each.

Each module exposes ``SPEC`` (name, owner, raw_hint, answer_space) and ``build_manifest``.
The registry maps dataset name -> module so the smoke harness and CLI can find them.

| Dataset      | Owner            | Role                                   |
|--------------|------------------|----------------------------------------|
| mimic-cxr    | @felipeocampoos  | primary spine (ORCD, ready)            |
| probmed      | @PeterLi-jpg     | co-primary (hallucination)             |
| vqa-rad      | @maximinl        | localization testbed                   |
| slake        | @maximinl        | localization testbed (alt)             |
| omnimedvqa   | @sebasmos        | external validity across modalities    |
| medsyn       | @duckyquang      | multi-evidence external validity       |
"""

from __future__ import annotations

from . import medsyn, mimic_cxr, omnimedvqa, probmed, slake, vqarad

REGISTRY = {
    "mimic-cxr": mimic_cxr,
    "probmed": probmed,
    "vqa-rad": vqarad,
    "slake": slake,
    "omnimedvqa": omnimedvqa,
    "medsyn": medsyn,
}


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; one of {sorted(REGISTRY)}")
    return REGISTRY[name]


def owners() -> dict[str, str]:
    """name -> owner github handle."""
    return {n: m.SPEC.owner for n, m in REGISTRY.items()}
