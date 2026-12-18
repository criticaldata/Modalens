"""MODALENS: modality-grounding lens for medical VLMs.

Core (numpy-only): pairing, trajectory, probe, steer, eval, cluster, controls, stats, data, cli
Model wiring (needs the ``models`` / ``nla`` extras, run on the GPU box):
    nla, lens, sae, verbalize, checks, cache
Per-dataset ingest adapters (one owner each): ``modalens.datasets``.
Pipeline contract: ``CONTRIBUTING.md`` §6.
"""

__version__ = "0.0.1"
