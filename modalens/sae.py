"""SAE fallback wrapper (RE-05).

If NLA verbalizes garbage on MedGemma, we fall back to a sparse autoencoder at the
commitment layer to name the modality-commitment direction. We reuse an off-the-shelf
SAE trainer rather than writing one; this module is the thin adapter that trains an SAE
on cached residuals and exposes the feature activations the taxonomy step clusters.

Needs torch (the ``models`` extra); runs on the GPU box.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SAEFallback:
    """Thin handle around a trained sparse autoencoder for one layer."""

    model: object
    layer: int

    @classmethod
    def train(
        cls,
        residuals: np.ndarray,
        layer: int,
        n_features: int = 16384,
        l1: float = 1e-3,
        steps: int = 20000,
    ) -> SAEFallback:
        """Train an off-the-shelf SAE on cached residuals at ``layer``.

        Delegates to a reused SAE trainer (e.g. ``sae_lens`` / ``dictionary_learning``);
        wired here as the single call site so the rest of MODALENS stays trainer-agnostic.
        """
        from sae_lens import SAETrainer  # reused SAE library

        trainer = SAETrainer(d_in=residuals.shape[1], n_features=n_features, l1=l1)
        model = trainer.fit(np.asarray(residuals, dtype="float32"), steps=steps)
        return cls(model=model, layer=layer)

    def features(self, residuals: np.ndarray) -> np.ndarray:
        """Return sparse feature activations for the given residuals."""
        return self.model.encode(np.asarray(residuals, dtype="float32"))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        self.model.save(str(out))
        return out
