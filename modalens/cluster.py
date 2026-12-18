"""Failure-taxonomy clustering for NLA verbalizations (NL-02).

The AV (activation verbalizer) returns a plain-language reason for each image-ignoring
case. We embed those reasons (with a reused sentence embedder, passed in as vectors) and
cluster them into a data-driven taxonomy: anchored-on-a-report-phrase, defaulted-to-the-
common-finding, completed-a-template, and whatever else emerges. Cluster labels are then
named by a person or an LLM judge (NL-03).

Self-contained numpy k-means (k-means++ init, deterministic per seed) so the taxonomy step
has no heavy dependency; embeddings come from whatever encoder the pipeline already loads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = [X[int(rng.integers(n))]]
    for _ in range(1, k):
        d2 = np.min([((X - c) ** 2).sum(axis=1) for c in centers], axis=0)
        total = d2.sum()
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(X[int(rng.choice(n, p=probs))])
    return np.stack(centers)


@dataclass(frozen=True)
class Clustering:
    labels: np.ndarray       # (n,) cluster id per verbalization
    centers: np.ndarray      # (k, dim)
    inertia: float

    def sizes(self) -> dict[int, int]:
        u, c = np.unique(self.labels, return_counts=True)
        return {int(k): int(v) for k, v in zip(u, c)}


def kmeans(
    embeddings: np.ndarray,
    k: int,
    seed: int = 0,
    max_iter: int = 100,
) -> Clustering:
    """Cluster verbalization embeddings into ``k`` failure-mode groups."""
    X = np.asarray(embeddings, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"embeddings must be (n, dim), got {X.shape}")
    if k < 1 or k > X.shape[0]:
        raise ValueError("k must be in [1, n_samples]")
    rng = np.random.default_rng(seed)
    centers = _kmeans_pp_init(X, k, rng)
    labels = np.zeros(X.shape[0], dtype=int)
    for _ in range(max_iter):
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            labels = new_labels
            break
        labels = new_labels
        for j in range(k):
            members = X[labels == j]
            if members.size:
                centers[j] = members.mean(axis=0)
    inertia = float(sum(((X[labels == j] - centers[j]) ** 2).sum() for j in range(k)))
    return Clustering(labels=labels, centers=centers, inertia=inertia)


def choose_k(embeddings: np.ndarray, k_range: range, seed: int = 0) -> dict[int, float]:
    """Inertia per k, for a quick elbow check when the number of failure modes is unknown."""
    return {k: kmeans(embeddings, k, seed=seed).inertia for k in k_range}
