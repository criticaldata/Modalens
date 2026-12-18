"""Per-layer "ignored the image" probe (PR-01/02/03).

A small L2-regularized logistic-regression probe is trained at each decoder layer to
predict the causal image-ignoring label (``modalens.trajectory.label_image_ignoring``)
from that layer's residual. If the commitment layer is meaningful, probes there should
dominate the per-layer accuracy curve (PR-02). The probe's probability doubles as a
grounded-abstention trigger: defer the cases it flags as image-ignoring (PR-03).

Self-contained numpy logistic regression (no sklearn) so the core stays dependency-light
and unit-testable without the GPU stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


@dataclass
class LogisticProbe:
    """One layer's probe: standardization + L2 logistic regression, fit by GD."""

    weights: np.ndarray | None = None
    bias: float = 0.0
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        l2: float = 1e-3,
        lr: float = 0.1,
        epochs: int = 500,
    ) -> LogisticProbe:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = (X - self.mean) / self.std
        n, d = Xs.shape
        w = np.zeros(d)
        b = 0.0
        for _ in range(epochs):
            p = _sigmoid(Xs @ w + b)
            grad_w = Xs.T @ (p - y) / n + l2 * w
            grad_b = float(np.mean(p - y))
            w -= lr * grad_w
            b -= lr * grad_b
        self.weights = w
        self.bias = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("probe not fitted")
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.std
        return _sigmoid(Xs @ self.weights + self.bias)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = (self.predict_proba(X) >= 0.5).astype(int)
        return float((pred == np.asarray(y).astype(int)).mean())


@dataclass
class LayerProbes:
    """A probe per layer, plus the per-layer accuracy curve."""

    probes: list  # LogisticProbe | MLPProbe

    @property
    def n_layers(self) -> int:
        return len(self.probes)

    def accuracy_curve(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """X: (n_cases, n_layers, dim). Returns per-layer accuracy (n_layers,)."""
        X = np.asarray(X, dtype=float)
        return np.array([self.probes[li].accuracy(X[:, li, :], y) for li in range(self.n_layers)])

    def best_layer(self, X: np.ndarray, y: np.ndarray) -> int:
        return int(self.accuracy_curve(X, y).argmax())


@dataclass
class MLPProbe:
    """One-hidden-layer MLP probe (ReLU) for the linear-vs-nonlinear sweep (#93 / #183).

    Same standardize → predict_proba interface as :class:`LogisticProbe`. If this
    substantially beats the linear probe, the image-ignoring signal is not linearly
    decodable and a difference-of-means steering direction is unlikely to recover it.
    """

    hidden: int = 64
    weights1: np.ndarray | None = None
    bias1: np.ndarray | None = None
    weights2: np.ndarray | None = None
    bias2: float = 0.0
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        l2: float = 1e-3,
        lr: float = 0.05,
        epochs: int = 400,
    ) -> MLPProbe:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = (X - self.mean) / self.std
        n, d = Xs.shape
        h = int(self.hidden)
        rng = np.random.default_rng(0)
        # Xavier-ish init
        w1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, h))
        b1 = np.zeros(h)
        w2 = rng.normal(0.0, np.sqrt(2.0 / h), size=h)
        b2 = 0.0
        for _ in range(epochs):
            z1 = Xs @ w1 + b1
            h1 = np.maximum(z1, 0.0)
            logits = h1 @ w2 + b2
            p = _sigmoid(logits)
            # dL/dlogit
            dlogit = (p - y) / n
            grad_w2 = h1.T @ dlogit + l2 * w2
            grad_b2 = float(dlogit.sum())
            dh1 = np.outer(dlogit, w2)
            dz1 = dh1 * (z1 > 0)
            grad_w1 = Xs.T @ dz1 + l2 * w1
            grad_b1 = dz1.sum(axis=0)
            w2 -= lr * grad_w2
            b2 -= lr * grad_b2
            w1 -= lr * grad_w1
            b1 -= lr * grad_b1
        self.weights1, self.bias1 = w1, b1
        self.weights2, self.bias2 = w2, b2
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights1 is None or self.weights2 is None:
            raise RuntimeError("probe not fitted")
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.std
        h1 = np.maximum(Xs @ self.weights1 + self.bias1, 0.0)
        return _sigmoid(h1 @ self.weights2 + self.bias2)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = (self.predict_proba(X) >= 0.5).astype(int)
        return float((pred == np.asarray(y).astype(int)).mean())


def fit_layer_probes(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1e-3,
    lr: float = 0.1,
    epochs: int = 500,
    architecture: str = "linear",
    hidden: int = 64,
) -> LayerProbes:
    """Fit one probe per layer. X: (n_cases, n_layers, dim), y: (n_cases,).

    ``architecture`` is ``"linear"`` (default logistic) or ``"mlp"`` (one hidden ReLU
    layer of width ``hidden``) for the #93/#183 capacity sweep.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError(f"X must be (n_cases, n_layers, dim), got {X.shape}")
    n_layers = X.shape[1]
    if architecture == "linear":
        probes = [
            LogisticProbe().fit(X[:, li, :], y, l2=l2, lr=lr, epochs=epochs)
            for li in range(n_layers)
        ]
    elif architecture == "mlp":
        probes = [
            MLPProbe(hidden=hidden).fit(X[:, li, :], y, l2=l2, lr=min(lr, 0.05), epochs=epochs)
            for li in range(n_layers)
        ]
    else:
        raise ValueError(f"unknown architecture {architecture!r}; expected 'linear' or 'mlp'")
    return LayerProbes(probes=probes)


def commitment_layer_dominance(
    accuracy_curve: np.ndarray,
    commitment_layer: int,
    top_k: int = 3,
) -> dict:
    """PR-02: does the probe at the commitment layer dominate the accuracy curve.

    Reports the commitment-layer accuracy, the best layer, and whether the
    commitment layer is within the top-k layers by accuracy (honest either way).
    """
    acc = np.asarray(accuracy_curve, dtype=float)
    order = np.argsort(-acc)  # best first
    rank = int(np.where(order == commitment_layer)[0][0])
    return {
        "commitment_layer": int(commitment_layer),
        "commitment_layer_accuracy": float(acc[commitment_layer]),
        "best_layer": int(acc.argmax()),
        "best_accuracy": float(acc.max()),
        "commitment_layer_rank": rank,  # 0 = best
        "dominates_top_k": rank < top_k,
    }


def abstention_signal(probe: LogisticProbe, X_layer: np.ndarray) -> np.ndarray:
    """PR-03: per-case deferral score = P(image-ignoring). Higher -> defer to clinician."""
    return probe.predict_proba(X_layer)


def patient_grouped_split(
    patient_ids: list[str] | np.ndarray,
    test_fraction: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Patient-level train/test split for probe fitting and abstention eval (EXP-M32 #87).

    MIMIC-CXR has many studies per ``subject_id``, so a case-level random split puts
    different images of the SAME patient on both sides. A probe can then key on
    patient-specific anatomy instead of the grounding signal, inflating every probe and
    AURC number. This groups by ``patient_id`` (the DA-07 adapter sets it to
    ``p<subject_id>``) and assigns whole patients to one side, so no patient is ever split.

    Deterministic given ``seed``. Returns ``(train_idx, test_idx)`` into the original array.
    ``test_fraction`` is approximate: it targets that fraction of PATIENTS (not cases), so
    the case-level fraction varies with how many studies each patient has.

    Guarantees, asserted here rather than left to the caller (this is the leakage guard):
      * no ``patient_id`` appears in both splits;
      * every case is in exactly one split;
      * both splits are non-empty when there are >=2 distinct patients.
    """
    ids = np.asarray(patient_ids, dtype=object)
    if ids.ndim != 1:
        raise ValueError(f"patient_ids must be 1-D, got shape {ids.shape}")
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    unique = np.array(sorted({str(p) for p in ids}), dtype=object)
    if len(unique) < 2:
        raise ValueError(
            f"need >=2 distinct patient_ids for a leakage-free split, got {len(unique)}; "
            "a single-patient pool cannot be split without leaking that patient"
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique))
    n_test = max(1, min(len(unique) - 1, round(test_fraction * len(unique))))
    test_patients = {str(unique[i]) for i in perm[:n_test]}

    is_test = np.array([str(p) in test_patients for p in ids])
    train_idx = np.flatnonzero(~is_test)
    test_idx = np.flatnonzero(is_test)

    # The guard itself: prove no patient bridges the split before returning it.
    train_patients = {str(ids[i]) for i in train_idx}
    eval_patients = {str(ids[i]) for i in test_idx}
    leaked = train_patients & eval_patients
    if leaked:
        raise AssertionError(
            f"patient-level leakage: {len(leaked)} patient_id(s) in both splits, e.g. "
            f"{sorted(leaked)[:3]}"
        )
    if len(train_idx) + len(test_idx) != len(ids):
        raise AssertionError("split does not cover every case exactly once")
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise AssertionError("one split is empty; adjust test_fraction or the patient pool")
    return train_idx, test_idx
