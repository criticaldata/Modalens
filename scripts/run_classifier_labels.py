#!/usr/bin/env python3
"""Independent image-level labels for every image shown in the MIMIC-CXR image swap.

A chest X-ray classifier that never read a MIMIC-CXR report scores each of the 3,300
distinct images that appear in either role of the 3,199 test pairs (source or
substitute). The scores are a SURROGATE for the human reader study running in parallel,
not a replacement for it: a classifier is a second machine, not a radiologist, and the
paper must say so wherever these labels are used.

Classifier. torchxrayvision (Cohen et al., 2022) DenseNet-121 at 224 px. The default
weights, ``densenet121-res224-chex``, were trained on CheXpert (Stanford) only, so they
saw neither MIMIC-CXR images nor the CheXpert-labeler output on MIMIC-CXR reports that the
paper's report-derived labels come from. ``densenet121-res224-all`` (NIH, PadChest,
CheXpert, MIMIC-CXR, Google, OpenI, RSNA) is also accepted for a sensitivity run but is
NOT independent of MIMIC-CXR and must not be the headline surrogate.

Preprocessing is the library's own recipe, unchanged: 8-bit JPEG read as grayscale,
``xrv.utils.normalize(img, 255)`` to [-1024, 1024], ``XRayCenterCrop`` on the long
dimension, ``XRayResizer(224)`` (skimage, anti-aliased). No other normalisation.

Outputs. The model's forward pass returns, per pathology, the sigmoid output re-scaled by
``op_norm`` so that the weights' own operating point maps to 0.5 (below the threshold the
score is linear on [0, 0.5], above it on [0.5, 1]). That re-scaled score is the
``<pathology>`` column and is what the 0.5 rule in ``summarize_classifier_labels.py`` is
applied to; the un-scaled sigmoid is kept beside it as ``raw_<pathology>``. Pathologies
the weights were not trained on (empty label in the library's table) are dropped. Only the
DICOM id (the file stem) and the scores are written: no path, no report, no label.

Usage (CPU, 8 cores, about 15 minutes for 3,300 images)::

    PYTHONPATH=$WORK/clf-weights/site:$PYTHONPATH \\
    python scripts/run_classifier_labels.py --out-dir results/mimic-cxr/<run>/metrics
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")

TRAINING_DATA = {
    "densenet121-res224-chex": "CheXpert (Stanford) only; no MIMIC-CXR images or reports",
    "densenet121-res224-nih": "NIH ChestX-ray14 only; no MIMIC-CXR images or reports",
    "densenet121-res224-pc": "PadChest only; no MIMIC-CXR images or reports",
    "densenet121-res224-all": ("NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR (CheXpert "
                               "labels), Google, OpenI, RSNA; NOT independent of MIMIC-CXR"),
    "densenet121-res224-mimic_ch": "MIMIC-CXR with CheXpert labels; NOT independent",
    "densenet121-res224-mimic_nb": "MIMIC-CXR with NegBio labels; NOT independent",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def distinct_images(pairs_path: Path) -> list[tuple[str, str]]:
    """(dicom id, path) for every image in either role, sorted by dicom id."""
    pairs = json.loads(pairs_path.read_text())
    seen: dict[str, str] = {}
    for p in pairs:
        for key in ("concordant_image_id", "discordant_image_id"):
            path = p[key]
            dicom = Path(path).stem
            if dicom in seen and seen[dicom] != path:
                raise SystemExit(f"dicom id {dicom} maps to two paths")
            seen[dicom] = path
    return sorted(seen.items())


_XRV = None


def _preprocess(item: tuple[str, str]) -> tuple[str, np.ndarray, tuple[int, int]]:
    """The library's own recipe, one image, in a worker process."""
    global _XRV
    if _XRV is None:
        import torchxrayvision as xrv  # noqa: WPS433, imported lazily in each worker
        _XRV = xrv
    from PIL import Image

    dicom, path = item
    with Image.open(path) as im:
        size = im.size
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr.mean(2)
    arr = _XRV.utils.normalize(arr.astype(np.float32), 255)[None, ...]
    arr = _XRV.datasets.XRayCenterCrop()(arr)
    arr = _XRV.datasets.XRayResizer(224)(arr)
    return dicom, arr.astype(np.float32), size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=WORK / "pairs" / "mimic_test.json")
    ap.add_argument("--weights", default="densenet121-res224-chex",
                    choices=sorted(TRAINING_DATA))
    ap.add_argument("--cache-dir", type=Path, default=WORK / "clf-weights",
                    help="where torchxrayvision stores the downloaded weights")
    ap.add_argument("--preprocessed", type=Path, default=None,
                    help="optional .npz cache of the 224 px inputs (written if absent, "
                         "read if present) so a second weights run skips the JPEG decode")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8, help="torch intra-op threads")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images only")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    import torch
    import torchxrayvision as xrv

    torch.set_num_threads(args.threads)
    started = datetime.now(timezone.utc)
    t0 = time.time()

    images = distinct_images(args.pairs)
    if args.limit:
        images = images[: args.limit]
    dicoms = [d for d, _ in images]
    print(f"{len(images)} distinct images from {args.pairs}", flush=True)

    # ---- inputs, the library's own preprocessing, cached across weights runs
    inputs = None
    sizes = None
    if args.preprocessed and args.preprocessed.is_file():
        z = np.load(args.preprocessed)
        if [str(d) for d in z["dicom_ids"]] == dicoms:
            inputs, sizes = z["inputs"], z["sizes"]
            print(f"read preprocessed inputs from {args.preprocessed}", flush=True)
    if inputs is None:
        t1 = time.time()
        with get_context("fork").Pool(args.workers) as pool:
            out = pool.map(_preprocess, images, chunksize=8)
        assert [d for d, _, _ in out] == dicoms
        inputs = np.stack([a for _, a, _ in out]).astype(np.float32)
        sizes = np.asarray([s for _, _, s in out], dtype=np.int64)
        print(f"preprocessed {len(out)} images in {time.time() - t1:.1f}s "
              f"on {args.workers} workers", flush=True)
        if args.preprocessed:
            args.preprocessed.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.preprocessed, dicom_ids=np.asarray(dicoms), inputs=inputs, sizes=sizes)
    lo, hi = float(inputs.min()), float(inputs.max())
    if lo < -1025 or hi > 1025 or hi < 255:
        raise SystemExit(f"inputs out of the library's expected range: [{lo}, {hi}]")

    # ---- model
    model = xrv.models.DenseNet(weights=args.weights, cache_dir=str(args.cache_dir))
    model.eval()
    weights_file = Path(model.weights_filename_local)
    keep = [k for k, name in enumerate(model.pathologies) if name]
    names = [model.pathologies[k] for k in keep]
    op_threshs = model.op_threshs.detach().cpu().numpy()
    print(f"weights {args.weights} -> {weights_file.name}; {len(names)} trained "
          f"pathologies: {names}", flush=True)

    # ---- forward: raw sigmoid and the library's op_norm re-scaling, both kept
    raw_all, norm_all = [], []
    t1 = time.time()
    with torch.no_grad():
        for b in range(0, len(dicoms), args.batch_size):
            x = torch.from_numpy(inputs[b: b + args.batch_size])
            logits = model.classifier(model.features2(x))
            raw = torch.sigmoid(logits)
            norm = xrv.models.op_norm(raw, model.op_threshs)
            if b == 0:  # the split forward must equal the library's own forward
                ref = model(x)
                if not torch.allclose(ref[:, keep], norm[:, keep], atol=1e-5):
                    raise SystemExit("op_norm path differs from model.forward")
            raw_all.append(raw[:, keep].numpy())
            norm_all.append(norm[:, keep].numpy())
    raw_all = np.concatenate(raw_all)
    norm_all = np.concatenate(norm_all)
    print(f"scored {len(dicoms)} images in {time.time() - t1:.1f}s on {args.threads} threads",
          flush=True)

    # ---- outputs: dicom id and scores only
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.weights == "densenet121-res224-chex" else f"_{args.weights.split('-')[-1]}"
    probs_path = args.out_dir / f"classifier_probs{suffix}.csv"
    with probs_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dicom_id"] + names + [f"raw_{n}" for n in names])
        for i, d in enumerate(dicoms):
            w.writerow([d] + [f"{v:.6f}" for v in norm_all[i]] + [f"{v:.6f}" for v in raw_all[i]])
    finished = datetime.now(timezone.utc)
    meta = {
        "weights": args.weights,
        "weights_file": str(weights_file),
        "weights_sha256": sha256_file(weights_file),
        "weights_size_bytes": weights_file.stat().st_size,
        "training_data": TRAINING_DATA[args.weights],
        "library": f"torchxrayvision {xrv.__version__}",
        "torch": torch.__version__,
        "pathologies": names,
        "op_threshs": {n: float(op_threshs[k]) for n, k in zip(names, keep)},
        "preprocessing": ("PIL grayscale read, xrv.utils.normalize(img, 255) to [-1024, 1024], "
                          "XRayCenterCrop, XRayResizer(224) skimage; the library's native recipe"),
        "score_columns": ("<pathology>: sigmoid re-scaled by op_norm so the weights' operating "
                          "point is 0.5; raw_<pathology>: un-scaled sigmoid"),
        "n_images": len(dicoms),
        "n_pairs": len(json.loads(args.pairs.read_text())),
        "pairs": str(args.pairs),
        "pairs_sha256": sha256_file(args.pairs),
        "input_range": [lo, hi],
        "original_size_min": [int(v) for v in sizes.min(0)],
        "original_size_max": [int(v) for v in sizes.max(0)],
        "threads": args.threads,
        "workers": args.workers,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 1),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
        "python": sys.version.split()[0],
        "mean_score": {n: float(norm_all[:, j].mean()) for j, n in enumerate(names)},
        "frac_above_0p5": {n: float((norm_all[:, j] >= 0.5).mean()) for j, n in enumerate(names)},
    }
    (args.out_dir / f"classifier_run{suffix}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {probs_path} and classifier_run{suffix}.json in {meta['elapsed_s']}s")


if __name__ == "__main__":
    main()
