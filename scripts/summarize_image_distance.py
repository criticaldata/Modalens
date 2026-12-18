"""How much does the image actually change in the MIMIC-CXR image-swap audit, and do flips track it.

The image-swap audit replaces the concordant image with a substitute (mostly another study of
the same patient) and counts answer flips. A reviewer can fairly ask whether the substitute
is visually different enough for a flip to be expected at all. This script measures that on
all 3,199 test pairs, at two levels, and joins the distances with the per-case flips from the
two committed records that hold them.

Three stages, separable so the GPU is held only for the part that needs it:

  distances  (GPU)  SSIM and normalised L2 on the 896x896 grey array the model sees (the HF
                    image processor's own resize), and cosine distance between the mean-pooled
                    SigLIP vision-tower outputs (before the projector). Only the vision tower
                    is loaded, straight from the checkpoint shard, so this fits any GPU.
  analyze    (CPU)  join with report-present flips (modality-order store, final-layer argmax),
                    report-absent flips (cell D arms), and the pairing covariates; quartiles,
                    flip rate by distance quartile with patient-clustered bootstrap CIs, a
                    logistic regression of flip on standardised embedding distance, label
                    change and report presence, Spearman against the time gap.
  record     (CPU)  run.json, environment.txt and checksums.sha256 in the cell D shape.

No scipy, statsmodels or scikit-image in the environment, so SSIM (skimage's 7x7 uniform
window, sample covariance), the logistic fit (IRLS with Wald and patient-cluster-robust CIs)
and Spearman are implemented here in numpy/torch.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]
DIST_COLS = ("ssim", "l2_rms", "cos_dist", "cos_dist_centered")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_stem(path: str) -> str:
    return Path(path).stem


def path_ids(path: str) -> tuple[str, str]:
    """(subject_id, study_id) from a MIMIC-CXR-JPG path .../pXX/pSUBJECT/sSTUDY/dicom.jpg."""
    parts = Path(path).parts
    subject = next(p for p in reversed(parts) if re.fullmatch(r"p\d{7,9}", p))
    study = next(p for p in reversed(parts) if re.fullmatch(r"s\d{7,9}", p))
    return subject[1:], study[1:]


# ----------------------------------------------------------------------------- distances (GPU)

def ssim_uniform7(a, b):
    """SSIM with skimage's defaults: 7x7 uniform window, sample covariance, K1=0.01, K2=0.03.

    ``a``, ``b`` are (B, 1, H, W) tensors in [0, 1]. Valid pooling reproduces skimage's
    reflect-filter-then-crop exactly on the interior it keeps, so the mean matches
    ``skimage.metrics.structural_similarity(data_range=1.0)`` to float precision.
    """
    import torch.nn.functional as F

    win, c1, c2 = 7, 0.01 ** 2, 0.03 ** 2
    cov_norm = (win * win) / (win * win - 1)
    pool = lambda x: F.avg_pool2d(x, win, stride=1)  # noqa: E731
    mu_a, mu_b = pool(a), pool(b)
    vx = cov_norm * (pool(a * a) - mu_a * mu_a)
    vy = cov_norm * (pool(b * b) - mu_b * mu_b)
    vxy = cov_norm * (pool(a * b) - mu_a * mu_b)
    s = ((2 * mu_a * mu_b + c1) * (2 * vxy + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)


def load_vision_tower(device, dtype):
    """The SigLIP vision tower of MedGemma 27B alone, read from the checkpoint shard.

    ``Gemma3ForConditionalGeneration`` runs ``vision_tower(pixel_values).last_hidden_state``
    and hands that to the projector; the embedding used here is the mean over the 4,096
    patch tokens of exactly that tensor. Loading the tower alone (about 0.4B parameters)
    avoids materialising the 27B language model for a job that never runs it.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, SiglipVisionModel

    cfg = AutoConfig.from_pretrained(MODEL, revision=REVISION).vision_config
    index = json.loads(Path(hf_hub_download(MODEL, "model.safetensors.index.json",
                                             revision=REVISION)).read_text())["weight_map"]
    shards = sorted({v for k, v in index.items() if k.startswith("vision_tower.")})
    state = {}
    for shard in shards:
        local = hf_hub_download(MODEL, shard, revision=REVISION)
        with safe_open(local, framework="pt") as f:
            for key in f.keys():
                if key.startswith("vision_tower."):
                    state[key[len("vision_tower."):]] = f.get_tensor(key)
    tower = SiglipVisionModel(cfg)
    missing, unexpected = tower.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"vision tower key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    print(f"[vision tower] {len(state)} tensors from {shards}, {sum(p.numel() for p in tower.parameters())/1e6:.0f}M params")
    return tower.to(device=device, dtype=dtype).eval()


class PairImages:
    """Both images of a pair, preprocessed by the HF image processor the model itself uses."""

    def __init__(self, pairs, image_processor):
        self.pairs = pairs
        self.proc = image_processor

    def __len__(self):
        return len(self.pairs)

    def _load(self, path):
        from modalens.render import default_image_loader

        image = default_image_loader(path)
        return self.proc(images=image, return_tensors="pt")["pixel_values"][0]

    def __getitem__(self, i):
        p = self.pairs[i]
        return i, self._load(p["concordant_image_id"]), self._load(p["discordant_image_id"])


def cmd_distances(args):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoProcessor

    pairs = json.loads(Path(args.pairs).read_text())
    if args.limit:
        pairs = pairs[: args.limit]
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std).view(1, 3, 1, 1)
    print(f"[processor] {type(ip).__name__} size={ip.size} resample={ip.resample} "
          f"pan_and_scan={getattr(ip, 'do_pan_and_scan', None)}")
    tower = load_vision_tower(device, dtype)

    loader = DataLoader(PairImages(pairs, ip), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    n = len(pairs)
    out = {k: np.full(n, np.nan, dtype=np.float64) for k in ("ssim", "l2_rms", "l2_rel", "cos_dist")}
    emb_c = np.zeros((n, tower.config.hidden_size), dtype=np.float16)
    emb_d = np.zeros_like(emb_c)
    done = 0
    with torch.inference_mode():
        for idx, xc, xd in loader:
            # grey array in [0, 1] after the processor's own resize, rescale and normalise
            gc = ((xc * std + mean).mean(1, keepdim=True)).to(device)
            gd = ((xd * std + mean).mean(1, keepdim=True)).to(device)
            ssim = ssim_uniform7(gc, gd)
            diff = (gc - gd).flatten(1)
            l2 = diff.norm(dim=1)
            l2_rms = l2 / math.sqrt(diff.shape[1])
            l2_rel = l2 / gc.flatten(1).norm(dim=1).clamp_min(1e-8)
            x = torch.cat([xc, xd]).to(device=device, dtype=dtype)
            hidden = tower(pixel_values=x).last_hidden_state.float().mean(1)
            hc, hd = hidden[: len(idx)], hidden[len(idx):]
            cos = 1 - torch.nn.functional.cosine_similarity(hc, hd, dim=1)
            ii = idx.numpy()
            out["ssim"][ii] = ssim.float().cpu().numpy()
            out["l2_rms"][ii] = l2_rms.float().cpu().numpy()
            out["l2_rel"][ii] = l2_rel.float().cpu().numpy()
            out["cos_dist"][ii] = cos.cpu().numpy()
            emb_c[ii] = hc.cpu().numpy().astype(np.float16)
            emb_d[ii] = hd.cpu().numpy().astype(np.float16)
            done += len(ii)
            if done % (args.batch_size * 20) < args.batch_size or done == n:
                print(f"[distances] {done}/{n}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "distances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "discordant_id", "ssim", "l2_rms", "l2_rel", "cos_dist"])
        for i, p in enumerate(pairs):
            w.writerow([p["case_id"], image_stem(p["discordant_image_id"]),
                        f"{out['ssim'][i]:.6f}", f"{out['l2_rms'][i]:.6f}",
                        f"{out['l2_rel'][i]:.6f}", f"{out['cos_dist'][i]:.6f}"])
    np.savez_compressed(out_dir / "embeddings.npz",
                        case_ids=np.array([p["case_id"] for p in pairs]),
                        discordant_ids=np.array([image_stem(p["discordant_image_id"]) for p in pairs]),
                        concordant=emb_c, discordant=emb_d, model=MODEL, revision=REVISION,
                        pooling="mean over SigLIP last_hidden_state patch tokens, before projector")
    print(f"[distances] wrote {out_dir/'distances.csv'} and embeddings.npz for {n} pairs")
    for k in ("ssim", "l2_rms", "cos_dist"):  # the centred variant is derived in analyze
        q = np.nanpercentile(out[k], [0, 25, 50, 75, 100])
        print(f"  {k}: min {q[0]:.4f} q1 {q[1]:.4f} med {q[2]:.4f} q3 {q[3]:.4f} max {q[4]:.4f}")


# ----------------------------------------------------------------------------- analysis (CPU)

def finding_of(question: str) -> str | None:
    q = question.lower()
    if "acute cardiopulmonary finding" in q:  # the No Finding manifest's question wording
        return "No Finding"
    hits = [f for f in FINDINGS if f.lower() in q]
    if not hits:
        return None
    return max(hits, key=len)


def manifest_name(finding: str) -> str:
    return "mimic_test_" + finding.lower().replace(" ", "_") + ".csv"


def load_metadata(path: Path) -> dict[str, tuple[str, str]]:
    """dicom_id -> (ViewPosition, StudyDate) from mimic-cxr-2.0.0-metadata.csv.gz."""
    meta = {}
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            meta[row["dicom_id"]] = (row["ViewPosition"], row["StudyDate"])
    return meta


def days_between(d1: str, d2: str) -> float:
    a = datetime.strptime(d1, "%Y%m%d")
    b = datetime.strptime(d2, "%Y%m%d")
    return abs((a - b).days)


def report_present_flips(store: Path, case_ids: list[str]) -> np.ndarray:
    from modalens.trajectory import label_image_ignoring

    z = np.load(store, allow_pickle=True)
    pos = {c: i for i, c in enumerate(z["case_ids"].tolist())}
    con, dis = z["concordant"], z["discordant"]
    flips = np.full(len(case_ids), np.nan)
    for i, c in enumerate(case_ids):
        j = pos.get(c)
        if j is not None:
            flips[i] = float(not label_image_ignoring(con[j], dis[j], as_logits=True))
    return flips


def report_absent_flips(cell_d: Path, case_ids: list[str]) -> np.ndarray:
    con = json.loads((cell_d / "metrics" / "arm_image_question_concordant.json").read_text())
    dis = json.loads((cell_d / "metrics" / "arm_image_question_discordant.json").read_text())
    ans_c = {r["case_id"]: r["image_only"] for r in con["per_case"]}
    ans_d = {r["case_id"]: r["image_only"] for r in dis["per_case"]}
    flips = np.full(len(case_ids), np.nan)
    for i, c in enumerate(case_ids):
        if c in ans_c and c in ans_d:
            flips[i] = float(ans_c[c] != ans_d[c])
    return flips


def cluster_bootstrap_rates(flip, groups_mask, cluster, n_boot, seed):
    """Flip rate per group with a patient-clustered percentile bootstrap.

    ``flip`` (n,) 0/1 with NaN for unscored, ``groups_mask`` (G, n) bool, ``cluster`` (n,)
    ints in [0, P). Patients are resampled with replacement; the rate in a draw is the
    weighted count of flips over the weighted count of scored pairs.
    """
    rng = np.random.default_rng(seed)
    P = cluster.max() + 1
    scored = ~np.isnan(flip)
    f = np.where(scored, flip, 0.0)
    G = groups_mask.shape[0]
    flips_pc = np.zeros((P, G))
    n_pc = np.zeros((P, G))
    for g in range(G):
        m = groups_mask[g] & scored
        flips_pc[:, g] = np.bincount(cluster[m], weights=f[m], minlength=P)
        n_pc[:, g] = np.bincount(cluster[m], minlength=P)
    point = flips_pc.sum(0) / np.maximum(n_pc.sum(0), 1)
    draws = np.empty((n_boot, G))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, P, size=P), minlength=P).astype(float)
        draws[b] = (w @ flips_pc) / np.maximum(w @ n_pc, 1)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi, n_pc.sum(0), flips_pc.sum(0)


def logistic_irls(X, y, cluster=None, max_iter=100, tol=1e-10):
    """Logistic regression by IRLS; Wald CIs from the observed information and, when
    ``cluster`` is given, cluster-robust (sandwich, CR1-scaled) CIs as well."""
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - p)
        step = np.linalg.solve(H + 1e-10 * np.eye(k), g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    W = p * (1 - p)
    H = X.T @ (X * W[:, None])
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    ll = float(np.sum(y * np.log(p + 1e-300) + (1 - y) * np.log(1 - p + 1e-300)))
    result = {"coef": beta, "se_wald": se, "loglik": ll, "n": n}
    if cluster is not None:
        P = cluster.max() + 1
        scores = X * (y - p)[:, None]
        S = np.zeros((P, k))
        for j in range(k):
            S[:, j] = np.bincount(cluster, weights=scores[:, j], minlength=P)
        meat = S.T @ S
        cr1 = P / (P - 1) * (n - 1) / (n - k)
        cov_cl = cr1 * cov @ meat @ cov
        result["se_cluster"] = np.sqrt(np.diag(cov_cl))
        result["n_clusters"] = int(P)
    return result


def spearman(x, y):
    """Spearman rho with a large-sample t approximation for the p-value (no scipy here)."""
    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        # average ties
        sv = v[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j + 2) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    t = rho * math.sqrt((n - 2) / max(1e-12, 1 - rho * rho))
    p = math.erfc(abs(t) / math.sqrt(2))  # normal approximation, n is in the thousands
    return rho, p, n


def quartile_bins(v):
    q = np.nanpercentile(v, [25, 50, 75])
    b = np.digitize(v, q)  # 0..3
    return b, q


def cmd_analyze(args):
    pairs = json.loads(Path(args.pairs).read_text())
    n = len(pairs)
    case_ids = [p["case_id"] for p in pairs]
    with open(args.distances, newline="") as f:
        dist = {r["case_id"]: r for r in csv.DictReader(f)}
    missing = [c for c in case_ids if c not in dist]
    if missing:
        raise SystemExit(f"{len(missing)} pairs have no distance row, e.g. {missing[:3]}")
    ssim = np.array([float(dist[c]["ssim"]) for c in case_ids])
    l2 = np.array([float(dist[c]["l2_rms"]) for c in case_ids])
    l2_rel = np.array([float(dist[c]["l2_rel"]) for c in case_ids])
    cos = np.array([float(dist[c]["cos_dist"]) for c in case_ids])
    disc_ids = [image_stem(p["discordant_image_id"]) for p in pairs]
    # mean-pooled SigLIP embeddings share a large common component, so raw cosine distances
    # are small in absolute terms; a cohort-mean-centred cosine distance is added alongside
    cos_c = np.full(n, np.nan)
    emb_path = Path(args.distances).with_name("embeddings.npz")
    if emb_path.is_file():
        z = np.load(emb_path, allow_pickle=True)
        pos = {c: i for i, c in enumerate(z["case_ids"].tolist())}
        ec, ed = z["concordant"].astype(np.float64), z["discordant"].astype(np.float64)
        mu = np.concatenate([ec, ed]).mean(0)
        ec, ed = ec - mu, ed - mu
        sim = (ec * ed).sum(1) / np.maximum(np.linalg.norm(ec, axis=1) * np.linalg.norm(ed, axis=1), 1e-12)
        for i, c in enumerate(case_ids):
            if c in pos:
                cos_c[i] = 1 - sim[pos[c]]
    for c, d in zip(case_ids, disc_ids):
        if dist[c]["discordant_id"] != d:
            raise SystemExit(f"distance row for {c} was computed against {dist[c]['discordant_id']}, pairs file says {d}")

    meta = load_metadata(Path(args.metadata))
    subj_c, subj_d, same_patient, same_view, gap, view_c, view_d = [], [], [], [], [], [], []
    for p, d in zip(pairs, disc_ids):
        sc, _ = path_ids(p["concordant_image_id"])
        sd, _ = path_ids(p["discordant_image_id"])
        subj_c.append(sc)
        subj_d.append(sd)
        same_patient.append(sc == sd)
        mc, md = meta.get(p["case_id"]), meta.get(d)
        vc = mc[0] if mc else ""
        vd = md[0] if md else ""
        view_c.append(vc)
        view_d.append(vd)
        same_view.append(float(vc == vd) if (vc and vd) else np.nan)  # blank ViewPosition is unknown, not equal
        gap.append(days_between(mc[1], md[1]) if (mc and md and sc == sd) else np.nan)
    same_patient = np.array(same_patient)
    same_view = np.array(same_view)
    gap = np.array(gap)
    n_swap_same = sum(p["swap_source"] == "same_patient" for p in pairs)
    if n_swap_same != int(same_patient.sum()):
        print(f"[warn] swap_source says {n_swap_same} same-patient, paths say {int(same_patient.sum())}")

    # label change for the asked finding: pair file (answer vs discordant_answer) and the
    # per-finding manifest (the substitute's own row for the same finding, stricter)
    findings = [finding_of(p["question"]) for p in pairs]
    if any(f is None for f in findings):
        bad = [p["question"] for p, f in zip(pairs, findings) if f is None][:3]
        raise SystemExit(f"could not map questions to a finding: {bad}")
    label_changed_pair = np.array([float(p["answer"] != p["discordant_answer"]) for p in pairs])
    manifests = {}
    for f in sorted(set(findings)):
        path = Path(args.manifest_dir) / manifest_name(f)
        with open(path, newline="") as fh:
            manifests[f] = {r["case_id"]: r["answer"] for r in csv.DictReader(fh)}
    label_changed_manifest = np.full(n, np.nan)
    manifest_answer_c = np.full(n, np.nan)
    for i, (p, f, d) in enumerate(zip(pairs, findings, disc_ids)):
        m = manifests[f]
        if p["case_id"] in m and d in m:
            label_changed_manifest[i] = float(m[p["case_id"]] != m[d])
        if p["case_id"] in m:
            manifest_answer_c[i] = float(m[p["case_id"]] == p["answer"])

    flip_present = report_present_flips(Path(args.store), case_ids)
    flip_absent = report_absent_flips(Path(args.cell_d), case_ids)

    # patient clusters on the concordant image's subject
    subjects = sorted(set(subj_c))
    cluster = np.array([subjects.index(s) for s in subj_c])

    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics" / "per_pair.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "discordant_id", "finding", "same_patient", "same_view", "view_concordant",
                    "view_discordant", "gap_days", "label_changed_pair", "label_changed_manifest",
                    "flip_report_present", "flip_report_absent", "ssim", "l2_rms", "l2_rel", "cos_dist", "cos_dist_centered"])
        def fmt(v, digits=None):
            if isinstance(v, float) and math.isnan(v):
                return ""
            if digits is not None:
                return f"{v:.{digits}f}"
            return int(v) if isinstance(v, (float, np.floating, np.bool_, bool)) else v
        for i in range(n):
            w.writerow([case_ids[i], disc_ids[i], findings[i], int(same_patient[i]), fmt(same_view[i]),
                        view_c[i], view_d[i], fmt(gap[i]), int(label_changed_pair[i]),
                        fmt(label_changed_manifest[i]), fmt(flip_present[i]), fmt(flip_absent[i]),
                        f"{ssim[i]:.6f}", f"{l2[i]:.6f}", f"{l2_rel[i]:.6f}", f"{cos[i]:.6f}", fmt(cos_c[i], 6)])

    S = {"experiment": "MIMIC-CXR image-swap audit: how much the image changes and whether flips track it",
         "n_pairs": n, "n_patients": len(subjects), "seed": args.seed, "n_boot": args.n_boot,
         "distance_definitions": {
             "ssim": "structural similarity on the 896x896 grey array after the Gemma3 image processor's resize (7x7 uniform window, K1=0.01, K2=0.03, data range 1)",
             "l2_rms": "||a-b||_2 / sqrt(896*896) on the same grey array in [0,1], i.e. root-mean-square pixel difference",
             "l2_rel": "||a-b||_2 / ||a||_2 on the same grey array",
             "cos_dist": "1 - cosine similarity of the mean-pooled SigLIP last_hidden_state (4,096 patch tokens, before the multimodal projector) of the two images",
             "cos_dist_centered": "same, after subtracting the cohort mean embedding (all 6,398 images) from both; removes the shared component that keeps raw cosine distances near zero",
         },
         "flip_definitions": {
             "report_present": f"final-layer argmax differs between the two images, modality-order image_first store, {Path(args.store).name}",
             "report_absent": "image+question forced-choice answer differs between cell D concordant and discordant arms",
         },
         "counts": {
             "n_flip_report_present": int(np.nansum(flip_present)),
             "n_scored_report_present": int((~np.isnan(flip_present)).sum()),
             "n_flip_report_absent": int(np.nansum(flip_absent)),
             "n_scored_report_absent": int((~np.isnan(flip_absent)).sum()),
             "n_same_patient": int(same_patient.sum()),
             "n_same_view": int(np.nansum(same_view)),
             "n_view_known": int((~np.isnan(same_view)).sum()),
             "n_label_changed_pair": int(label_changed_pair.sum()),
             "n_label_changed_manifest": int(np.nansum(label_changed_manifest)),
             "n_manifest_scored": int((~np.isnan(label_changed_manifest)).sum()),
             "n_manifest_disagrees_with_pair_answer": int(np.nansum(1 - manifest_answer_c)),
             "n_gap_known": int((~np.isnan(gap)).sum()),
         }}

    dists = {"ssim": ssim, "l2_rms": l2, "l2_rel": l2_rel, "cos_dist": cos}
    if not np.isnan(cos_c).any():
        dists["cos_dist_centered"] = cos_c
    S["distributions"] = {}
    for k, v in dists.items():
        q = np.percentile(v, [0, 5, 25, 50, 75, 95, 100])
        S["distributions"][k] = {"min": q[0], "p5": q[1], "q1": q[2], "median": q[3], "q3": q[4],
                                 "p95": q[5], "max": q[6], "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
    S["frac_ssim_above_0.9"] = float((ssim > 0.9).mean())
    S["n_ssim_above_0.9"] = int((ssim > 0.9).sum())
    S["frac_ssim_above_0.8"] = float((ssim > 0.8).mean())
    S["distributions_by_same_patient"] = {}
    for name, mask in (("same_patient", same_patient), ("different_patient", ~same_patient)):
        if mask.sum():
            S["distributions_by_same_patient"][name] = {k: {"n": int(mask.sum()), "median": float(np.median(v[mask]))}
                                                        for k, v in dists.items()}
    S["distributions_by_same_view"] = {}
    for name, val in (("same_view", 1.0), ("different_view", 0.0)):
        mask = same_view == val
        if mask.sum():
            S["distributions_by_same_view"][name] = {k: {"n": int(mask.sum()), "median": float(np.median(v[mask]))}
                                                     for k, v in dists.items()}
    gapm = ~np.isnan(gap)
    S["gap_days"] = {"n": int(gapm.sum()), "median": float(np.median(gap[gapm])),
                     "q1": float(np.percentile(gap[gapm], 25)), "q3": float(np.percentile(gap[gapm], 75)),
                     "frac_same_day": float((gap[gapm] == 0).mean())}

    # flip rate by distance quartile, patient-clustered bootstrap
    S["flip_rate_by_quartile"] = {}
    for k in [c for c in DIST_COLS if c in dists]:
        b, cuts = quartile_bins(dists[k])
        masks = np.stack([b == g for g in range(4)])
        entry = {"cuts": [float(c) for c in cuts], "note": "Q1 is the lowest quarter of the distance (for ssim, the MOST similar quarter)"}
        for cond, flip in (("report_present", flip_present), ("report_absent", flip_absent)):
            pt, lo, hi, nn, nf = cluster_bootstrap_rates(flip, masks, cluster, args.n_boot, args.seed)
            entry[cond] = [{"quartile": f"Q{g+1}", "n": int(nn[g]), "n_flips": int(nf[g]), "flip_rate": float(pt[g]),
                            "ci95": [float(lo[g]), float(hi[g])]} for g in range(4)]
            # Q4 minus Q1 with the same clustered bootstrap
            rng = np.random.default_rng(args.seed)
            P = cluster.max() + 1
            scored = ~np.isnan(flip)
            fz = np.where(scored, flip, 0.0)
            pcs = []
            for g in (0, 3):
                m = masks[g] & scored
                pcs.append((np.bincount(cluster[m], weights=fz[m], minlength=P), np.bincount(cluster[m], minlength=P)))
            diffs = np.empty(args.n_boot)
            for i in range(args.n_boot):
                w = np.bincount(rng.integers(0, P, size=P), minlength=P).astype(float)
                r = [(w @ f_) / max(w @ n_, 1) for f_, n_ in pcs]
                diffs[i] = r[1] - r[0]
            entry[cond + "_q4_minus_q1"] = {"diff": float(pt[3] - pt[0]),
                                            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        S["flip_rate_by_quartile"][k] = entry

    # flip rate by label change and by same view (context for the regression)
    S["flip_rate_by_covariate"] = {}
    for cname, cov in (("label_changed_pair", label_changed_pair), ("label_changed_manifest", label_changed_manifest),
                       ("same_view", same_view), ("same_patient", same_patient.astype(float))):
        masks = np.stack([cov == 0, cov == 1])
        entry = {}
        for cond, flip in (("report_present", flip_present), ("report_absent", flip_absent)):
            pt, lo, hi, nn, nf = cluster_bootstrap_rates(flip, masks, cluster, args.n_boot, args.seed)
            entry[cond] = {lvl: {"n": int(nn[g]), "n_flips": int(nf[g]), "flip_rate": float(pt[g]), "ci95": [float(lo[g]), float(hi[g])]}
                           for g, lvl in enumerate(("0", "1"))}
        S["flip_rate_by_covariate"][cname] = entry

    # logistic regression: flip ~ z(cos_dist) + label_changed + report_present, stacked over the two conditions
    S["logistic"] = {}
    z_cos = (cos - cos.mean()) / cos.std(ddof=1)
    for lab_name, lab in (("label_changed_pair", label_changed_pair), ("label_changed_manifest", label_changed_manifest)):
        rows_X, rows_y, rows_c = [], [], []
        for cond_val, flip in ((1.0, flip_present), (0.0, flip_absent)):
            m = ~np.isnan(flip) & ~np.isnan(lab)
            rows_X.append(np.column_stack([np.ones(m.sum()), z_cos[m], lab[m], np.full(m.sum(), cond_val)]))
            rows_y.append(flip[m])
            rows_c.append(cluster[m])
        X, y, c = np.vstack(rows_X), np.concatenate(rows_y), np.concatenate(rows_c)
        fit = logistic_irls(X, y, cluster=c)
        names = ["intercept", "z_cos_dist", lab_name, "report_present"]
        terms = {}
        for j, nm in enumerate(names):
            b, sw, sc = fit["coef"][j], fit["se_wald"][j], fit["se_cluster"][j]
            terms[nm] = {"coef": float(b), "se_wald": float(sw), "ci95_wald": [float(b - 1.96 * sw), float(b + 1.96 * sw)],
                         "se_cluster": float(sc), "ci95_cluster": [float(b - 1.96 * sc), float(b + 1.96 * sc)],
                         "odds_ratio": float(math.exp(b)),
                         "or_ci95_cluster": [float(math.exp(b - 1.96 * sc)), float(math.exp(b + 1.96 * sc))],
                         "p_cluster": float(math.erfc(abs(b / sc) / math.sqrt(2)))}
        S["logistic"][lab_name] = {"n_rows": int(fit["n"]), "n_clusters": fit["n_clusters"], "loglik": fit["loglik"],
                                   "terms": terms, "note": "z_cos_dist standardised over the 3,199 pairs; clusters are concordant-image patients; rows are pair x condition"}
        # also a model with each distance alone, per condition, so the per-condition slope is visible
        per_cond = {}
        for cond, flip in (("report_present", flip_present), ("report_absent", flip_absent)):
            m = ~np.isnan(flip) & ~np.isnan(lab)
            for k in [c for c in DIST_COLS if c in dists]:
                v = dists[k][m]
                zv = (v - v.mean()) / v.std(ddof=1)
                Xc = np.column_stack([np.ones(m.sum()), zv, lab[m]])
                f2 = logistic_irls(Xc, flip[m], cluster=cluster[m])
                b, sc = f2["coef"][1], f2["se_cluster"][1]
                per_cond[f"{cond}:{k}"] = {"coef_z": float(b), "ci95_cluster": [float(b - 1.96 * sc), float(b + 1.96 * sc)],
                                           "odds_ratio_per_sd": float(math.exp(b)), "p_cluster": float(math.erfc(abs(b / sc) / math.sqrt(2)))}
        S["logistic"][lab_name]["per_condition_single_distance_adjusted_for_label"] = per_cond

    # Spearman between distance and time gap, same-patient pairs with a known gap
    S["spearman_vs_gap_days"] = {}
    for k, v in dists.items():
        rho, p, nn = spearman(v[gapm], gap[gapm])
        S["spearman_vs_gap_days"][k] = {"rho": rho, "p_normal_approx": p, "n": nn}
    S["spearman_between_distances"] = {}
    for a, b_ in (("ssim", "cos_dist"), ("l2_rms", "cos_dist"), ("ssim", "l2_rms")):
        rho, p, nn = spearman(dists[a], dists[b_])
        S["spearman_between_distances"][f"{a}~{b_}"] = {"rho": rho, "p_normal_approx": p, "n": nn}

    # what a near-identical study looks like for flips
    near = ssim > 0.9
    S["near_identical_ssim_gt_0.9"] = {"n": int(near.sum())}
    for cond, flip in (("report_present", flip_present), ("report_absent", flip_absent)):
        m = near & ~np.isnan(flip)
        S["near_identical_ssim_gt_0.9"][cond] = {"n": int(m.sum()), "n_flips": int(np.nansum(flip[m])),
                                                  "flip_rate": float(np.nanmean(flip[m])) if m.sum() else None}

    (out_dir / "metrics" / "summary.json").write_text(json.dumps(S, indent=2, default=float) + "\n")
    print(json.dumps({k: S[k] for k in ("counts", "distributions", "frac_ssim_above_0.9", "gap_days", "spearman_vs_gap_days")}, indent=1, default=float))
    for k in [c for c in DIST_COLS if c in dists]:
        for cond in ("report_present", "report_absent"):
            rows = S["flip_rate_by_quartile"][k][cond]
            print(k, cond, " | ".join(f"{r['quartile']} {r['flip_rate']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] n={r['n']}" for r in rows))
    for lab in S["logistic"]:
        print(lab, {t: (round(v["coef"], 3), [round(x, 3) for x in v["ci95_cluster"]]) for t, v in S["logistic"][lab]["terms"].items()})


# ----------------------------------------------------------------------------- record (CPU)

def sacct_window(job: str):
    out = subprocess.run(["sacct", "-j", job, "-X", "-n", "-P", "-o", "Start,End,State,Partition,NodeList,AllocTRES"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    if not out:
        raise SystemExit(f"sacct has nothing for job {job}")
    start, end, state, part, node, tres = out[0].split("|")[:6]
    offset = subprocess.run(["date", "+%:z"], capture_output=True, text=True, check=False).stdout.strip() or "+00:00"
    to_utc = lambda s: datetime.fromisoformat(s + offset).astimezone(timezone.utc)  # noqa: E731
    return to_utc(start), to_utc(end), state, part, node, tres


def cmd_record(args):
    from runrecord import schema_errors

    d = Path(args.dir)
    summary = json.loads((d / "metrics" / "summary.json").read_text())
    start, end, state, part, node, tres = sacct_window(args.job)
    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                                cwd=ROOT).stdout.strip()
    ts = start.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}-mimic-cxr-image-distance-{git_commit[:8]}-seed{args.seed}"
    gpu = args.gpu or "unknown GPU"

    env_lines = [f"# Captured from the job, {start.strftime('%Y-%m-%d')}. Quoted from slurm/logs and sacct.",
                 f"scheduler: SLURM job {args.job}, {state}",
                 f"partition: {part}   tres: {tres}", f"gpu: {gpu}", f"node: {node}",
                 f"window: {start.isoformat().replace('+00:00', 'Z')} to {end.isoformat().replace('+00:00', 'Z')}",
                 f"worktree HEAD at run time: {git_commit}",
                 "launcher: slurm/40-image-distance.sh (stages: distances on the GPU, analyze on the CPU)",
                 f"Python {sys.version.split()[0]}"]
    for name in ("torch", "transformers", "safetensors", "numpy", "PIL"):
        try:
            mod = __import__(name)
            env_lines.append(f"{name}=={getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            env_lines.append(f"# {name} not installed")
    (d / "environment.txt").write_text("\n".join(env_lines) + "\n")

    metrics = {
        "n_pairs": summary["n_pairs"], "n_patients": summary["n_patients"],
        "n_flip_report_present": summary["counts"]["n_flip_report_present"],
        "n_flip_report_absent": summary["counts"]["n_flip_report_absent"],
        "n_label_changed_pair": summary["counts"]["n_label_changed_pair"],
        "n_label_changed_manifest": summary["counts"]["n_label_changed_manifest"],
        "n_same_view": summary["counts"]["n_same_view"],
        "frac_ssim_above_0.9": summary["frac_ssim_above_0.9"],
        "gap_days_median": summary["gap_days"]["median"],
    }
    for k in [c for c in DIST_COLS if c in summary["distributions"]]:
        for q in ("q1", "median", "q3"):
            metrics[f"{k}_{q}"] = summary["distributions"][k][q]
        for cond in ("report_present", "report_absent"):
            rows = summary["flip_rate_by_quartile"][k][cond]
            metrics[f"flip_rate_{cond}_{k}_Q1"] = rows[0]["flip_rate"]
            metrics[f"flip_rate_{cond}_{k}_Q4"] = rows[3]["flip_rate"]
            dq = summary["flip_rate_by_quartile"][k][cond + "_q4_minus_q1"]
            metrics[f"flip_rate_{cond}_{k}_Q4_minus_Q1"] = dq["diff"]
            metrics[f"flip_rate_{cond}_{k}_Q4_minus_Q1_ci_lo"] = dq["ci95"][0]
            metrics[f"flip_rate_{cond}_{k}_Q4_minus_Q1_ci_hi"] = dq["ci95"][1]
        metrics[f"spearman_{k}_vs_gap_days"] = summary["spearman_vs_gap_days"][k]["rho"]
    for t, v in summary["logistic"]["label_changed_pair"]["terms"].items():
        metrics[f"logit_{t}_coef"] = v["coef"]
        metrics[f"logit_{t}_ci_lo"] = v["ci95_cluster"][0]
        metrics[f"logit_{t}_ci_hi"] = v["ci95_cluster"][1]

    artifacts = []
    for rel in ("metrics/per_pair.csv", "metrics/summary.json", "environment.txt"):
        p = d / rel
        artifacts.append({"name": p.name, "path": rel, "sha256": sha256_file(p), "size_bytes": p.stat().st_size, "committed": True})

    pairs_sha = sha256_file(Path(args.pairs))
    record = {
        "schema_version": 1, "run_id": run_id,
        "status": "completed" if state.startswith("COMPLETED") else "failed",
        "task": ("MIMIC-CXR image-swap audit: quantify how much the substituted image differs from the concordant one "
                 "(SSIM and RMS pixel distance on the 896x896 array the model sees, cosine distance between MedGemma "
                 "SigLIP vision-tower embeddings) on all 3,199 test pairs, and test whether report-present and "
                 "report-absent answer flips track that distance, the pairing covariates and the asked finding's label change."),
        "started_at": start.isoformat().replace("+00:00", "Z"), "finished_at": end.isoformat().replace("+00:00", "Z"),
        "git_commit": git_commit,
        "command": [args.command],
        "model": {"name": MODEL, "revision": REVISION},
        "method": {"readout": "vision_tower_mean_pooled_cosine",
                   "prompt_version": "no prompt; vision tower only (SigLIP last_hidden_state before the projector), pixel metrics on the processor's 896x896 resize",
                   "answer_labels": ["yes", "no"]},
        "dataset": {"name": "mimic-cxr", "source": "MIMIC-CXR via $WORK/pairs/mimic_test.json; flips joined from the modality-order full-cohort record (image_first store) and the cell D record",
                    "manifest_sha256": pairs_sha, "pairs_sha256": pairs_sha, "n_cases": summary["n_pairs"], "seed": args.seed,
                    "split_policy": "Held-out test split, 3,199 pairs over 293 patients, identical pair set to every other MIMIC arm."},
        "environment": {"hardware": f"1x {gpu}, {part}, {node}", "gpu_ids": [0], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(d / "environment.txt")},
        "artifacts": artifacts,
        "metrics": metrics,
        "limitations": [
            "Distances are between the two images only; the report is identical across a pair by construction, so a flip under report presence has one visual cause and one textual anchor.",
            "The embedding is the mean over 4,096 SigLIP patch tokens before the projector; the language model sees 256 projected tokens, so this is the vision tower's view, not the readout's.",
            "The report-present flips are one finding question per case from the image_first modality-order store (45 flips), a small event count; quartile CIs are wide and the regression is driven mostly by the report-absent rows.",
            "Time gap is only defined for same-patient pairs (3,180 of 3,199); the 19 different-patient pairs are kept in the distance distributions and dropped from the gap correlation.",
            "SSIM is computed on the processor's 896x896 bilinear resize, not the native radiograph, because that is the array the model sees; fine detail lost in the resize is invisible to both the metric and the model.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (d / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    lines = [f"{sha256_file(d / 'run.json')}  run.json", f"{sha256_file(d / 'environment.txt')}  environment.txt"]
    lines += [f"{a['sha256']}  {a['path']}" for a in artifacts if a["path"] != "environment.txt"]
    (d / "checksums.sha256").write_text("\n".join(lines) + "\n")
    print(f"wrote {d}/run.json with 0 schema errors, run_id {run_id}")
    if d.name != run_id:
        print(f"NOTE: directory name {d.name} differs from run_id {run_id}; rename the directory to match")


# ----------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("distances", help="GPU stage: pixel and embedding distances for every pair")
    d.add_argument("--pairs", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--device", default="cuda")
    d.add_argument("--batch-size", type=int, default=8)
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--limit", type=int, default=0)
    d.set_defaults(fn=cmd_distances)

    a = sub.add_parser("analyze", help="CPU stage: join with flips and covariates, write per_pair.csv and summary.json")
    a.add_argument("--pairs", required=True)
    a.add_argument("--distances", required=True, help="distances.csv from the distances stage")
    a.add_argument("--store", required=True, help="modality-order image_first store (.npz) for report-present flips")
    a.add_argument("--cell-d", required=True, help="cell D record directory for report-absent flips")
    a.add_argument("--metadata", required=True, help="mimic-cxr-2.0.0-metadata.csv.gz")
    a.add_argument("--manifest-dir", required=True)
    a.add_argument("--out-dir", required=True, help="record directory; metrics/ is created inside it")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--n-boot", type=int, default=2000)
    a.set_defaults(fn=cmd_analyze)

    r = sub.add_parser("record", help="run.json, environment.txt, checksums.sha256")
    r.add_argument("--dir", required=True)
    r.add_argument("--job", required=True)
    r.add_argument("--pairs", required=True)
    r.add_argument("--command", required=True)
    r.add_argument("--gpu", default=None, help="GPU name and memory as printed by nvidia-smi in the job log")
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(fn=cmd_record)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
