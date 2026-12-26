"""V015. Signed peer influence, conditional pairs and set-aware ranking.

One file. Run with --data DIR --output DIR --mode both --seed 42 --device cuda.
Only competition interactions. No network or automatic submission.
Optional recovery from the user's own compatible V015 and V014 training state.
Keep personal checkpoints separate from anonymous feedback archives.
Based on the supplied V014_FULL_REVIEW.zip, source/version_014.py, also at
https://github.com/aliekhtera/recSys_Proj/blob/main/versions/version_014.py
Its exact SHA256 is recorded in V14_SOURCE. Reused graph code and six
control heads are included here. New ranking objectives and higher-order
evidence have inline references. Live losses and scores are inner diagnostics.

Lineage: the supplied Ali_Rec_Sys V013 implementation of the nested catalog,
graph statistics, sparse solver, conditional diagnostics and graph anchors,
https://github.com/aliekhtera/recSys_Proj/blob/6729e83270b52f4f14e6a40fe84f8fec18ee1995/versions/version_013.py
(source SHA256 3b377daefcd40300d3f376a0a7b051385892ad513156e81ba24f75b01a1a8c88).
Stopping and blending use disjoint inner cohorts. Outer edges stay held out.

Methods and inspiration:
  Hofmann & Puzicha, latent classes https://ijcai.org/proceedings/1999/98
  Hofmann, probabilistic latent semantic analysis https://arxiv.org/abs/1301.6705
  Cooper et al., walks https://archives.iw3c2.org/www2014/proceedings/companion/p811.pdf
  Personalized graph filtering https://arxiv.org/abs/2302.02113
  FaGSP parallel filters (order 2) and a regularized alternative to
  its cascaded filter using EASE residuals https://arxiv.org/abs/2402.08426
  ClusterGCF, motivation for interest-specific graph propagation
      https://arxiv.org/abs/2404.10321
  These are adaptations. No external recommender or pretrained model is used.
  Steck, EASE https://arxiv.org/abs/1905.03375
  Hu, Koren & Volinsky, implicit ALS https://doi.org/10.1109/ICDM.2008.22
  Local graph evidence https://arxiv.org/abs/2203.15789
  Zaheer et al., Deep Sets https://arxiv.org/abs/1703.06114
  Ning & Karypis, SLIM https://doi.org/10.1109/ICDM.2011.134
  Wang et al., DCN V2 https://arxiv.org/abs/2008.13535
  Two-sided EASE https://arxiv.org/abs/2611.06610
  LambdaRank, Burges et al., Learning to Rank with Nonsmooth Cost Functions, 2006.
  SL@K https://arxiv.org/abs/2508.05673 motivates attention to the cutoff.
  The loss here uses exact shortlist ranks and discounted binary swaps.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import time
import uuid
import zipfile
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from numba import njit
from scipy.linalg.lapack import spotrf, spotri
from threadpoolctl import threadpool_limits
from torch import nn

VERSION = "V015"
ROOT = Path(__file__).resolve()
CHANNELS = (
    "ease",
    "als",
    "rare",
    "walk",
    "sharp",
    "wide",
    "bridge5",
    "diffuse7",
    "topic",
    "lift",
    "signed_item",
    "signed_user",
    "cascade",
    "same_interest",
    "interest_bridge",
)
WEIGHTS = (1.4, 1.0, 1.0, 1.1, 0.65, 0.9, 0.75, 0.45, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.65)
DISC = 1.0 / np.log2(np.arange(2.0, 22.0))
IDCG = np.r_[0.0, DISC.cumsum()]
SLOTS = 4
TOKEN = 7
PATH_COLS = (
    "paths",
    "distinct_history",
    "distinct_consumers",
    "two_hist_one_peer",
    "two_peers_one_hist",
    "redundant_paths",
    "max_joint",
    "mass_joint",
    "strong_peer_mass",
    "max_peer_cos",
    "max_item_cos",
    "rare_path_mass",
    "peer_fraction",
    "history_fraction",
    "peer_concentration",
    "item_concentration",
    "matched_peer_degree",
    "matched_item_degree",
    "peer_best_fraction",
    "item_best_fraction",
)
SIGNALS = list(CHANNELS) + [
    "log_hist",
    "log_pop",
    "prior",
    "user_entropy",
    "item_entropy",
    "profile_mean",
    "profile_sd",
    "audience_mean",
    "audience_sd",
    "pop_gap",
    "activity_gap",
    "als_user",
    "als_item",
    "topic_affinity",
    "within_user_mass",
    "within_item_mass",
    "indirect_fraction",
    "direct",
    "walk_diff",
    "topic_surprise",
    "user_density",
    "item_density",
    "retained_path_mass",
    "signed_agreement",
    "item_filter_survival",
    "user_filter_survival",
    "indirect_interest_only",
    "interest_concentration",
]
CONTEXT = [
    "topic_max",
    "topic_avg",
    "topic_top3",
    "topic_dispersion",
    "als_max",
    "als_avg",
    "als_top3",
    "als_dispersion",
    "topic_close",
    "topic_gap",
    "topic_and_als",
    "topic_rare",
    "focus_concentration",
    "focus_match",
    "peak_interest",
    "interest_agreement",
]
MOTIF_COLS = [
    "motif_multi_peers",
    "motif_deep_peers",
    "motif_multi_rate",
    "motif_multi_log_odds",
    "motif_peak_surprise",
    "motif_sum_surprise",
    "motif_overlap_residual",
    "motif_joint_rarity",
    "motif_peak_rarity",
    "motif_single_coherence",
    "motif_retained_pairs",
    "motif_unique_pairs",
    "motif_repeated_pairs",
    "motif_rectangles",
    "motif_best_pair_rate",
    "motif_mean_pair_rate",
    "motif_corroborated_share",
]
MOTIF_DIM = len(MOTIF_COLS)
ANCHOR_COLS = (
    "anchor_peak",
    "anchor_fresh_peak",
    "anchor_shared_peak",
    "anchor_mean",
    "anchor_fresh_mean",
    "anchor_rarity",
    "anchor_links",
    "anchor_fresh_links",
    "anchor_known_viewers",
    "anchor_new_viewers",
    "anchor_coverage",
    "anchor_outside_share",
)
ANCHOR_DIM = len(ANCHOR_COLS)
LOCAL13_COLS = [
    "conditional_score",
    "conditional_excess_z",
    "conditional_explained",
    "conditional_beta_peak",
    "conditional_negative_mass",
    "conditional_anchor_loss",
    "conditional_after_anchor",
    "conditional_anchor_concentration",
    "conditional_peer_loss",
    "conditional_after_peer",
    "conditional_peer_concentration",
    "conditional_peer_gain",
]
LOCAL13_DIM = len(LOCAL13_COLS)
# All cohort cutoffs and model families are frozen before reading any outer scores.
BASIS = ("slim", "history_ridge", "audience_ridge", "cosine", "peer_lift")
SOURCE_NAMES = CHANNELS + BASIS + ("user_ease", "catalog", "local", "union")
CLASSIC = ("residual", "direct", "stable", "shared", "witness", "linear")
EXTENDED = ("interaction", "gain", "slate", "interaction_b", "slate_b")
HEADS = CLASSIC + ("stable_b", "stable_c", "balanced") + EXTENDED
LOCAL_BASE = (
    ["profile", "audience", "mean_hist_pop", "sd_hist_pop", "mean_user_activity", "sd_user_activity"]
    + list(BASIS)
    + ["ridge_agreement", "ridge_gap", "evidence_per_peer"]
    + list(PATH_COLS)
    + MOTIF_COLS
    + LOCAL13_COLS
)
GLOBAL_BASE = (
    [
        "catalog_logit",
        "catalog_z",
        "catalog_rank",
        "margin20",
        "mean_rrf",
        "top_votes",
        "local_rrf",
        "user_ease_score",
        "ease_leverage",
    ]
    + SIGNALS
    + [f"{s}_logrank" for s in CHANNELS + BASIS]
    + CONTEXT
    + list(ANCHOR_COLS)
)
TOKEN_NAMES = [
    f"{side}_{j}_{key}"
    for side in ("peer", "history")
    for j in range(SLOTS)
    for key in ("count", "degree", "cosine", "conditional", "rarity", "joint", "strength")
]
OLD_FEATURES = LOCAL_BASE + GLOBAL_BASE + TOKEN_NAMES
L, P, OLD_D = len(LOCAL_BASE), len(LOCAL_BASE) + len(GLOBAL_BASE), len(OLD_FEATURES)
assert OLD_D == P + 2 * SLOTS * TOKEN == 219
INFLUENCE_COLS = [
    "influence_positive_mass",
    "influence_negative_mass",
    "influence_positive_peak",
    "influence_negative_peak",
    "influence_second_positive",
    "influence_cancellation",
    "influence_effective_support",
    "influence_after_top_peer",
    "influence_signed_l2_ratio",
    "influence_partial_peak",
]
INFLUENCE_DIM = len(INFLUENCE_COLS)


@njit
def influence15(ip, iu, users, candidates, h, diag):
    """Signed user EASE contributions on unseen items from the visible graph.

    For H = inv(X X.T + 65 I), each consumer v contributes -H[u,v]/H[u,u].
    Their sum already appears in user_ease_score. Here we retain disagreement,
    concentration and support remaining after silencing the strongest positive
    vote at fixed coefficients. Partial correlations use both diagonals.
    """
    batch, width = candidates.shape
    if len(users) != batch or h.shape[0] != batch or h.shape[1] != len(diag):
        raise ValueError("Unexpected peer influence dimensions")
    out = np.zeros((batch, width, INFLUENCE_DIM), np.float32)
    # Units of one weak ridge vote. A quarter of that unit shrinks ratios
    # toward zero when only tiny coefficients are present.
    scale, floor = 65.0, 0.25
    inv_diag = np.empty(len(diag), np.float64)
    for v in range(len(diag)):
        if not (diag[v] > 0.0 and math.isfinite(diag[v])):
            raise ValueError("Invalid user precision diagonal")
        inv_diag[v] = 1.0 / diag[v]
    for b in range(batch):
        u = users[b]
        factor = -scale * inv_diag[u]
        for j in range(width):
            i = candidates[b, j]
            pos = neg = peak = second = neg_peak = 0.0
            pos_sq = neg_sq = partial_sq = 0.0
            for p in range(ip[i], ip[i + 1]):
                v = iu[p]
                if v == u:
                    continue
                w = h[b, v] * factor
                if w > 0.0:
                    pos += w
                    pos_sq += w * w
                    partial_sq = max(partial_sq, w * w * inv_diag[v])
                    if w > peak:
                        second, peak = peak, w
                    elif w > second:
                        second = w
                else:
                    neg -= w
                    neg_sq += w * w
                    neg_peak = max(neg_peak, -w)
            # The shrunken effective count is bounded by both the number
            # of positive voters and pos / floor, even for a diffuse audience.
            effective = pos * pos / (pos_sq + floor * pos + floor * floor)
            net = pos - neg
            f = out[b, j]
            f[0] = math.log1p(pos)
            f[1] = math.log1p(neg)
            f[2] = math.log1p(peak)
            f[3] = math.log1p(neg_peak)
            f[4] = math.log1p(second)
            f[5] = 2.0 * min(pos, neg) / (pos + neg + floor)
            f[6] = math.log1p(effective)
            f[7] = math.asinh(net - peak)
            f[8] = math.asinh(net / math.sqrt(pos_sq + neg_sq + floor * floor))
            f[9] = math.log1p(math.sqrt(partial_sq * diag[u]))
    return out


PAIR_COLS = [
    "and_count_log",
    "and_coverage",
    "and_supported_pairs_log",
    "and_peak_support",
    "and_witnesses_log",
    "and_ridge",
    "and_signed_delta",
    "and_positive_shift",
    "and_negative_shift",
    "and_minus_peak",
]
PAIR_DIM = len(PAIR_COLS)


FEATURES = OLD_FEATURES + PAIR_COLS + INFLUENCE_COLS
D = len(FEATURES)
assert D == len(set(FEATURES)) == OLD_D + PAIR_DIM + INFLUENCE_DIM
HISTORICAL = dict(
    visible="7ae8274c1176a38c2ca54f2205a0feaa49bda24e2b9df28ab5d6c4a481794df8",
    hidden="be42876334936108ba903dbc86a9260fd329d6e8b6c452fa9926b5b077f634ea",
    users="4b71630289f283bfd2c314161392b8d001b47c09ca06f010503e1f25ce0d31fb",
)
HIST_SCORES = {
    "V011": 0.15748836,
    "V013": 0.15780054,
    "V013_Cross": 0.158210,
    "V014": 0.15823764686538708,
    "V014_Stable": 0.15957144958221509,
}
GIB = 2**30


def log(*args):
    print("[V015]", *args, flush=True)


def serial(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, default=serial).encode()


def digest(obj):
    return hashlib.sha256(json_bytes(obj)).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=serial), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path, obj):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_state(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def seed_torch(seed, device):
    # All NumPy streams have local generators. Scope torch RNG to the CPU
    # and the single selected accelerator, including inside a notebook.
    torch.random.default_generator.manual_seed(int(seed))
    if device == "cuda":
        torch.cuda.manual_seed(int(seed))


def clear(a):
    gc.collect()
    if a.device == "cuda":
        torch.cuda.empty_cache()


# Source and layout whitelist for the user's V014_FULL_REVIEW run.
V14_SOURCE = "eea3eb4b21d42b2e6aa4126efc0822a282384084c4c2e2f58049064953a936f4"


class PauseRequested(Exception):
    """A clean return to the caller at a durable checkpoint."""


def maybe_pause(a, point, tag):
    if a.pause_after == point:
        a.report["pause"] = dict(after=point, stage=tag, resume="Remove --pause-after and rerun")
        raise PauseRequested(tag)


def reuse_log(a, version, stage, part, result="accepted"):
    a.report["reuse"].append(dict(version=version, stage=stage, component=part, result=result))
    log("Checkpoint", version, stage, part, result)


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def is_hex(text, n):
    return isinstance(text, str) and len(text) == n and all(c in "0123456789abcdef" for c in text)


def runs(base, version):
    """Bounded search in an explicitly supplied path or the standard sibling directory."""
    if base is None or not base.is_dir():
        return
    for top in (base, base / version, base / "recsys_checkpoints" / version):
        if not top.is_dir():
            continue
        if (top / "run.json").is_file():
            yield top
        for home in [top] + sorted(p for p in top.iterdir() if is_hex(p.name, 64) and p.is_dir()):
            try:
                gen = read_json(home / "active.json")
                if is_hex(gen, 32) and (home / gen / "run.json").is_file():
                    yield home / gen
                    continue
            except (ValueError, OSError):
                pass
            for p in sorted(home.iterdir()):
                if is_hex(p.name, 32) and (p / "run.json").is_file():
                    yield p


def discover(a, identity, version, base):
    found = []
    try:
        for source in runs(base, version):
            try:
                meta = read_json(source / "run.json")
                key = digest(meta)
                if source.resolve() == a.root.resolve():
                    continue
                if version == "v015":
                    if key != a.key or meta != identity:
                        continue
                else:
                    if meta["source"] != V14_SOURCE:
                        continue
                    if any(meta[j] != identity[j] for j in ("graph", "mapping", "rows", "environment")):
                        continue
                    # Check the entire fitting policy, apart from presentation flags
                    # and the old confirmation seed. Each stage has its own graph key.
                    want = identity["parameters"]
                    keys = "seed validation_seed passes threads epochs patience infer_batch als_steps als_rank topics em_steps spectral_rank router_epochs pool_size".split()
                    if any(meta["parameters"][j] != want[j] for j in keys):
                        continue
                found.append((source, key))
            except (KeyError, TypeError, ValueError, OSError):
                reuse_log(a, version, "discovery", "run.json", "invalid metadata")
    except OSError:
        reuse_log(a, version, "discovery", "directory", "cannot read")
    found = list(dict.fromkeys(found))
    reuse_log(a, version, "discovery", "compatible generations", str(len(found)))
    return found


def portable_files(a):
    """Select compact training state by exact stage and file names.
    Recreate evaluation, predictions and all large feature arrays after transfer.
    """
    stages = ["validation_outer", "confirmation_outer", "submission_graph"]
    for prefix in ("primary", "confirm", "refit"):
        stages.extend([prefix + "_inner", prefix + "_models"])
        stages += [f"{prefix}_pass{rep}_fold{fold}" for rep in range(1, a.passes + 1) for fold in (1, 2)]
    for tag in stages:
        yield Path(tag) / "identity.json"
        if tag.endswith("_models"):
            yield Path(tag) / "complete.json"
            yield Path(tag) / "training_audit.json"
            for h in HEADS:
                for tail in ("_best.pt", "_last.pt", "_done.json"):
                    yield Path(tag) / (h + tail)
        else:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                graph = read_json(a.root / tag / "identity.json")["x"]
                if is_hex(graph, 64):
                    yield Path(tag) / f"local_items_96_{graph[:16]}.npz"
            for part in ("catalog.pt", "catalog_latest.pt", "local_ridge.npz", "committed.json"):
                yield Path(tag) / part
            for sub in ("", "catalog_fit"):
                for part in ("als.pt", "projection.npz", "mixture.pt"):
                    yield Path(tag) / sub / part


def make_inventory(a):
    # Hash only changed checkpoint files, never multi-GB temporary views.
    if not hasattr(a, "root") or not a.root.is_dir():
        return
    entries = {}
    for rel in portable_files(a):
        path = a.root / rel
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            cached = a.file_hashes.get(path)
            if cached is None or cached[0] != stamp:
                a.file_hashes[path] = (stamp, file_sha(path))
            entries[str(rel)] = a.file_hashes[path][1]
    write_json(a.root / "portable.json", dict(run=a.key, files=entries))


def restore_portable(a, identity):
    if not a.restore_dir:
        return
    for src, key in discover(a, identity, "v015", a.restore_dir):
        try:
            index = read_json(src / "portable.json")
            if index["run"] != key or not isinstance(index["files"], dict):
                raise ValueError("Bad manifest")
        except (ValueError, OSError, TypeError, KeyError):
            reuse_log(a, "V015", "restore", "portable.json", "missing or invalid")
            continue
        # This is a recovery path for one's own saved checkpoints. Never
        # overlay a partially trained local generation with another generation.
        if any(p.is_dir() for p in a.root.iterdir()):
            reuse_log(a, "V015", "restore", "local run", "local progress takes priority")
            return
        count = 0
        for rel in portable_files(a):
            sha = index["files"].get(str(rel))
            if not is_hex(sha, 64):
                continue
            dest = a.root / rel
            temp = dest.with_suffix(".importing")
            try:
                source = src / rel
                if not source.is_file() or not source.resolve().is_relative_to(src.resolve()):
                    raise ValueError("Missing or unsafe checkpoint")
                if (
                    rel.name != "identity.json"
                    and not (a.root / rel.parts[0] / "identity.json").is_file()
                ):
                    continue
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source, temp)
                if file_sha(temp) != sha:
                    raise ValueError("Damaged checkpoint")
                os.replace(temp, dest)
                count += 1
            except (ValueError, OSError) as exc:
                temp.unlink(missing_ok=True)
                reuse_log(a, "V015", rel.parts[0], rel.name, "skipped " + type(exc).__name__)
        reuse_log(a, "V015", "restore", "verified files", str(count))
        if count:
            return


def finite_state(net, state):
    expected = net.state_dict()
    if set(expected) != set(state):
        raise ValueError("Unexpected state keys")
    for key, ref in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != ref.shape or value.dtype != ref.dtype:
            raise ValueError("Unexpected parameter layout")
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite model")
    net.load_state_dict(state, strict=True)
    for name in ("scale", "sd"):
        if hasattr(net, name) and not (getattr(net, name) > 0).all():
            raise ValueError("Invalid normalization")


def checked_factors(x, a, file, value, seed):
    n, m = x.shape
    if file == "catalog.pt":
        net = CatalogNet(torch.zeros(len(SIGNALS)), torch.ones(len(SIGNALS)))
        finite_state(net, value["state"])
        r = value["info"]
        group = np.random.default_rng(seed + 31 + 13).permutation(n)[: max(1, n // 2)]
        visible, labels = selection_mask(x, group, seed + 31)
        if (
            r["graph"] != fingerprint(visible)
            or r["labels"] != fingerprint(labels)
            or len(r["sampled_loss"]) != a.router_epochs
        ):
            raise ValueError("Nested router mask mismatch")
        json_bytes(r)
        return
    if file == "als.pt":
        shapes = dict(u=(n, a.als_rank), v=(m, a.als_rank))
    elif file == "mixture.pt":
        shapes = dict(theta=(n, a.topics), phi=(m, a.topics), item=(m, a.topics))
        json_bytes(value["trace"])
    elif file == "projection.npz":
        rank = min(a.spectral_rank, n, m)
        shapes = dict(left=(n, rank), right=(m, rank))
    elif file == "local_ridge.npz":
        shapes = dict(left=(x.nnz,), right=(x.nnz,))
    else:
        ptr, idx, val = (value[j] for j in ("p", "i", "v"))
        if (
            ptr.dtype.kind not in "iu"
            or idx.dtype.kind not in "iu"
            or ptr.shape != (m + 1,)
            or ptr[0] != 0
            or ptr[-1] != len(idx)
            or np.any(ptr[1:] < ptr[:-1])
            or idx.ndim != 1
            or (idx < 0).any()
            or (idx >= m).any()
            or val.shape != idx.shape
            or (val < 0).any()
            or not np.isfinite(val).all()
        ):
            raise ValueError("Invalid SLIM cache")
        if sp.csr_matrix((val, idx, ptr), shape=(m, m)).diagonal().any():
            raise ValueError("SLIM diagonal")
        return
    for field, shape in shapes.items():
        z = value[field]
        if file.endswith(".pt"):
            if not isinstance(z, torch.Tensor) or z.dtype != torch.float32:
                raise ValueError("Unexpected tensor format")
            z = z.numpy()
        if z.shape != shape or z.dtype.kind != "f" or not np.isfinite(z).all():
            raise ValueError("Invalid factor matrix")
        if file == "mixture.pt" and (z < 0).any():
            raise ValueError("Negative topic probability")


def prepare_factors(a, folder, key, x):
    """Identical graph kernels only. Never transplant rows, labels, recipes or predictions."""
    name = folder.name
    files = [
        "catalog.pt",
        "als.pt",
        "mixture.pt",
        "projection.npz",
        "local_ridge.npz",
        f"local_items_96_{key['x'][:16]}.npz",
    ]
    places = [(folder, "V015")]
    for source, run in a.previous:
        old = source / name
        try:
            identity = read_json(old / "identity.json")
            if identity != dict(key, run=run, shape=[*key["shape"][:2], OLD_D]):
                reuse_log(a, "V014", name, "graph", "different stage, split or shape")
                continue
            places.append((old, "V014"))
        except (ValueError, OSError):
            continue
    count = 0
    for file in files:
        dest = folder / file
        for src, version in places:
            path = src / file
            if not path.is_file():
                continue
            try:
                obj = load_state(path) if file.endswith(".pt") else load_arrays(path)
                checked_factors(x, a, file, obj, key["seed"])
                if version == "V014":
                    if file.endswith(".pt"):
                        save_state(dest, obj)
                    else:
                        save_arrays(dest, **obj)
                del obj
            except Exception as exc:
                reuse_log(a, version, name, file, "rejected " + type(exc).__name__)
                if version == "V015":
                    path.replace(folder / (file + "." + uuid.uuid4().hex + ".bad"))
                continue
            count += 1
            reuse_log(a, version, name, file)
            break
    if count:
        maybe_pause(a, "reuse", name)


def choose_args():
    p = argparse.ArgumentParser(description="V015 binary implicit recommendation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("validate", "submit", "both"), default="both")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--previous-dir", type=Path, help="Trusted V014 checkpoint base, key or generation")
    p.add_argument("--restore-dir", type=Path, help="Trusted V015 checkpoint base, key or generation")
    p.add_argument("--no-previous", action="store_true", help="Disable V014 imports")
    p.add_argument(
        "--pause-after", choices=("reuse", "primary", "validation"), help="Clean pause in validate mode"
    )
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--keep-cache", action="store_true", help="Keep large feature matrices. Needs extra disk."
    )
    p.add_argument(
        "--full-archive", action="store_true", help="Save all diagnostic positions. Larger review ZIP."
    )
    p.add_argument(
        "--skip-confirmation",
        action="store_true",
        help="Reduced protocol. Keep historical evaluation and full refit.",
    )
    p.add_argument("--passes", type=int, choices=(1, 2, 3), default=2)
    for name, default in (
        ("seed", 42),
        ("validation-seed", 106139),
        ("confirmation-seed", 357031),
        ("threads", 4),
        ("epochs", 12),
        ("patience", 3),
        ("infer-batch", 48),
        ("als-steps", 10),
        ("als-rank", 96),
        ("topics", 128),
        ("em-steps", 18),
        ("spectral-rank", 192),
        ("router-epochs", 8),
        ("pool-size", 448),
    ):
        p.add_argument("--" + name, type=int, default=default)
    a = p.parse_args()
    if (
        a.validation_seed == a.confirmation_seed
        or min(a.seed, a.validation_seed, a.confirmation_seed) < 0
    ):
        p.error("Use nonnegative seeds and distinct evaluation masks")
    if (
        min(
            a.threads,
            a.epochs,
            a.patience,
            a.infer_batch,
            a.als_steps,
            a.als_rank,
            a.em_steps,
            a.spectral_rank,
            a.router_epochs,
        )
        < 1
        or a.topics < 4
        or not 64 <= a.pool_size <= 768
    ):
        p.error("Use positive sizes, at least 4 topics and a pool size from 64 to 768")
    if a.pause_after and a.mode != "validate":
        p.error("--pause-after requires --mode validate. Use the provided cell.")
    if a.checkpoint_dir is None:
        root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else a.output.parent
        a.checkpoint_dir = root / "recsys_checkpoints" / "v015"
    a.output.mkdir(exist_ok=True, parents=True)
    return a


def batch_event(a, loss, lr):
    a.step += 1
    if a.step % 40 == 0:
        now = time.monotonic()
        a.monitor.log_batch(
            step=a.step,
            train_loss=float(loss.detach()),
            learning_rate=float(lr),
            batches_per_second=40 / max(1e-6, now - a.clock),
            gpu_memory_mb=(torch.cuda.memory_allocated() / 2**20 if a.device == "cuda" else None),
        )
        a.clock = now


def summary(z):
    z = np.asarray(z)
    if not z.size:
        return {"count": 0}
    return dict(
        count=int(z.size),
        mean=float(z.mean()),
        zero=int((z == 0).sum()),
        quantiles_0_10_25_50_75_90_99_100=np.quantile(
            z, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
        ).tolist(),
    )


def graph_info(x, users):
    h, d = np.diff(x.indptr), np.bincount(x.indices, minlength=x.shape[1])
    v = h[users]
    return dict(
        edges=int(x.nnz),
        density=float(x.nnz / math.prod(x.shape)),
        query_history=summary(v),
        cohort_counts=[int((v <= 5).sum()), int(((v >= 6) & (v <= 20)).sum()), int((v > 20).sum())],
        degrees=summary(d),
        isolated_users=float((h == 0).mean()),
        weak_item_share={str(k): float((d <= k).mean()) for k in (0, 1, 2, 5)},
    )


def user_hash(u):
    return hashlib.sha256(np.ascontiguousarray(u, dtype=np.int64).tobytes()).hexdigest()


def read_data(folder):
    f = pd.read_csv(
        folder / "data_train.csv", usecols=["UserID", "ItemID"], dtype=str, keep_default_na=False
    )
    t = pd.read_csv(folder / "data_target_users_test.csv", dtype=str, keep_default_na=False).UserID
    s = pd.read_csv(folder / "alg_sample_submission.csv", dtype=str, keep_default_na=False)
    if list(s.columns) != ["UserID", "item_list"] or not s.UserID.is_unique or not t.is_unique:
        raise ValueError("Expected a unique target list and UserID,item_list in sample")
    if f.isna().any().any() or t.isna().any() or set(t) != set(s.UserID):
        raise ValueError("Missing IDs or disagreement between sample and target users")
    if any(
        not v.strip() or any(j.isspace() for j in v)
        for seq in (t, f.UserID, f.ItemID)
        for v in seq.unique()
    ):
        raise ValueError("Blank identifier or whitespace inside an identifier")

    # Numeric sort only reproduces the historical CSR edge ordering for the mask.
    # All identifiers remain strings for output.
    def ordered(values):
        try:
            return sorted(values, key=lambda z: (int(z), z))
        except ValueError:
            return sorted(values)

    user = ordered(set(f.UserID).union(t))
    item = ordered(set(f.ItemID))
    u = {v: i for i, v in enumerate(user)}
    j = {v: i for i, v in enumerate(item)}
    x = sp.csr_matrix(
        (np.ones(len(f), np.float32), (f.UserID.map(u).to_numpy(), f.ItemID.map(j).to_numpy())),
        shape=(len(user), len(item)),
    )
    x.sum_duplicates()
    x.data.fill(1.0)
    x.sort_indices()
    return x, s.UserID.to_numpy(), np.asarray(item), s.UserID.map(u).to_numpy(np.int64), user, len(f)


def fingerprint(x):
    h = hashlib.sha256()
    for v in (np.asarray(x.shape, dtype=np.int64), x.indptr, x.indices):
        h.update(v.tobytes())
    return h.hexdigest()


def partition(x, mask):
    y = x.copy()
    y.data[~mask] = 0
    y.eliminate_zeros()
    a = x.copy()
    a.data[mask] = 0
    a.eliminate_zeros()
    if a.nnz + y.nnz != x.nnz or a.multiply(y).nnz:
        raise ValueError("Mask integrity failure")
    return a, y


def outer_split(x, seed):
    m = np.zeros(x.nnz, bool)
    m[np.random.default_rng(seed).permutation(x.nnz)[: round(0.2 * x.nnz)]] = True
    return partition(x, m)


def selection_mask(x, group, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros(x.nnz, bool)
    for u in group:
        lo, hi = x.indptr[u : u + 2]
        mask[lo:hi] = rng.random(hi - lo) < 0.2
    return partition(x, mask)


class LocalMonitor:
    """Subprocess fallback. The notebook supplies the real LiveMonitor."""

    def __init__(self, output_dir, version, **kwargs):
        self.out, self.history = output_dir, []
        self.best_value, self.best_step, self.should_stop = -1.0, 0, False

    def log_batch(self, step, **kw):
        self.history.append(dict(event="batch", step=step, **kw))

    def log_validation(self, step, ndcg_at_20, recall_at_20, candidate_recall, **kw):
        ok = ndcg_at_20 > self.best_value
        if ok:
            self.best_value, self.best_step = ndcg_at_20, step
        r = dict(
            event="validation",
            step=step,
            val_ndcg_at_20=ndcg_at_20,
            val_recall_at_20=recall_at_20,
            candidate_recall=candidate_recall,
            is_best=ok,
            **kw,
        )
        self.history.append(r)
        return r

    def finalize(self):
        if not self.history:
            return
        frame = pd.DataFrame(self.history)
        frame.to_csv(self.out / "training_history.csv", index=False)
        summary = dict(version=VERSION, best_step=self.best_step, best_value=self.best_value)
        write_json(self.out / "metrics.json", dict(summary, history=self.history))
        write_json(self.out / "monitor_summary.json", summary)
        v = frame[frame.event == "validation"]
        if len(v):
            from matplotlib.figure import Figure

            fig = Figure(figsize=(8, 4), tight_layout=True)
            ax = fig.subplots()
            ax.plot(v.step, v.val_ndcg_at_20, marker=".", label="Inner NDCG@20")
            ax.legend()
            (self.out / "plots").mkdir(exist_ok=True)
            fig.savefig(self.out / "plots/live_dashboard.png")


def sparse(x, device):
    c = x.tocoo()
    ix = torch.from_numpy(np.stack([c.row, c.col]).astype(np.int64))
    return torch.sparse_coo_tensor(ix, torch.from_numpy(c.data), x.shape, device=device).coalesce()


@torch.no_grad()
def als(x, d, steps, path, seed):
    """CPU implicit least squares. Confidence is 1+32 for positives."""
    device = torch.device("cpu")
    best = path / "als.pt"
    if best.exists():
        r = load_state(best, device)
        return r["u"], r["v"]
    seed_torch(seed, device)
    v = torch.randn(x.shape[1], d, device=device, dtype=torch.float32) * 0.04
    eye = torch.eye(d, device=device, dtype=torch.float32)

    def buckets(z):
        deg = np.diff(z.indptr)
        for power in range(int(deg.max()).bit_length()):
            ids = np.flatnonzero((deg >= 2**power) & (deg < 2 ** (power + 1)))
            width = min(int(deg.max()), 2 ** (power + 1) - 1)
            batch = min(2048, max(1, 200000 // width))
            for start in range(0, len(ids), batch):
                users = ids[start : start + batch]
                off = np.arange(int(deg[users].max()))[None, :]
                ok = off < deg[users, None]
                idx = np.where(ok, z.indptr[users, None] + off, 0)
                yield (
                    torch.as_tensor(users, device=device),
                    torch.as_tensor(z.indices[idx], dtype=torch.long, device=device),
                    torch.as_tensor(ok, device=device),
                )

    def solve(y, packs, n):
        base = y.T @ y + 12.0 * eye
        r = y.new_zeros(n, d)
        for users, idx, valid in packs:
            a = y[idx] * valid.unsqueeze(2)
            lhs = base + 32.0 * a.transpose(1, 2).bmm(a)
            rhs = 33.0 * a.sum(1, keepdim=True).transpose(1, 2)
            L, status = torch.linalg.cholesky_ex(lhs)
            if status.any():
                raise ArithmeticError("ALS normal equation failed Cholesky factorization")
            # Solve Lw=b, then L^T x=w, without a CUDA batched solver.
            w = torch.linalg.solve_triangular(L, rhs, upper=False)
            r[users] = torch.linalg.solve_triangular(L.mT, w, upper=True).squeeze(-1)
        return r

    up, vp = list(buckets(x)), list(buckets(x.T.tocsr()))
    progress = path / "als_latest.pt"
    start = 0
    if progress.is_file():
        state = load_state(progress, device)
        start, v = state["step"], state["v"]
        log(path.name, "resuming CPU ALS after step", start)
    for step in range(start + 1, steps + 1):
        u = solve(v, up, x.shape[0])
        v = solve(u, vp, x.shape[1])
        if step == 1 or step % 4 == 0 or step == steps:
            log(path.name, "CPU ALS", step, "/", steps)
            if step < steps:
                # The next sweep recomputes u from v.
                save_state(progress, {"step": step, "v": v})
    if not (torch.isfinite(u).all() and torch.isfinite(v).all()):
        raise ArithmeticError("ALS failed")
    save_state(best, {"u": u.cpu(), "v": v.cpu()})
    progress.unlink(missing_ok=True)
    return u, v


@njit
def precision_features(ptr, idx, inv):
    """Compute both the EASE denominator and a residual per observed edge.

    H = (R R.T + lambda I)^-1. The ratio (HR)[u,i]/H[u,u] is the
    leave-one-user-out ridge residual predicting column i from all of R.
    It is an influence statistic, not a held-out label. Reuse the row sums
    needed by the EASE denominator. Arrays follow the item-major CSR order.
    """
    den = np.ones(len(ptr) - 1, np.float32)
    weight = np.ones(len(idx), np.float32)
    for i in range(len(den)):
        first, end = ptr[i], ptr[i + 1]
        total, x1, x2 = 0.0, 0.0, 0.0
        for a in range(first, end):
            u = idx[a]
            hx = 0.0
            for b in range(first, end):
                hx += inv[u, idx[b]]
            total += hx
            r = hx / max(1.0e-10, inv[u, u])
            x1 += r
            x2 += r * r
            weight[a] = r
        den[i] -= total
        n = end - first
        if n:
            mu = x1 / n
            # Gentle width floor and shrinkage protect rare or uniform items.
            sd = math.sqrt(max(0.0, x2 / n - mu * mu) + 0.05**2)
            amp = 0.45 * n / (n + 6.0)
            for a in range(first, end):
                extra = max(0.0, (weight[a] - mu) / sd)
                weight[a] = 1.0 + amp * math.tanh(extra)
    return den, weight


def residual_projection(xt, weights, a, folder, seed):
    """Smooth the enhanced graph in a learned low-dimensional subspace.

    Inspired by FaGSP's cascaded branch. Replace a bottom singular-vector
    decomposition with regularized residuals on *visible* edges only.
    Use a seeded randomized range finder, with small dense solves on CPU.
    """
    file = folder / "projection.npz"
    if file.is_file():
        z = load_arrays(file)
        return z["left"], z["right"]
    r = sp.csr_matrix((weights, xt.indices, xt.indptr), shape=xt.shape).T.tocsr()
    n, m = r.shape
    rank = min(a.spectral_rank, n, m)
    width = min(rank + 24, n, m)
    du = np.asarray(r.sum(1)).ravel() + 3.0
    di = np.asarray(r.sum(0)).ravel() + 3.0
    source = r.multiply((1.0 / np.sqrt(di))[None, :]).tocsr()
    b = source.multiply((1.0 / np.sqrt(du))[:, None]).tocsr()
    bt = b.T.tocsr()

    def orth(x):
        return np.ascontiguousarray(
            scipy.linalg.qr(x, mode="economic", check_finite=False)[0], dtype=np.float32
        )

    omega = np.random.default_rng(seed).standard_normal((m, width), dtype=np.float32)
    q = orth(b @ omega)
    for _ in range(3):
        q = orth(b @ (bt @ q))
    z = bt @ q
    gram = (z.T @ z).astype(np.float64)
    eig, vec = np.linalg.eigh(gram)
    # Only keep resolved singular directions. Degenerate components
    # receive zero weight and never produce unbounded scores.
    eig = eig[-rank:]
    change = (vec[:, -rank:] / np.sqrt(eig.clip(1.0e-8))).astype(np.float32)
    change[:, eig < 1.0e-8] = 0.0
    v = z @ change
    left = np.ascontiguousarray(source @ v, dtype=np.float32)
    right = np.ascontiguousarray(v * np.sqrt(di)[:, None], dtype=np.float32)
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ArithmeticError("Nonfinite spectral factors")
    save_arrays(file, left=left, right=right)
    return left, right


@torch.no_grad()
def precision(z):
    """Invert a regularized user Gram on CPU with in-place LAPACK calls."""
    n = z.shape[0]
    gram = np.empty((n, n), dtype=np.float32, order="F")
    zt = z.T.tocsr()
    for start in range(0, n, 512):
        block = (z[start : start + 512] @ zt).toarray()
        gram[start : start + len(block)] = block
    gram[np.diag_indices(n)] += 65.0
    factor, info = spotrf(gram, lower=1, clean=0, overwrite_a=1)
    del gram
    if info != 0:
        raise ArithmeticError(f"CPU Gram Cholesky failed, LAPACK info={info}")
    inverse, info = spotri(factor, lower=1, overwrite_c=1)
    del factor
    if info != 0:
        raise ArithmeticError(f"CPU Gram inversion failed, LAPACK info={info}")
    # SPOTRI fills only the lower triangle. Mirror tiles without allocating
    # a second n by n matrix or global triangular index arrays.
    for i in range(0, n, 512):
        j = min(n, i + 512)
        inverse[:i, i:j] = inverse[i:j, :i].T
        tile = inverse[i:j, i:j]
        r, c = np.triu_indices(j - i, 1)
        tile[r, c] = tile[c, r]
    return torch.from_numpy(inverse.T)


@njit
def insert_token(buf, ids, offset, key, ident, support, degree, cosine, cond, strength, joint):
    # Slots are ranked by normalized overlap, but the network pools them as a set.
    pos = SLOTS
    while pos > 0 and key > buf[(offset + pos - 1) * TOKEN + 6]:
        pos -= 1
    if pos == SLOTS:
        return
    pos += offset
    for j in range(offset + SLOTS - 1, pos, -1):
        ids[j] = ids[j - 1]
        for k in range(TOKEN):
            buf[j * TOKEN + k] = buf[(j - 1) * TOKEN + k]
    ids[pos] = ident
    k = pos * TOKEN
    buf[k], buf[k + 1] = math.log1p(support), math.log1p(degree)
    buf[k + 2], buf[k + 3] = cosine, cond
    buf[k + 4], buf[k + 5], buf[k + 6] = math.log1p(strength), math.log1p(joint), key


@njit
def paths(up, ui, ip, iu, users, candidates):
    """Enumerate the induced graph between H(u) and consumers(i).
    Linked lists store intersections once per query. No degree truncation in
    the counts. The final summaries and strongest tokens have bounded size.
    """
    batch, width = candidates.shape
    features = np.zeros((batch, width, 20 + 2 * SLOTS * TOKEN), np.float32)
    token_ids = np.full((batch, width, 2 * SLOTS), -1, np.int32)
    degree = np.diff(up)
    pop = np.diff(ip)
    head = np.full(len(degree), -1, np.int32)
    count = np.zeros(len(degree), np.int32)
    sim = np.zeros(len(degree), np.float32)
    for b in range(batch):
        u = users[b]
        h = ui[up[u] : up[u + 1]]
        nh = len(h)
        if not nh:
            continue
        links = 0
        for i in h:
            links += pop[i]
        nxt = np.empty(links, np.int32)
        hid = np.empty(links, np.int32)
        head.fill(-1)
        count.fill(0)
        sim.fill(0)
        pos = 0
        for a in range(nh):
            j = h[a]
            for p in range(ip[j], ip[j + 1]):
                v = iu[p]
                count[v] += 1
                sim[v] += 1.0 / math.sqrt(2.0 + pop[j])
                nxt[pos], hid[pos] = head[v], a
                head[v] = pos
                pos += 1
        co = np.zeros(nh, np.int32)
        power = np.zeros(nh, np.float32)
        joint = np.zeros(nh, np.float32)
        for col in range(width):
            i = candidates[b, col]
            ni = pop[i]
            f = features[b, col]
            buf = f[20:]
            ids = token_ids[b, col]
            co.fill(0)
            power.fill(0)
            joint.fill(0)
            total = peers = hist = 0
            pair_h = pair_v = cross = max_joint = mass = 0.0
            strong = best_peer = best_hist = rare = 0.0
            sum_dv = sum_dh = max_v = max_h = 0.0
            for p in range(ip[i], ip[i + 1]):
                v = iu[p]
                k = count[v]
                if k == 0:
                    continue
                peers += 1
                total += k
                pair_h += k * (k - 1) * 0.5
                dv = degree[v]
                vc = k / math.sqrt((nh + 2.0) * (dv + 2.0))
                sum_dv += math.log1p(dv)
                max_v = max(max_v, k)
                best_peer = max(best_peer, vc)
                strong += vc * vc
                q = head[v]
                while q != -1:
                    a = hid[q]
                    co[a] += 1
                    power[a] += 1.0 / math.sqrt(dv + 2.0)
                    joint[a] += vc
                    q = nxt[q]
            if total == 0:
                continue
            for a in range(nh):
                k = co[a]
                if not k:
                    continue
                j = h[a]
                hist += 1
                pair_v += k * (k - 1) * 0.5
                dh = pop[j]
                hc = k / math.sqrt((ni + 2.0) * (dh + 2.0))
                hs = power[a] / math.sqrt(dh + 3.0)
                sum_dh += math.log1p(dh)
                max_h = max(max_h, k)
                best_hist = max(best_hist, hc)
                rare += hs
                mass += hc * joint[a]
                insert_token(buf, ids, SLOTS, hc + 0.2 * hs, j, k, dh, hc, k / (dh + 1.0), hs, joint[a])
            for p in range(ip[i], ip[i + 1]):
                v = iu[p]
                k = count[v]
                if not k:
                    continue
                dv = degree[v]
                vc = k / math.sqrt((nh + 2.0) * (dv + 2.0))
                vs = sim[v] / math.sqrt(dv + 3.0)
                q = head[v]
                js = 0.0
                while q != -1:
                    a = hid[q]
                    hc = co[a] / math.sqrt((ni + 2.0) * (pop[h[a]] + 2.0))
                    max_joint = max(max_joint, hc * vc)
                    cross += (k - 1.0) * (co[a] - 1.0)
                    js += hc
                    q = nxt[q]
                insert_token(buf, ids, 0, vc + 0.2 * vs, v, k, dv, vc, k / (dv + 1.0), vs, js)
            f[0], f[1], f[2] = math.log1p(total), math.log1p(hist), math.log1p(peers)
            f[3], f[4], f[5] = math.log1p(pair_h), math.log1p(pair_v), math.log1p(cross)
            f[6], f[7], f[8] = max_joint, math.log1p(mass), math.log1p(strong)
            f[9], f[10], f[11] = best_peer, best_hist, math.log1p(rare)
            f[12], f[13] = peers / ni, hist / nh
            f[14], f[15] = (2 * pair_h + total) / (total * total), (2 * pair_v + total) / (total * total)
            f[16], f[17] = sum_dv / peers, sum_dh / hist
            f[18], f[19] = max_v / total, max_h / total
    return features, token_ids


def audience(z, values):
    den = np.maximum(np.diff(z.indptr), 1)
    y = np.log1p(values.astype(np.float32))
    mu = (z @ y) / den
    sd = np.sqrt(np.maximum((z @ (y * y)) / den - mu * mu, 0.0))
    return mu.astype(np.float32), sd.astype(np.float32)


def save_arrays(dest, **arrays):
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, dest)


def load_arrays(dest):
    with np.load(dest, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def edge_labels(x, users, items):
    # Paired 1-D indexing works across SciPy CSR indexing implementations.
    rr = np.repeat(users, items.shape[1])
    return np.asarray(x[rr, items.ravel()]).reshape(items.shape).astype(np.uint8)


def check_queries(x, us, c, y):
    if (np.diff(np.sort(c, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate candidates")
    if edge_labels(x, us, c).any():
        raise ValueError("Seen item reached the candidate pool")
    if y is not None and x.multiply(y).nnz:
        raise ValueError("Training and labels overlap")


def normalize_rows(x):
    return x / x.sum(1, keepdim=True).clamp_min(1e-12)


def entropy(x):
    return -(x * torch.log(x.clamp_min(1e-12))).sum(1)


@torch.no_grad()
def communities(x, a, path, seed):
    """Smoothed multinomial latent classes fitted only to observed edges.

    theta[u,k] is the user's mixture and phi[i,k] is P(item i | class k).
    The expected class count on observed edge (u,i) is proportional to
    theta[u,k]*phi[i,k]. Sparse products accumulate both sets of counts
    without materializing an edges-by-topics responsibility tensor.
    """
    final = path / "mixture.pt"
    if final.is_file():
        r = load_state(final, a.device)
        return r["theta"], r["phi"], r["item"], r["trace"]
    seed_torch(seed, a.device)
    dev, k = a.device, a.topics
    sx, tx = sparse(x, dev), sparse(x.T.tocsr(), dev)
    n, m = x.shape
    u, i = sx.indices()
    du = torch.as_tensor(np.diff(x.indptr), device=dev).float()
    di = torch.as_tensor(x.getnnz(axis=0), device=dev).float()
    base = (di / di.sum()).unsqueeze(1)
    # Random low-frequency graph signals seed overlapping, non-ID-based groups.
    seedvec = torch.randn(m, k, device=dev)
    for _ in range(3):
        h = torch.sparse.mm(sx, seedvec) / (du[:, None] + 2.0)
        seedvec = torch.sparse.mm(tx, h) / (di[:, None] + 2.0)
        seedvec -= (seedvec * base).sum(0, keepdim=True)
        seedvec = F.normalize(seedvec, dim=1)
    item = torch.softmax(seedvec * (math.sqrt(k) * 2.4), 1)
    counts = item * di[:, None]
    phi = F.normalize(counts + 8.0 * base, p=1, dim=0)
    theta = normalize_rows(torch.sparse.mm(sx, item) + 0.5 / k)
    trace = []
    for step in range(1, a.em_steps + 1):
        denom = torch.empty(x.nnz, device=dev)
        for b in range(0, x.nnz, 65536):
            sl = slice(b, b + 65536)
            denom[sl] = (theta[u[sl]] * phi[i[sl]]).sum(1)
        denom.clamp_min_(1e-15)
        if step in {1, a.em_steps // 2, a.em_steps}:
            trace.append(dict(step=step, observed_nll=float(-denom.log().mean())))
        w = torch.sparse_coo_tensor(
            sx.indices(), denom.reciprocal(), (n, m), device=dev, is_coalesced=True
        )
        users = theta * torch.sparse.mm(w, phi)
        counts = phi * torch.sparse.mm(w.transpose(0, 1).coalesce(), theta)
        mass = counts.sum(0, keepdim=True) / x.nnz
        theta = normalize_rows(users + 0.45 * mass + 0.05 / k)
        phi = F.normalize(counts + 6.0 * base, p=1, dim=0)
    item = normalize_rows(counts + 0.3 * mass + 0.02 / k)
    if not all(torch.isfinite(t).all() for t in (theta, phi, item)):
        raise ArithmeticError("Invalid community model")
    save_state(final, dict(theta=theta.cpu(), phi=phi.cpu(), item=item.cpu(), trace=trace))
    return theta, phi, item, trace


@torch.no_grad()
def interest_incidence(x, theta, phi, device, keep=4):
    """Split each peer into (peer, topic) rows using visible edges only.

    For an edge (v,i) retain the largest posterior allocations, renormalize
    and use their square roots. The dot product across v's topic rows is
    the Bhattacharyya coefficient between v's two edge allocations, times
    (degree_v + 2)^(-1/2). No dense user-by-item matrix is built here.
    """
    n, m = x.shape
    k = theta.shape[1]
    keep = min(int(keep), k)
    if keep < 1 or not x.nnz or theta.shape[0] != n or tuple(phi.shape) != (m, k):
        raise ValueError("Invalid visible graph or topic dimensions")
    # The caller supplies its binary CSR graph, with unique edges and no zeros.
    du = np.diff(x.indptr)
    u = torch.as_tensor(np.repeat(np.arange(n, dtype=np.int64), du), device=device)
    i = torch.as_tensor(x.indices, dtype=torch.long, device=device)
    theta = theta.to(device=device, dtype=torch.float32)
    phi = phi.to(device=device, dtype=torch.float32)
    scale = (torch.as_tensor(du, dtype=torch.float32, device=device) + 2.0).pow(-0.25)
    row = torch.empty((x.nnz, keep), dtype=torch.long, device=device)
    val = torch.empty((x.nnz, keep), dtype=torch.float32, device=device)
    mass = torch.empty(x.nnz, dtype=torch.float32, device=device)
    step = max(1, min(32768, (1 << 23) // k))
    for lo in range(0, x.nnz, step):
        sl = slice(lo, lo + step)
        v = u[sl]
        posterior = theta.index_select(0, v)
        posterior.mul_(phi.index_select(0, i[sl]))
        best, topics = posterior.topk(keep, dim=1, sorted=False)
        total = best.sum(1)
        mass[sl] = total / posterior.sum(1)
        row[sl] = v[:, None] * k + topics
        val[sl] = (best / total[:, None]).sqrt() * scale[v, None]
    if not (torch.isfinite(val).all() and torch.isfinite(mass).all()):
        raise ArithmeticError("Invalid posterior on visible interaction")
    # Compress the user/topic row IDs before sparse multiplication. This
    # avoids an intermediate with n_users * n_topics rows in every batch.
    keys, packed = torch.unique(row.reshape(-1), sorted=True, return_inverse=True)
    nr = keys.numel()
    del keys, row, posterior
    ij = torch.stack((packed, i.repeat_interleave(keep)))
    z = torch.sparse_coo_tensor(ij, val.reshape(-1), (nr, m), device=device).coalesce()
    zt = z.transpose(0, 1).coalesce()
    observed = mass.cpu().numpy()
    tail = np.bincount(x.indices, minlength=m)[x.indices] <= 5
    info = dict(
        topics=k,
        retained_topics=keep,
        active_rows=nr,
        edges=int(x.nnz),
        mean_retained_mass=float(observed.mean()),
        p10_retained_mass=float(np.quantile(observed, 0.1)),
        tail_edges=int(tail.sum()),
        mean_retained_mass_item_degree_le5=float(observed[tail].mean()) if tail.any() else None,
    )
    return z, zt, info


@torch.no_grad()
def interest_paths(z, zt, history_weighted):
    """Compute (history_weighted @ z.T) @ z, leaving seen-item masking to the caller."""
    # Cap the dense intermediate at 64 MiB for normal graph sizes.
    chunk = max(1, (1 << 24) // max(1, z.shape[0]))
    out = torch.empty_like(history_weighted)
    for lo in range(0, len(history_weighted), chunk):
        sl = slice(lo, lo + chunk)
        active = torch.sparse.mm(z, history_weighted[sl].T.contiguous())
        out[sl] = torch.sparse.mm(zt, active).T
        del active
    return out


class CatalogBank:
    """All statistics used in one pass refer to one visible interaction graph."""

    @torch.no_grad()
    def __init__(self, x, users, a, folder, seed):
        self.x, self.xt = x, x.T.tocsr()
        self.users, self.dev = users, a.device
        folder.mkdir(exist_ok=True)
        log(folder.parent.name, folder.name, x.nnz, "edges, fitting CPU ALS")
        u, v = als(x, a.als_rank, a.als_steps, folder, seed)
        self.au, self.ai = u.to(a.device), v.to(a.device)
        self.un, self.inorm = self.au.norm(dim=1), self.ai.norm(dim=1)
        log(folder.parent.name, folder.name, "mixture model")
        theta, phi, item, self.trace = communities(x, a, folder, seed + 1)
        self.theta, self.phi = theta, phi
        self.z, self.zt, self.interest_info = interest_incidence(x, theta, phi, a.device)
        log(
            folder.name,
            "topic graph rows",
            self.interest_info["active_rows"],
            "retained mass",
            round(self.interest_info["mean_retained_mass"], 4),
        )
        self.ut, self.it = theta.sqrt(), item.sqrt()
        self.ue, self.ie = entropy(theta), entropy(item)
        self.um, self.im = theta.amax(1), item.amax(1)
        self.ul, self.il = F.normalize(self.au, dim=1), F.normalize(self.ai, dim=1)
        log(folder.parent.name, folder.name, "EASE on CPU")
        inv = precision(x)
        den, weights = precision_features(self.xt.indptr, self.xt.indices, inv.numpy())
        if den.min() <= 0 or not np.isfinite(den).all():
            raise ArithmeticError("Invalid EASE diagonal")
        self.den = self.ft(den)
        self.diag = self.ft(inv.diagonal().numpy().copy())
        self.h = inv.index_select(0, torch.as_tensor(users, dtype=torch.long, device="cpu")).to(a.device)
        del inv
        log(folder.name, "residual projection, rank", a.spectral_rank)
        left, right = residual_projection(self.xt, weights, a, folder, seed + 17)
        self.left, self.right = self.ft(left[users]), self.ft(right)
        self.sx, self.tx = sparse(x, a.device), sparse(self.xt, a.device)
        du, di = np.diff(x.indptr), np.diff(self.xt.indptr)
        self.pop, self.degree = self.ft(di), self.ft(du)
        self.active = di > 0
        self.hp, self.hs = map(self.ft, audience(x, di))
        self.ap, self.asp = map(self.ft, audience(self.xt, du))
        self.lp, self.ld = self.pop.log1p(), self.degree.log1p()
        self.raw_i = 1.0 / (self.pop + 3.0).sqrt()
        self.raw_u = 1.0 / (self.degree + 2.0).sqrt()
        self.pu, self.pi = 1.0 / (self.degree + 3.0), 1.0 / (self.pop + 3.0)
        self.return_diag = self.votes(self.pu[None, :])
        self.du = self.degree.clamp_min(1.0).rsqrt()
        self.di = self.pop.clamp_min(1.0).rsqrt()
        self.rrw = self.ft(WEIGHTS)
        self.n_visible = int(self.active.sum())
        self.history = du
        self.limits = self.n_visible - du[users]

    def ft(self, value):
        return torch.as_tensor(value, device=self.dev, dtype=torch.float32)

    def votes(self, mat):
        return torch.sparse.mm(self.tx, mat.T.contiguous()).T.contiguous()

    def peers(self, mat):
        return torch.sparse.mm(self.sx, mat.T.contiguous()).T.contiguous()

    def filters(self, seen, u):
        """Parallel FaGSP filters, F(M)=2M-M^2. Use raw R at BOTH endpoints.

        B=Du^(-1/2) R Di^(-1/2), G=B.T B, H=B B.T.
        Evaluate R F(G) and F(H) R without constructing G or H.
        Clipping negative scores here would discard useful differences.
        """

        def item_step(y):
            return self.votes(self.peers(y * self.di) * self.du.square()) * self.di

        rg = item_step(seen)
        item = 2.0 * rg - item_step(rg)
        h = self.peers(seen * self.di.square()) * self.du * self.du[u, None]
        hh = self.peers(self.votes(h * self.du) * self.di.square()) * self.du
        hr = self.votes(h)
        user = 2.0 * hr - self.votes(hh)
        return item, user, rg, hr

    @torch.no_grad()
    def batch(self, start, stop):
        """Score all items. Direct and longer paths use different degree penalties."""
        us = self.users[start:stop]
        u = torch.as_tensor(us, device=self.dev, dtype=torch.long)
        b = len(us)
        rows = torch.arange(b, device=self.dev)
        seen = self.ft(self.x[us].toarray())
        mask = seen.bool() | (self.pop[None, :] == 0)
        mat = self.h[start:stop].clone()
        mat[rows, u] = 0
        ease = -self.votes(mat) * 65.0 / self.den
        als_score = self.au[u] @ self.ai.T
        cascade = self.left[start:stop] @ self.right.T
        # The unpenalized three-edge mass previously available only AFTER
        # shortlisting. All direct paths through less active middle nodes count.
        evidence = self.peers(seen * self.raw_i)
        evidence[rows, u] = 0
        rare = self.votes(evidence * self.raw_u)
        sharp = self.votes((evidence * self.raw_u).pow(2.6)) / (self.pop + 2.0).pow(0.18)
        wide = self.votes((evidence * self.raw_u).pow(1.35)) / (self.pop + 2.0).pow(0.31)
        walk = self.votes(self.peers(seen * self.pi.pow(0.60)) * self.pu.pow(0.65))
        walk = walk / (self.pop + 3.0).pow(0.25)

        # u-h-v-j-w-i. Require j outside history, v != w and j != i.
        # Subtract the v=w contribution, subtract j=i, then add back their
        # intersection. On unseen endpoints this is exact for these weights.
        peer = self.peers(seen * self.pi) * self.pu
        peer[rows, u] = 0
        three = self.votes(peer).masked_fill(mask, 0.0)
        middle = three * self.pi
        no_repeat = self.peers(middle) - peer * self.peers((~mask).float() * self.pi)
        five = (
            self.votes(no_repeat * self.pu)
            - middle * self.return_diag
            + self.votes(peer * self.pu) * self.pi
        )
        five.masked_fill_(mask, 0.0).clamp_min_(0.0)
        # One more item diffusion with the diagonal removed. This last
        # transition need not avoid every previously visited node.
        t = five * self.pi
        seven = (self.votes(self.peers(t) * self.pu) - t * self.return_diag).clamp_min_(0.0)
        # Condition the path u-j-v-i on how strongly v's allocations for
        # j and i agree. This can suppress a path across unrelated interests.
        shared = interest_paths(self.z, self.zt, seen * self.raw_i).masked_fill_(mask, 0.0)
        frac = (shared / rare.clamp_min(1e-10)).clamp_(0.0, 1.0)
        # A distinct positive branch for items without a short path.
        # Here the bridge must be unseen. Remove j=i in the second walk.
        # For an endpoint lacking a direct path, v=w is already impossible.
        middle = shared * self.pi
        long_interest = (self.votes(self.peers(middle) * self.pu) - middle * self.return_diag).clamp_min_(
            0.0
        )
        long_interest = long_interest / (self.pop + 3.0).pow(0.42)
        si, su, short_i, short_u = self.filters(seen, u)
        topic = self.theta[u] @ self.phi.T
        lift = topic / (self.pop + 4.0).pow(0.55)
        affinity = self.ut[u] @ self.it.T
        channels = [
            ease,
            als_score,
            rare,
            walk,
            sharp,
            wide,
            five / (self.pop + 3.0).pow(0.28),
            seven / (self.pop + 3.0).pow(0.42),
            topic,
            lift,
            si,
            su,
            cascade,
            shared,
            long_interest,
        ]

        # Only visible, unseen items enter the normalizers or ranks.
        def norm(s):
            t0 = s.masked_fill(mask, 0.0)
            return t0 / t0.abs().amax(1, keepdim=True).clamp_min(1e-10)

        base = [torch.asinh(15.0 * norm(s)) for s in channels]

        def rep(s):
            return s[u, None]

        lp, ld = self.lp[None, :], rep(self.ld)
        prior = lp + ld - math.log(4.0 * self.x.nnz)
        base.extend(
            [
                ld,
                lp,
                prior,
                rep(self.ue),
                self.ie[None, :],
                rep(self.hp),
                rep(self.hs),
                self.ap[None, :],
                self.asp[None, :],
                lp - rep(self.hp),
                ld - self.ap[None, :],
                rep(self.un),
                self.inorm[None, :],
                affinity,
                rep(self.um),
                self.im[None, :],
                five / (five + three + 1e-9),
                (rare > 0).float(),
                torch.log1p(1e4 * five) - torch.log1p(1e4 * three),
                torch.log1p(topic * self.x.nnz / (self.pop + 1.0)),
                torch.log1p(rare.sum(1, keepdim=True) / (self.degree[u, None] + 1.0)),
                self.pop.log1p()[None, :] - self.ap[None, :],
                frac,
                norm(si) * norm(su),
                (si / short_i.clamp_min(1e-9)).clamp(-3.0, 2.0),
                (su / short_u.clamp_min(1e-9)).clamp(-3.0, 2.0),
                ((long_interest > 0) & (rare == 0)).float(),
                torch.log1p(shared * 1e3) - torch.log1p(rare * 1e3),
            ]
        )
        return us, u, mask, channels, base

    def baseline(self, channels, mask, depth):
        votes = torch.zeros_like(channels[0])
        weights = 25.0 / (25.0 + torch.arange(depth, device=self.dev))
        heads = []
        for j, s in enumerate(channels):
            top = (s + self.lp * 1e-10).masked_fill(mask, -torch.inf).topk(depth, 1).indices
            votes.scatter_add_(1, top, self.rrw[j] * weights.expand(len(s), -1))
            heads.append(top)
        return votes.masked_fill_(mask, -torch.inf), heads


def gather_features(base, r, c):
    """Gather arbitrary pairs without expanding singleton feature axes."""
    return torch.stack([v.expand_as(base[0])[r, c] for v in base], -1)


class CatalogNet(nn.Module):
    """Direct log odds for a random hidden interaction from observable signals."""

    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = nn.Sequential(
            nn.Linear(len(SIGNALS), 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        self.prior = SIGNALS.index("prior")

    def forward(self, f):
        h = ((f - self.mu) / self.sd).clamp(-8.0, 8.0)
        return f[..., self.prior] + self.net(h).squeeze(-1)


@torch.no_grad()
def router_examples(bank, truth, a):
    """Keep all reachable positives, 160 hard items and 192 uniform tail items.

    Sampling depends on labels here ONLY in the retriever's own training loss.
    Outside the hard set each positive is retained with probability 1, each
    unlabeled comparison with q. Hence sampled log odds = full log odds - log q.
    The offset is removed at prediction time. Rows with no *retrievable*
    positives still contribute comparisons. NDCG normalization uses full truth.
    """
    data = []
    hit_tail, hit_total = 0, 0
    for lo in range(0, len(bank.users), a.infer_batch):
        hi = min(len(bank.users), lo + a.infer_batch)
        us, _, mask, channels, base = bank.batch(lo, hi)
        minimum = int(bank.limits[lo:hi].min())
        hard_n = min(160, minimum // 2)
        random_n = min(192, minimum - hard_n)
        if random_n < 1:
            raise ValueError("Empty comparison stratum")
        pool, _ = bank.baseline(channels, mask, min(360, minimum))
        hard = torch.zeros_like(mask)
        hard.scatter_(1, pool.topk(hard_n, 1).indices, True)
        y = bank.ft(truth[us].toarray())
        pos = (y > 0) & ~mask
        chosen = hard | pos
        noise = torch.rand_like(y).masked_fill_(mask | hard, -1.0)
        chosen.scatter_(1, noise.topk(random_n, 1).indices, True)
        r, c = torch.where(chosen)
        f = gather_features(base, r, c)
        q = random_n / (~(mask | hard)).float().sum(1)
        offset = torch.where(hard[r, c], 0.0, -q[r].log())
        denom = bank.ft(IDCG[np.minimum(20, np.diff(truth.indptr)[us])])
        w = denom[r].reciprocal()
        hit_tail += int((pos & ~hard).sum())
        hit_total += int(pos.sum())
        data.append(torch.cat((f, y[r, c, None], offset[:, None], w[:, None]), 1).cpu())
        del channels, base, pool, y, noise, f, hard, chosen, pos, mask, _
    return torch.cat(data), dict(
        rows=sum(len(t) for t in data), positive_pairs=hit_total, positives_outside_hard_set=hit_tail
    )


def train_router(x, a, folder, seed):
    """Use only catalog parameters checked against this exact visible graph."""
    path = folder / "catalog.pt"
    net = CatalogNet(torch.zeros(len(SIGNALS)), torch.ones(len(SIGNALS))).to(a.device)
    if path.is_file():
        ck = load_state(path, a.device)
        net.load_state_dict(ck["state"])
        return net.eval(), ck["info"]
    seed_torch(seed, a.device)
    # Use a single independent nested mask. No label of the outer or ranker
    # task is passed to this function. The held edges here all originate in x.
    # Mask 20% of the edges of half the users. Hold out about 10% of
    # the graph, preserving complete neighbors outside the query block.
    # No use of an outer label or ranker label, even when users overlap.
    group = np.random.default_rng(seed + 13).permutation(x.shape[0])[: max(1, x.shape[0] // 2)]
    sub, labels = selection_mask(x, group, seed)
    users = np.flatnonzero((np.diff(labels.indptr) > 0) & (np.diff(sub.indptr) > 0))
    if not len(users):
        raise ValueError("No catalog training queries")
    bank = CatalogBank(sub, users, a, folder / "catalog_fit", seed + 12)
    log(folder.name, "sampling full-catalog comparisons for", len(users), "queries")
    seed_torch(seed + 16, a.device)
    rows, info = router_examples(bank, labels, a)
    info.update(
        support=graph_info(sub, users),
        queries=len(users),
        graph=fingerprint(sub),
        labels=fingerprint(labels),
        mixture=bank.trace,
        interest_graph=bank.interest_info,
        sampled_loss=[],
        before_edges=int(x.nnz),
        after_edges=int(sub.nnz),
        fraction_visible=float(sub.nnz / x.nnz),
    )
    del bank
    clear(a)
    # The complete examples fit on a single T4 at this dataset size.
    rows = rows.to(a.device)
    stats = rows[::8, : len(SIGNALS)]
    mu = stats.mean(0)
    sd = stats.std(0, unbiased=False).clamp_min(0.04)
    seed_torch(seed + 20, a.device)
    net = CatalogNet(mu, sd).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    mid = folder / "catalog_latest.pt"
    first = 0
    if mid.is_file():
        try:
            ck = load_state(mid)
            if (
                ck["graph"] != info["graph"]
                or ck["labels"] != info["labels"]
                or not 0 < ck["step"] < a.router_epochs
            ):
                raise ValueError("Router key mismatch")
            finite_state(net, ck["state"])
            opt.load_state_dict(ck["optimizer"])
            first = ck["step"]
            info["sampled_loss"] = ck["loss"]
            reuse_log(a, "V015", folder.name, "catalog epoch " + str(first))
        except Exception as exc:
            reuse_log(a, "V015", folder.name, "router optimizer", "restart " + type(exc).__name__)
            mid.replace(folder / ("catalog_" + uuid.uuid4().hex + ".bad"))
            first = 0
            info["sampled_loss"] = []
            seed_torch(seed + 20, a.device)
            net = CatalogNet(stats.mean(0), stats.std(0, unbiased=False).clamp_min(0.04)).to(a.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    for ep in range(first, a.router_epochs):
        a.report["active"] = dict(phase="catalog", stage=folder.name, epoch=ep + 1)
        seed_torch(seed + 2000 + ep, a.device)
        order = torch.randperm(len(rows), device=a.device)
        total = torch.zeros((), device=a.device)
        for ix in order.split(8192):
            block = rows.index_select(0, ix)
            logits = net(block[:, :-3]) + block[:, -2]
            loss = F.binary_cross_entropy_with_logits(
                logits, block[:, -3], weight=block[:, -1], reduction="sum"
            ) / len(ix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(ix)
            batch_event(a, loss, 0.003)
        info["sampled_loss"].append(float(total) / len(rows))
        if ep + 1 < a.router_epochs:
            save_state(
                mid,
                dict(
                    state=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=ep + 1,
                    loss=info["sampled_loss"],
                    graph=info["graph"],
                    labels=info["labels"],
                ),
            )
            make_inventory(a)
        if ep == 0 or ep + 1 == a.router_epochs:
            log(
                folder.name,
                "catalog epoch",
                ep + 1,
                "weighted sampled BCE",
                round(info["sampled_loss"][-1], 6),
            )
    save_state(path, {"state": net.state_dict(), "info": info})
    mid.unlink(missing_ok=True)
    return net.eval(), info


@torch.no_grad()
def score_every_item(net, base, mask):
    # Tile the catalog to avoid a [users, all items, all features] allocation.
    b, m = mask.shape
    out = torch.empty((b, m), device=mask.device)
    for l in range(0, m, 2048):
        h = min(l + 2048, m)
        tiles = [v[:, l:h] if v.shape[1] > 1 else v for v in base]
        f = torch.stack([t.expand(b, h - l) for t in tiles], dim=2)
        out[:, l:h] = net(f)
    return out.masked_fill_(mask, -torch.inf)


@torch.no_grad()
def interest_features(bank, us, u, c):
    """Does this candidate fit one part of a long profile or all of it?
    Each item is described by the posterior allocation of its observed edges.
    Pairwise comparisons use a bounded history sample. Mixtures, graph scores
    and the exact path counts use the entire profile.
    """
    width = max(1, min(128, int(bank.history[us].max())))
    h = np.zeros((len(us), width), np.int64)
    nz = np.zeros_like(h, bool)
    for j, user in enumerate(us):
        seq = bank.x.indices[bank.x.indptr[user] : bank.x.indptr[user + 1]]
        if len(seq) > width:
            # Choose across the popularity range, with no ID features.
            order = np.argsort(bank.xt.indptr[seq + 1] - bank.xt.indptr[seq], kind="stable")
            seq = seq[order[np.linspace(0, len(seq) - 1, width, dtype=int)]]
        h[j, : len(seq)] = seq
        nz[j, : len(seq)] = True
    h = torch.as_tensor(h, device=bank.dev)
    valid = torch.as_tensor(nz, device=bank.dev)[:, None, :]
    count = valid.sum(2).clamp_min(1)
    parts = []
    sims = []
    for mat in (bank.it, bank.il):
        sim = torch.bmm(mat[c], mat[h].transpose(1, 2))
        vals = sim * valid
        mean = vals.sum(2) / count
        top = sim.masked_fill(~valid, -2.0).topk(min(width, 3), 2).values
        top.masked_fill_(top < -1.5, 0.0)
        sd = ((vals.square().sum(2) / count - mean.square()).clamp_min(0.0)).sqrt()
        parts.extend([top[..., 0], mean, top.sum(2) / count.clamp_max(3), sd])
        sims.append(vals)
    topic, cosine = sims
    parts += [
        (topic > 0.50).float().sum(2) / count,
        parts[0] - parts[1],
        (topic * cosine).sum(2) / count,
        (topic * bank.raw_i[h][:, None, :]).sum(2) / count,
    ]
    # Only compatible topics contribute. The squared shares quantify how
    # concentrated the match is, even if the user's total profile is diverse.
    match = bank.theta[u, None, :] * bank.phi[c]
    share = match / match.sum(2, keepdim=True).clamp_min(1e-12)
    parts += [
        share.square().sum(2),
        (share * bank.theta[u, None, :]).sum(2),
        share.amax(2),
        ((bank.ut[u, None, :] * bank.it[c]) ** 2).sum(2),
    ]
    return parts


@njit
def _inverse13(g):
    """Small SPD inverse by Cholesky. Only the lower triangle of g is supplied."""
    h = g.shape[0]
    for i in range(h):
        for j in range(i + 1):
            z = g[i, j]
            for k in range(j):
                z -= g[i, k] * g[j, k]
            if i == j:
                g[i, i] = math.sqrt(max(1e-12, z))
            else:
                g[i, j] = z / g[j, j]
    # Solve L Q = I, then reuse g for Q.T @ Q.
    q = np.zeros((h, h), np.float64)
    for i in range(h):
        q[i, i] = 1.0 / g[i, i]
        for j in range(i):
            z = 0.0
            for k in range(j, i):
                z += g[i, k] * q[k, j]
            q[i, j] = -z * q[i, i]
    for i in range(h):
        for j in range(i + 1):
            z = 0.0
            for k in range(i, h):
                z += q[k, i] * q[k, j]
            g[i, j] = z
            g[j, i] = z
    return g


@njit(nogil=True)
def pair_influence(gram, pair_n, head, link, column, peers, weight):
    """Local signed higher-order ridge, inspired by Steck & Liang (RecSys 2021).
    https://doi.org/10.1145/3460231.3474273
    Extend a query's singleton design Z by up to 12 supported AND columns.
    Z excludes u. Candidate audiences and all held labels are absent here.
    For A=[Z,C] precompute W A (A'WA+D)^-1 1 once. A binary response
    prediction is then a sum over its audience. Pair penalties are stronger.
    The lower triangle of gram already contains the penalized singleton block.
    """
    h = len(gram)
    count = 0
    scores = np.zeros(h * h, np.float64)
    for i in range(h):
        for j in range(i):
            if pair_n[i, j] < 4:
                continue
            # Require repetition. Reward weighted support and joint specificity.
            scores[i * h + j] = gram[i, j] / ((gram[i, i] * gram[j, j]) ** 0.25)
            count += 1
    p = min(12, count)
    masks = np.zeros(len(head), np.int32)
    new = np.zeros(len(head), np.float64)
    if not p:
        return p, masks, new
    top = np.argsort(-scores)[:p]
    flags = np.zeros((h, h), np.int32)
    for b in range(p):
        flags[top[b] // h, top[b] % h] = 1 << b
    mat = np.zeros((h + p, h + p), np.float64)
    mat[:h, :h] = gram
    for v in peers:
        s = head[v]
        active = 0
        while s >= 0:
            t = link[s]
            while t >= 0:
                active |= flags[column[s], column[t]]
                t = link[t]
            s = link[s]
        masks[v] = active
        if active == 0:
            continue
        for b in range(p):
            if active & (1 << b):
                s = head[v]
                while s >= 0:
                    mat[h + b, column[s]] += weight[v]
                    s = link[s]
                for c in range(b + 1):
                    if active & (1 << c):
                        mat[h + b, h + c] += weight[v]
    for b in range(p):
        mat[h + b, h + b] += 12.0 + 0.25 * mat[h + b, h + b]
    inv = _inverse13(mat)
    z = np.zeros(h + p, np.float64)
    for i in range(h + p):
        for j in range(h + p):
            z[i] += inv[i, j]
    for v in peers:
        s = head[v]
        val = 0.0
        while s >= 0:
            val += z[column[s]]
            s = link[s]
        for b in range(p):
            if masks[v] & (1 << b):
                val += z[h + b]
        new[v] = val * weight[v]
    return p, masks, new


@njit(nogil=True)
def pair_response(out, n, masks, new, base, support, score):
    # Read only peers in both this candidate's audience and the local design.
    out[5] = score
    out[9] = score
    if n == 0:
        return
    out[0] = math.log1p(n)
    if len(support) == 0:
        return
    by_pair = np.zeros(n, np.int32)
    witnesses = 0
    value, pos, neg, peak = 0.0, 0.0, 0.0, 0.0
    for v in support:
        if masks[v]:
            witnesses += 1
            for b in range(n):
                if masks[v] & (1 << b):
                    by_pair[b] += 1
        value += new[v]
        peak = max(peak, new[v])
        shift = new[v] - base[v]
        pos += max(0.0, shift)
        neg += max(0.0, -shift)
    out[1] = witnesses / (len(support) + 3.0)
    out[2] = math.log1p((by_pair > 0).sum())
    out[3] = math.log1p(by_pair.max())
    out[4] = math.log1p(witnesses)
    out[5] = value
    out[6] = value - score
    out[7] = pos
    out[8] = neg
    out[9] = value - peak


@njit(nogil=True)
def _conditional13(up, ui, ip, iu, users, candidates):
    """Fit all candidate responses against the same query-specific design.

    X[v,j] indicates a peer v who consumed history item j. The query user
    never enters X. For a candidate's binary audience y, the prediction is
    1' beta, where beta = (X'WX + D)^-1 X'Wy. The two deletion diagnostics
    hold the selected history, weights and penalty fixed. No refits needed.
    """
    batch, width = candidates.shape
    out = np.zeros((batch, width, LOCAL13_DIM), np.float32)
    extra = np.zeros((batch, width, PAIR_DIM), np.float32)
    single = np.zeros(len(up) - 1, np.float64)
    n = len(up) - 1
    head = np.full(n, -1, np.int32)
    peers = np.empty(n, np.int32)
    support = np.empty(n, np.int32)
    influence = np.empty(n, np.float64)
    weight = np.empty(n, np.float64)
    for v in range(n):
        weight[v] = math.sqrt(32.0 / (12.0 + up[v + 1] - up[v]))
    for row in range(batch):
        u = users[row]
        du = up[u + 1] - up[u]
        if du == 0:
            continue
        usable = np.empty(du, np.int32)
        degree = np.empty(du, np.int32)
        m = 0
        for t in range(up[u], up[u + 1]):
            j = ui[t]
            d = ip[j + 1] - ip[j] - 1
            if d > 0:
                usable[m] = j
                degree[m] = d
                m += 1
        if m == 0:
            continue
        # Keep both rare and popular evidence in very long histories.
        h = min(48, m)
        anchors = np.empty(h, np.int32)
        if m > h:
            order = np.argsort(degree[:m])
            for i in range(h):
                anchors[i] = usable[order[(2 * i + 1) * m // (2 * h)]]
        else:
            for i in range(h):
                anchors[i] = usable[i]
        edges = 0
        for j in anchors:
            edges += ip[j + 1] - ip[j] - 1
        # A short linked list per touched peer stores the nonzero columns
        # of that peer's row of X. Build X'WX as each new column arrives.
        column = np.empty(edges, np.int32)
        link = np.empty(edges, np.int32)
        gram = np.zeros((h, h), np.float64)
        pair_n = np.zeros((h, h), np.int32)
        nptr, npeer = 0, 0
        for i in range(h):
            j = anchors[i]
            for t in range(ip[j], ip[j + 1]):
                v = iu[t]
                if v == u:
                    continue
                w = weight[v]
                gram[i, i] += w
                p = head[v]
                if p < 0:
                    peers[npeer] = v
                    npeer += 1
                while p >= 0:
                    pair_n[i, column[p]] += 1
                    gram[i, column[p]] += w
                    p = link[p]
                column[nptr] = i
                link[nptr] = head[v]
                head[v] = nptr
                nptr += 1
            gram[i, i] += 3.0 + 0.08 * gram[i, i]
        pairs, memberships, joint = pair_influence(
            gram, pair_n, head, link, column, peers[:npeer], weight
        )
        inv = _inverse13(gram)
        r = np.zeros(h, np.float64)
        for i in range(h):
            for j in range(h):
                r[i] += inv[i, j]
        # Prediction is also a sum of per-consumer contributions a_v.
        # Center it against independent draws of peers proportional to
        # their visible edge counts. This is a scale feature, not a p-value.
        mean, second = 0.0, 0.0
        for t in range(npeer):
            v = peers[t]
            s, leverage = 0.0, 0.0
            p = head[v]
            while p >= 0:
                i = column[p]
                s += r[i]
                leverage += inv[i, i]
                q = link[p]
                while q >= 0:
                    leverage += 2.0 * inv[i, column[q]]
                    q = link[q]
                p = link[p]
            av = weight[v] * s
            single[v] = av
            influence[v] = av / max(1e-10, 1.0 - weight[v] * leverage)
            mass = (up[v + 1] - up[v]) / (len(ui) - du)
            mean += mass * av
            second += mass * av * av
        var = max(0.0, second - mean * mean)
        rhs = np.empty(h, np.float64)
        beta = np.empty(h, np.float64)
        for k in range(width):
            c = candidates[row, k]
            rhs.fill(0.0)
            ns = 0
            total = 0.0
            for t in range(ip[c], ip[c + 1]):
                v = iu[t]
                if v == u:
                    continue
                w = weight[v]
                total += w
                p = head[v]
                if p < 0:
                    continue
                support[ns] = v
                ns += 1
                while p >= 0:
                    rhs[column[p]] += w
                    p = link[p]
            dc = ip[c + 1] - ip[c]  # candidates are unseen in the visible CSR
            baseline = dc * mean
            scale = math.sqrt(dc * var + 1e-6)
            if ns == 0:
                extra[row, k, 0] = math.log1p(pairs)
                out[row, k, 1] = max(-30.0, min(30.0, -baseline / scale))
                continue
            beta.fill(0.0)
            for i in range(h):
                if rhs[i] > 0.0:
                    for j in range(h):
                        beta[j] += rhs[i] * inv[i, j]
            score, energy, peak, neg = 0.0, 0.0, 0.0, 0.0
            loss, mass_a, sumsq_a = 0.0, 0.0, 0.0
            for i in range(h):
                b = beta[i]
                score += b
                energy += b * rhs[i]
                peak = max(peak, b)
                neg += max(0.0, -b)
                # Block inverse identity for dropping history column i.
                diff = b * r[i] / inv[i, i]
                loss = max(loss, diff)
                mass_a += abs(diff)
                sumsq_a += diff * diff
            worst, gain, mass_v, sumsq_v = 0.0, 0.0, 0.0, 0.0
            for t in range(ns):
                v = support[t]
                fitted = 0.0
                p = head[v]
                while p >= 0:
                    fitted += beta[column[p]]
                    p = link[p]
                # Sherman-Morrison change after removing a supporting peer.
                diff = influence[v] * (1.0 - fitted)
                worst = max(worst, diff)
                gain = max(gain, -diff)
                mass_v += abs(diff)
                sumsq_v += diff * diff
            out[row, k, 0] = score
            out[row, k, 1] = max(-30.0, min(30.0, (score - baseline) / scale))
            out[row, k, 2] = energy / (total + 1e-10)
            out[row, k, 3] = peak
            out[row, k, 4] = neg
            out[row, k, 5] = loss
            out[row, k, 6] = score - loss
            out[row, k, 7] = sumsq_a / (mass_a * mass_a + 1e-12)
            out[row, k, 8] = worst
            out[row, k, 9] = score - worst
            out[row, k, 10] = sumsq_v / (mass_v * mass_v + 1e-12)
            pair_response(extra[row, k], pairs, memberships, joint, single, support[:ns], score)
            out[row, k, 11] = gain
        for t in range(npeer):
            head[peers[t]] = -1
    return out, extra


def conditional13(x, xt, users, candidates):
    return _conditional13(x.indptr, x.indices, xt.indptr, xt.indices, users, candidates)


@njit
def _local_columns(up, ui, ip, iu, w, tie, width, sweeps, l1, l2):
    """Screen each target column and solve its restricted positive elastic net."""
    n, m = len(up) - 1, len(ip) - 1
    # Compressed output is column-major, with at most width sources per target.
    ptr = np.zeros(m + 1, np.int32)
    sources = np.empty(m * width, np.int32)
    values = np.empty(m * width, np.float32)
    nz = 0
    diagonal = np.full(m, l2, np.float64)
    for j in range(m):
        for p in range(ip[j], ip[j + 1]):
            diagonal[j] += w[iu[p]]
    # Reuse all large work areas across targets. No item-by-item dense matrix.
    co = np.zeros(m, np.float64)
    ids = np.empty(m, np.int32)
    priority = np.empty(m, np.float64)
    cols = np.empty(width, np.int32)
    gram = np.empty((width, width), np.float64)
    beta = np.empty(width, np.float64)
    rhs = np.empty(width, np.float64)
    owners = np.empty((n, width), np.int16)
    count = np.zeros(n, np.int32)
    touched = np.empty(n, np.int32)
    for j in range(m):
        # Every source with nonzero overlap is considered, excluding j itself.
        size = 0
        for p in range(ip[j], ip[j + 1]):
            u = iu[p]
            for t in range(up[u], up[u + 1]):
                i = ui[t]
                if i != j:
                    if co[i] == 0.0:
                        ids[size] = i
                        size += 1
                    co[i] += w[u]
        # A predictor with overlap <= l1 cannot enter a nonnegative solution.
        # Screen by the reduction in objective from fitting one source alone.
        active = 0
        for t in range(size):
            i = ids[t]
            if co[i] > l1:
                ids[active] = i
                gain = (co[i] - l1) ** 2 / diagonal[i]
                priority[active] = -gain * (1.0 + 1.0e-12 * tie[i])
                active += 1
            else:
                co[i] = 0.0
        if active == 0:
            ptr[j + 1] = nz
            continue
        k = min(active, width)
        order = np.argsort(priority[:active])
        for a in range(k):
            i = ids[order[a]]
            cols[a] = i
            beta[a] = 0.0
            rhs[a] = co[i] - l1
        for t in range(active):
            co[ids[t]] = 0.0
        # Exact weighted off-diagonal Gram among these sources. Include all
        # users who hold a source, even users without the target interaction.
        nt = 0
        for a in range(k):
            i = cols[a]
            for b in range(a + 1):
                gram[a, b] = 0.0
            for p in range(ip[i], ip[i + 1]):
                u = iu[p]
                prev = count[u]
                if prev == 0:
                    touched[nt] = u
                    nt += 1
                for t in range(prev):
                    gram[a, owners[u, t]] += w[u]
                owners[u, prev] = a
                count[u] = prev + 1
            for b in range(a):
                gram[b, a] = gram[a, b]
        for t in range(nt):
            count[touched[t]] = 0
        # Cyclic coordinate descent. rhs holds the current partial correlation
        # minus l1. The diagonal is applied once in the denominator.
        for _step in range(sweeps):
            largest = 0.0
            for a in range(k):
                update = max(0.0, rhs[a] / diagonal[cols[a]])
                delta = update - beta[a]
                if delta != 0.0:
                    beta[a] = update
                    largest = max(largest, abs(delta))
                    for b in range(k):
                        rhs[b] -= delta * gram[a, b]
            if largest < 1.0e-5:
                break
        for a in range(k):
            if beta[a] > 1.0e-6:
                sources[nz] = cols[a]
                values[nz] = beta[a]
                nz += 1
        ptr[j + 1] = nz
    return ptr, sources[:nz], values[:nz]


def fit_local_items(x, folder):
    """Weighted, screened SLIM for the visible binary CSR graph only.

    Adapted from Ning and Karypis, SLIM, ICDM 2011, doi:10.1109/ICDM.2011.134.
    For target j minimize .5 sum_u w_u (X_uj - (X b)_u)^2 +
    l1 sum_i b_i + .5 l2 ||b||^2 over selected sources with b>=0 and b_j=0.
    A mild activity correction caps the influence of very long histories.
    Returns CSR with W[source,target] so X[users] @ W gives item scores.
    """
    m = x.shape[1]
    width, sweeps = (96, 18)
    path = folder / f"local_items_{width}_{fingerprint(x)[:16]}.npz"
    if path.is_file():
        pack = load_arrays(path)
        model = sp.csr_matrix((pack["v"], pack["i"], pack["p"]), shape=(m, m))
    else:
        xt = x.T.tocsr()
        w = np.sqrt(44.0 / (24.0 + np.diff(x.indptr))).clip(0.25, 1.35)
        # Seeded jitter only breaks equivalent screening scores.
        tie = np.random.default_rng(12141).random(m)
        log(folder.name, "screened SLIM, maximum sources per target", width)
        p, i, v = _local_columns(
            x.indptr, x.indices, xt.indptr, xt.indices, w, tie, width, sweeps, 0.35, 12.0
        )
        model = sp.csc_matrix((v, i, p), shape=(m, m)).tocsr()
    if not np.isfinite(model.data).all() or (model.data < 0.0).any() or model.diagonal().any():
        raise ArithmeticError("Invalid screened SLIM coefficients")
    if not path.is_file():
        save_arrays(path, p=model.indptr, i=model.indices, v=model.data)
    return model


@njit
def motif_features(up, ui, ip, iu, users, candidates):
    """Evidence from groups of witnesses in the visible binary graph only.

    For query u, an anchor is a visible item of u. A witness v consumed
    at least one anchor and the unseen candidate i. Let k_v be the number
    of anchors shared with u. Cohort statistics compare witnesses to peers
    with the same overlap class and at least one item outside u's history.

    For an anchor pair (j,h), T is the number of eligible peers who retain
    that pair, and t counts those who also consumed i. Sum choose(t,2)
    counts closed rectangles on two anchors and two distinct witnesses.
    Two witnesses who agree only on one anchor cannot close a rectangle.
    Both t and T use the same label-blind, candidate-independent pruning.
    """
    batch, width = candidates.shape
    out = np.zeros((batch, width, MOTIF_DIM), np.float32)
    du, di = np.diff(up), np.diff(ip)
    n = len(du)
    anchor_cap, peer_cap = 48, 6
    overlap = np.zeros(n, np.int32)
    present = np.empty(n, np.int32)
    sole = np.empty(n, np.int32)
    rarity = np.empty(n, np.float64)
    joint = np.empty(n, np.float64)
    surprise = np.empty(n, np.float64)
    kept = np.empty(n, np.int32)
    slots = np.empty((n, peer_cap), np.int32)
    pair_total = np.empty(anchor_cap * anchor_cap, np.int32)
    pair_count = np.empty_like(pair_total)
    stamp = np.empty_like(pair_total)
    for b in range(batch):
        u = users[b]
        history = ui[up[u] : up[u + 1]]
        nh = len(history)
        if nh == 0:
            continue
        overlap.fill(0)
        seen = 0
        stubs = 0.0
        for a in range(nh):
            j = history[a]
            stubs += di[j] - 1
            w = 1.0 / math.sqrt(di[j] + 3.0)
            for p in range(ip[j], ip[j + 1]):
                v = iu[p]
                if v == u:
                    continue
                if overlap[v] == 0:
                    present[seen] = v
                    seen += 1
                    sole[v] = a
                    rarity[v] = 0.0
                    joint[v] = 0.0
                    kept[v] = 0
                # Sum w_j*w_h over all unordered shared pairs in one pass.
                joint[v] += rarity[v] * w
                rarity[v] += w
                overlap[v] += 1

        # Approximate configuration-model baseline. The candidate consumes
        # one slot in v's profile. The other slots hit anchors at rate rho.
        # Poisson deviance is used as an effect size, not a p-value.
        rho = stubs / max(1, len(ui) - nh)
        single_pool = multi_pool = 0
        for t in range(seen):
            v = present[t]
            k = overlap[v]
            lam = max(1.0e-10, (du[v] - 1.0) * rho)
            surprise[v] = k * math.log(k / lam) - k + lam if k > lam else 0.0
            joint[v] /= math.sqrt(du[v] + 2.0)
            if du[v] > k:
                if k == 1:
                    single_pool += 1
                else:
                    multi_pool += 1
        prior = (multi_pool + 1.0) / (single_pool + multi_pool + 2.0)

        # Select productive, relatively uncommon anchors only for the
        # rectangle computation. The first ten features use every anchor.
        coherence = np.zeros(nh, np.float64)
        utility = np.zeros(nh, np.float64)
        for a in range(nh):
            j = history[a]
            count, mass = 0, 0.0
            for p in range(ip[j], ip[j + 1]):
                v = iu[p]
                if overlap[v] >= 2 and du[v] > overlap[v]:
                    count += 1
                    mass += 1.0 / math.sqrt(du[v] + 2.0)
            coherence[a] = count / (di[j] + 2.0)
            utility[a] = mass / (di[j] + 2.0) ** 0.75
        order = np.argsort(-utility)
        pair_total.fill(0)
        stamp.fill(-1)
        for h in range(min(anchor_cap, nh)):
            a = order[h]
            if utility[a] <= 0.0:
                break
            j = history[a]
            for p in range(ip[j], ip[j + 1]):
                v = iu[p]
                if overlap[v] < 2 or du[v] <= overlap[v]:
                    continue
                r = kept[v]
                if r >= peer_cap:
                    continue
                for c in range(r):
                    pair_total[slots[v, c] * anchor_cap + h] += 1
                slots[v, r] = h
                kept[v] = r + 1

        for col in range(width):
            i = candidates[b, col]
            n1 = n2 = n3 = 0
            opportunities = paths_n = strength = peak = 0.0
            rare_mass = rare_peak = single_coherence = 0.0
            pair_mass = retained = distinct = repeated = 0.0
            closed = corroborated = best_rate = rate_sum = 0.0
            for p in range(ip[i], ip[i + 1]):
                v = iu[p]
                opportunities += du[v] - 1.0
                k = overlap[v]
                if k == 0:
                    continue
                paths_n += k
                strength += surprise[v]
                peak = max(peak, surprise[v])
                if k == 1:
                    n1 += 1
                    single_coherence += coherence[sole[v]]
                    continue
                n2 += 1
                if k >= 3:
                    n3 += 1
                rare_mass += joint[v]
                rare_peak = max(rare_peak, joint[v])
                pair_mass += k * (k - 1.0) * 0.5
                for c in range(1, kept[v]):
                    h = slots[v, c]
                    for d in range(c):
                        key = slots[v, d] * anchor_cap + h
                        # Stamp avoids clearing the full pair table per item.
                        if stamp[key] != col:
                            stamp[key] = col
                            pair_count[key] = 0
                            distinct += 1.0
                        prev = pair_count[key]
                        pair_count[key] = prev + 1
                        retained += 1.0
                        closed += prev
                        if prev == 1:
                            repeated += 1.0
                            corroborated += 2.0
                        elif prev > 1:
                            corroborated += 1.0
                        inv = 1.0 / (pair_total[key] + 4.0)
                        rate_sum += inv
                        best_rate = max(best_rate, (prev + 1.0) * inv)
            f = out[b, col]
            f[0] = math.log1p(n2)
            f[1] = math.log1p(n3)
            f[2] = math.log1p(100.0 * n2 / (multi_pool + 5.0))
            f[3] = math.log((n2 + 4.0 * prior) * (1.0 - prior) / ((n1 + 4.0 * (1.0 - prior)) * prior))
            f[4] = math.log1p(peak)
            f[5] = math.log1p(strength)
            f[6] = math.log1p(paths_n) - math.log1p(rho * opportunities)
            f[7] = math.log1p(50.0 * rare_mass)
            f[8] = math.log1p(50.0 * rare_peak)
            f[9] = single_coherence / max(1, n1)
            f[10] = retained / max(1.0, pair_mass)
            f[11] = math.log1p(distinct)
            f[12] = math.log1p(repeated)
            f[13] = math.log1p(closed)
            f[14] = best_rate
            f[15] = rate_sum / max(1.0, distinct)
            f[16] = corroborated / max(1.0, retained)
    return out


@njit
def anchor_geometry(up, ui, ip, iu, users, items, anchors, logits):
    """Candidate-to-candidate co-view graph, computed ONLY on visible edges.

    An anchor is a high catalog-scoring candidate. For each other candidate
    split supporting viewers according to whether they also intersect the
    user's history. Never let a candidate supply its own anchor vote.
    """
    n, k = items.shape
    width = anchors.shape[1]
    peers = np.zeros(len(up) - 1, np.uint8)
    head = np.empty(len(up) - 1, np.int32)
    du = np.diff(up)
    di = np.diff(ip)
    activity = 1.0 / np.sqrt(du + 3.0)
    counts = np.empty(width, np.int32)
    fresh = np.empty(width, np.int32)
    mass = np.empty(width, np.float64)
    salience = np.empty(width, np.float64)
    degree = np.empty(width, np.int32)
    summary = np.zeros((n, k, ANCHOR_DIM), np.float32)
    for b in range(n):
        u = users[b]
        head.fill(-1)
        peers.fill(0)
        for p in range(up[u], up[u + 1]):
            j = ui[p]
            for o in range(ip[j], ip[j + 1]):
                peers[iu[o]] = 1
        length = 0
        den = 0.0
        peak = logits[b, anchors[b, 0]]
        for t in range(width):
            a = anchors[b, t]
            j = items[b, a]
            degree[t] = di[j]
            length += di[j]
            w = math.exp(max(-8.0, min(0.0, 0.65 * (logits[b, a] - peak))))
            salience[t] = w
            den += w
        nxt = np.empty(length, np.int32)
        tag = np.empty(length, np.int32)
        loc = 0
        for t in range(width):
            j = items[b, anchors[b, t]]
            for p in range(ip[j], ip[j + 1]):
                v = iu[p]
                tag[loc] = t
                nxt[loc] = head[v]
                head[v] = loc
                loc += 1
        for l in range(k):
            i = items[b, l]
            counts.fill(0)
            fresh.fill(0)
            mass.fill(0.0)
            seen_peers = outside = 0
            for p in range(ip[i], ip[i + 1]):
                v = iu[p]
                r = head[v]
                found = False
                while r >= 0:
                    t = tag[r]
                    if anchors[b, t] != l:
                        counts[t] += 1
                        fresh[t] += 1 - int(peers[v])
                        mass[t] += activity[v]
                        found = True
                    r = nxt[r]
                if found:
                    if peers[v] == 0:
                        outside += 1
                    else:
                        seen_peers += 1
            z = den
            max_all = max_fresh = max_prior = 0.0
            avg_all = avg_fresh = mean_mass = 0.0
            shared = shared_fresh = 0
            for t in range(width):
                if anchors[b, t] == l:
                    z -= salience[t]
                    continue
                if counts[t] == 0:
                    continue
                norm = 1.0 / math.sqrt((di[i] + 4.0) * (degree[t] + 4.0))
                pair = counts[t] * norm
                independent = fresh[t] * norm
                max_all = max(max_all, pair)
                max_fresh = max(max_fresh, independent)
                max_prior = max(max_prior, pair - independent)
                avg_all += salience[t] * pair
                avg_fresh += salience[t] * independent
                mean_mass += salience[t] * mass[t] * norm
                shared += 1
                if fresh[t] > 0:
                    shared_fresh += 1
            z = max(z, 1.0e-8)
            g = summary[b, l]
            g[0], g[1], g[2] = max_all, max_fresh, max_prior
            g[3], g[4], g[5] = avg_all / z, avg_fresh / z, mean_mass / z
            g[6], g[7] = math.log1p(shared), math.log1p(shared_fresh)
            g[8], g[9] = math.log1p(seen_peers), math.log1p(outside)
            g[10] = (seen_peers + outside) / (di[i] + 2.0)
            g[11] = outside / (seen_peers + outside + 2.0)
    return summary


@njit
def local_projection(ptr, idx, colptr, rows, weight, jitter, cap):
    """Sparse coefficients A, same pattern as X. For each row u let Z be
    the columns in its history with row u removed. Compute
        a = (Z' W Z + diag(3 + .08 support))^{-1} 1.
    Then a' Z' W predicts ANY response column at a vector of ones, without
    solving a new regression for each endpoint. We also do this on X.T.
    """
    coef = np.zeros(len(idx), np.float32)
    head = np.full(len(weight), -1, np.int32)
    link = np.empty(len(idx), np.int32)
    col = np.empty(len(idx), np.int32)
    for u in range(len(ptr) - 1):
        first, end = ptr[u], ptr[u + 1]
        if first == end:
            continue
        # A singleton observed only by this row carries no transferable evidence.
        nz = np.empty(end - first, np.int32)
        key = np.empty(end - first, np.float64)
        size = 0
        for at in range(first, end):
            j = idx[at]
            degree = colptr[j + 1] - colptr[j]
            if degree > 1:
                nz[size] = at
                key[size] = degree + jitter[j]
                size += 1
        if size == 0:
            continue
        h = min(cap, size)
        anchors = np.empty(h, np.int32)
        if size > h:
            order = np.argsort(key[:size])
            for k in range(h):
                anchors[k] = nz[order[(2 * k + 1) * size // (2 * h)]]
        else:
            anchors[:] = nz[:h]
        g = np.zeros((h, h), np.float64)
        t = 0
        for k in range(h):
            j = idx[anchors[k]]
            for p in range(colptr[j], colptr[j + 1]):
                v = rows[p]
                if v == u:
                    continue
                w = weight[v]
                g[k, k] += w
                prev = head[v]
                while prev >= 0:
                    g[k, col[prev]] += w
                    prev = link[prev]
                link[t] = head[v]
                col[t] = k
                head[v] = t
                t += 1
            g[k, k] = 3.0 + 1.08 * g[k, k]
        inv = _inverse13(g)
        for k in range(h):
            at = anchors[k]
            coef[at] = inv[k].sum()
            j = idx[at]
            for p in range(colptr[j], colptr[j + 1]):
                head[rows[p]] = -1
    return coef


def two_sided(x, xt, folder, seed):
    path = folder / "local_ridge.npz"
    du, di = np.diff(x.indptr), np.diff(xt.indptr)
    wu, wi = np.sqrt(32.0 / (12.0 + du)), np.sqrt(22.0 / (8.0 + di))
    if path.is_file():
        cache = load_arrays(path)
        left, right = cache["left"], cache["right"]
    else:
        rng = np.random.default_rng(seed)
        left = local_projection(x.indptr, x.indices, xt.indptr, xt.indices, wu, rng.random(len(di)), 64)
        right = local_projection(xt.indptr, xt.indices, x.indptr, x.indices, wi, rng.random(len(du)), 64)
        save_arrays(path, left=left, right=right)

    def weighted(z, v):
        if len(v) != z.nnz or not np.isfinite(v).all():
            raise ValueError("Invalid local projection checkpoint")
        return sp.csr_matrix((v, z.indices, z.indptr), shape=z.shape)

    return weighted(x, left), weighted(xt, right), wu, wi


class LocalBank:
    """Unsupervised, independent of catalog parameters, ranks, anchors and labels."""

    def __init__(self, bank, folder, seed):
        self.slim = fit_local_items(bank.x, folder)
        left, right, wu, wi = two_sided(bank.x, bank.xt, folder, seed)
        self.a, self.b = left, sparse(right, bank.dev)
        self.wu, self.wi = bank.ft(wu), bank.ft(wi)

    def score(self, bank, us, u, mask):
        seen = bank.ft(bank.x[us].toarray())
        slim = bank.ft((bank.x[us] @ self.slim).toarray())
        left = bank.votes(bank.peers(bank.ft(self.a[us].toarray())) * self.wu)
        # On unseen endpoints the query item cannot contribute its own label.
        right = torch.sparse.mm(self.b, bank.peers(seen * self.wi).T.contiguous()).T.contiguous()
        cosine = bank.votes(bank.peers(seen * bank.raw_i)) * bank.raw_i
        # Nonlinear user voting. Discount overlap expected under degree mixing.
        overlap = bank.peers(seen)
        mass = (seen * bank.pop).sum(1, keepdim=True) / max(1, bank.x.nnz)
        excess = (overlap - mass * bank.degree).clamp_min(0)
        reliability = (excess + 0.20 * overlap) / (overlap + 1.5)
        neighbor = bank.peers(seen * bank.raw_i) * bank.raw_u
        neighbor.scatter_(1, u[:, None], 0.0)
        lift = bank.votes(reliability * neighbor.pow(1.55)) / (bank.pop + 4.0).pow(0.24)
        scores = [slim, left, right, cosine, lift]
        # Correlated regressions share one part of the vote. Sparse channels
        # abstain on zero support. Only popularity breaks nonpositive ties.
        depth = self.depth
        w = 35.0 / (35.0 + torch.arange(depth, device=bank.dev))
        prior = bank.lp[None, :]
        local = (prior * 0.00001).expand_as(seen).clone()
        order = []
        for scale, s in zip((1.3, 0.8, 0.65, 0.7, 1.25), scores, strict=True):
            top = (s + 1.0e-9 * prior).masked_fill(mask, -torch.inf).topk(depth, 1).indices
            order.append(top)
            local.scatter_add_(1, top, scale * w * (s.gather(1, top) > 0))
        return scores, order, local.masked_fill_(mask, -torch.inf)


def ranks_like(s, top):
    pos = torch.arange(1, top.shape[1] + 1, device=s.device, dtype=torch.float32)[None, :]
    return torch.full_like(s, float(top.shape[1] + 1)).scatter_(1, top, pos.expand_as(top))


@torch.no_grad()
def features_for_batch(bank, local, router, a, start, end, audit):
    """No truth parameter. The full list is scored identically for all heads."""
    us, u, mask, channels, base = bank.batch(start, end)
    k, depth = a.pool_size, 2 * a.pool_size
    width = depth if audit else k
    local.depth = depth
    learned = score_every_item(router, base, mask)
    cold = bank.degree[u] == 0
    learned[cold] = bank.lp.masked_fill(bank.pop <= 0, -torch.inf)
    topv, cat = learned.topk(depth, 1)
    fixed, ch = bank.baseline(channels, mask, depth)
    raw, lh, independent = local.score(bank, us, u, mask)
    loc = independent.topk(depth, 1).indices
    if not torch.isfinite(topv).all():
        raise ValueError("Fewer eligible items than requested or invalid retrieval scores")
    cr, lr = ranks_like(learned, cat), ranks_like(learned, loc)
    # The best source rank sets priority, the second rank breaks ties.
    # Hence every top-k item from either side occurs in the top 2*k union.
    priority = -torch.minimum(cr, lr) - 0.4 * torch.maximum(cr, lr) / (depth + 1)
    priority = priority + bank.lp[None, :] * 0.000003
    c = priority.masked_fill_(mask, -torch.inf).topk(depth, 1).indices[:, :width]
    if mask.gather(1, c).any():
        raise RuntimeError("Ineligible candidate in deduplicated union")

    def take(s):
        return s.expand_as(learned).gather(1, c)

    def to_ids(v):
        return v.to(torch.int32).cpu().numpy()

    ids = to_ids(c)
    result = {"ids": ids}
    # Reuse the dual inverse. On unseen pairs user EASE and item EASE differ
    # only by λ/(1-x_i' H x_i) vs 1/H_uu (H is the regularized inverse).
    ue = channels[0] * bank.den[None, :] / (65.0 * bank.diag[u, None])
    mapping = torch.full(learned.shape, -1, dtype=torch.long, device=bank.dev)
    mapping.scatter_(1, c, torch.arange(width, device=bank.dev).expand_as(c))
    if audit:
        result["cat_pos"] = to_ids(mapping.gather(1, cat[:, :k]))
        result["local_pos"] = to_ids(mapping.gather(1, loc[:, :k]))
        if min(result["cat_pos"].min(), result["local_pos"].min()) < 0:
            raise RuntimeError("Missing alternate-list position")
        ue_top = (ue + bank.lp * 1.0e-10).masked_fill(mask, -torch.inf).topk(20, 1).indices
        all_heads = ch + lh + [ue_top, cat, loc, c]
        assert len(all_heads) == len(SOURCE_NAMES)
        result["heads"] = to_ids(torch.stack([j[:, :20] for j in all_heads], 1))
    # The independent head receives only unranked observations from X.
    # Use the same row and item statistics even if the catalog branch changes.
    r = [take(v) for v in raw]
    f = [
        bank.ld[u, None].expand_as(c),
        bank.lp[c],
        bank.hp[u, None].expand_as(c),
        bank.hs[u, None].expand_as(c),
        bank.ap[c],
        bank.asp[c],
    ]
    f += [torch.asinh(10 * t) for t in r]
    f += [torch.minimum(r[1], r[2]), (r[1] - r[2]).abs()]
    args = (bank.x.indptr, bank.x.indices, bank.xt.indptr, bank.xt.indices, us, ids)
    graph, _ = paths(*args)
    peers = bank.ft(graph[:, :, 2]).expm1()
    f += [r[3] / peers.clamp_min(1)]
    basic = torch.stack(f, -1).cpu().numpy()
    motifs = motif_features(*args)
    diagnostics, pair_info = conditional13(bank.x, bank.xt, us, ids)
    signed = influence15(
        bank.xt.indptr, bank.xt.indices, us, ids, bank.h[start:end].cpu().numpy(), bank.diag.cpu().numpy()
    )
    # Check index alignment and signed arithmetic before half-precision storage.
    # Both paths see only the current graph. No hidden edge enters the checks.
    if not hasattr(bank, "consistency"):
        reconstructed = (np.expm1(signed[:, :, 0]) - np.expm1(signed[:, :, 1])) / 65.0
        actual = take(ue).cpu().numpy()
        change = pair_info[:, :, 5] - diagnostics[:, :, 0]
        reconstructed_change = pair_info[:, :, 7] - pair_info[:, :, 8]
        bank.consistency = dict(
            batch_rows=len(us),
            signed_max_error=float(np.abs(reconstructed - actual).max()),
            pair_max_error=float(np.abs(change - pair_info[:, :, 6]).max()),
            decomposition_max_error=float(np.abs(change - reconstructed_change).max()),
        )
        if (
            max(
                bank.consistency[j]
                for j in ("signed_max_error", "pair_max_error", "decomposition_max_error")
            )
            > 1e-3
        ):
            log("Check candidate alignment before interpreting these features", bank.consistency)
    evidence = np.concatenate([basic, graph[:, :, :20], motifs, diagnostics], axis=2)
    logit = take(learned)
    sd = topv[:, :100].std(1, keepdim=True).clamp_min(0.1)
    z = (logit - topv[:, :100].mean(1, keepdim=True)) / sd
    rank = [take(ranks_like(learned, t)) for t in ch + lh]
    votes = (torch.stack(rank, -1) <= 20).float().sum(-1)
    extra = [
        logit,
        z,
        torch.log1p(take(cr)),
        (logit - topv[:, 19:20]) / sd,
        take(fixed) / sum(WEIGHTS),
        votes,
        take(independent),
        take(ue),
        1.0 - bank.den[c],
    ]
    extra += [take(t) for t in base] + [t.log1p() for t in rank]
    extra += interest_features(bank, us, u, c)
    anchors = to_ids(mapping.gather(1, cat[:, :32]))
    if anchors.min() < 0:
        raise ValueError("Missing required anchor")
    # Top 32 catalog items are always in the production union for K >= 64.
    neighborhood = anchor_geometry(*args, anchors, logit.cpu().numpy())
    side = np.concatenate((torch.stack(extra, -1).cpu().numpy(), neighborhood), axis=2)
    if evidence.shape[-1] != L or side.shape[-1] != P - L:
        raise AssertionError("Feature layout mismatch")
    matrix = np.concatenate((evidence, side, graph[:, :, 20:], pair_info, signed), axis=2)
    if not np.isfinite(matrix).all() or matrix.shape[-1] != D:
        raise ArithmeticError("Invalid ranking features")
    return result, np.clip(matrix, -100, 100).astype(np.float16)


def first_eligible(y, users):
    return users[np.diff(y.indptr)[users] > 0]


def coverage(q):
    n = q["truth"].sum()
    count = q["labels"].sum(1).astype(np.int64)
    return dict(
        candidate_recall=float(count.sum() / max(1, n)),
        macro_candidate_recall=float((count / np.maximum(1, q["truth"])).mean()),
        zero_hit_users=int((count == 0).sum()),
        positives=int(n),
    )


def record_stage(a, name, info):
    a.report["stages"][name] = info
    a.report["last_completed"] = name
    a.report.pop("active", None)
    write_json(a.output / "v015_metrics.json", a.report)


def chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(n, i + size))


def checkpoint_path(a, name, key):
    folder = a.root / name
    path = folder / "identity.json"
    if folder.is_dir():
        try:
            if read_json(path) == json.loads(json_bytes(key)):
                return folder
        except (ValueError, OSError):
            pass
        # Never reinterpret orphaned files as belonging to a new graph.
        backup = a.root / (name + ".unmatched." + uuid.uuid4().hex)
        folder.rename(backup)
        reuse_log(a, "V015", name, "identity", "mismatch, separate stage created")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(path, key)
    return folder


def view(a, name, x, users, y, seed, audit=False):
    """Atomic, block-resumable feature cache. Commit each block after flushing.
    Resume checks graph, ordered queries and label fingerprints as well as
    source, settings and input hashes from the parent namespace.
    """
    a.report["active"] = dict(phase="features", stage=name)
    start = time.monotonic()
    n, k = len(users), a.pool_size
    w = 2 * k if audit else k
    if n == 0 or (y is not None and x.multiply(y).nnz):
        raise ValueError("Empty or overlapping query split")
    if int((x.getnnz(axis=0) > 0).sum()) - np.diff(x.indptr)[users].max() < 2 * k:
        raise ValueError("Too few unseen active items. Reduce --pool-size.")
    key = dict(
        run=a.key,
        stage=name,
        seed=seed,
        x=fingerprint(x),
        users=user_hash(users),
        y=fingerprint(y) if y is not None else None,
        shape=[n, w, D],
    )
    folder = checkpoint_path(a, name, key)
    cache, meta = folder / "features.npy", folder / "committed.json"
    data = folder / "queries.npz"
    epoch = folder / "generation.json"
    if cache.is_file() and meta.is_file() and data.is_file():
        try:
            q = load_arrays(data)
            q["f"] = np.load(cache, mmap_mode="r", allow_pickle=False)
            info = read_json(meta)
            if (
                q["f"].shape != (n, w, D)
                or q["f"].dtype != np.float16
                or not np.array_equal(q["users"], users)
                or info["identity"] != key
                or not np.array_equal(q["history"], np.diff(x.indptr)[users])
                or q["ids"].shape != (n, w)
                or q["ids"].min() < 0
                or q["ids"].max() >= x.shape[1]
            ):
                raise ValueError("Invalid feature cache")
            check_queries(x, users, q["ids"], y)
            if y is not None:
                if not np.array_equal(q["truth"], np.diff(y.indptr)[users]):
                    raise ValueError("Wrong truth count")
                for sl in chunks(n, 512):
                    if not np.array_equal(q["labels"][sl], edge_labels(y, users[sl], q["ids"][sl])):
                        raise ValueError("Wrong query labels")
            if audit and (
                q["pop"].shape != (n, w)
                or q["cat_pos"].shape != (n, k)
                or q["local_pos"].shape != (n, k)
                or q["source_hits"].shape != (n, len(SOURCE_NAMES), 20)
            ):
                raise ValueError("Bad audit view")
        except (
            OSError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            EOFError,
            zipfile.BadZipFile,
        ) as exc:
            reuse_log(a, "V015", name, "features", "rebuild " + type(exc).__name__)
            q = None
            epoch.unlink(missing_ok=True)
        else:
            record_stage(a, name, dict(info, restored=True))
            reuse_log(a, "V015", name, "features")
            maybe_pause(a, "reuse", name)
            return q
    log(name, "visible edges", x.nnz, "queries", n)
    needed = n * w * D * 2
    if not cache.exists() and shutil.disk_usage(folder).free < needed + 768 * 2**20:
        raise OSError(
            f"Insufficient checkpoint space for {name}, need {needed / GIB:.2f} GiB plus working space"
        )
    prepare_factors(a, folder, key, x)
    if name == "primary_inner" and a.pause_after == "reuse":
        reuse_log(
            a,
            "V015",
            name,
            "preflight",
            "no compatible primary head or inner graph, training has not started",
        )
        maybe_pause(a, "reuse", name)
    # A removed matrix invalidates its markers. Ignore stale blocks until a
    # new file generation has been assigned, even after an interrupted rebuild.
    generation = None
    if cache.is_file() and epoch.is_file():
        try:
            generation = read_json(epoch)
            prev = np.load(cache, mmap_mode="r", allow_pickle=False)
            if not is_hex(generation, 32) or prev.shape != (n, w, D) or prev.dtype != np.float16:
                generation = None
            del prev
        except (ValueError, EOFError, OSError):
            generation = None
    if generation is None:
        meta.unlink(missing_ok=True)
        epoch.unlink(missing_ok=True)
        f = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float16, shape=(n, w, D))
        generation = uuid.uuid4().hex
        write_json(epoch, generation)
    else:
        f = np.load(cache, mmap_mode="r+", allow_pickle=False)
    clear(a)
    router, fit = train_router(x, a, folder, seed + 31)
    bank = CatalogBank(x, users, a, folder, seed)
    local = LocalBank(bank, folder, seed + 43)
    info = dict(
        identity=key,
        graph=graph_info(x, users),
        catalog_fit=fit,
        topics=bank.trace,
        interest=bank.interest_info,
    )
    q = dict(users=users, history=np.diff(x.indptr)[users], ids=np.empty((n, w), np.int32))
    if audit:
        q.update(
            cat_pos=np.empty((n, k), np.int32),
            local_pos=np.empty((n, k), np.int32),
            heads=np.empty((n, len(SOURCE_NAMES), 20), np.int32),
        )
    blocks = []
    fields = [j for j in q if j not in ("users", "history")]
    for sl in chunks(n, 960):
        part = folder / f"rows_{generation}_{sl.start}.npz"
        blocks.append(part)
        ok = False
        if part.is_file():
            try:
                with np.load(part, allow_pickle=False) as z:
                    expected = z["matrix_sha"].item()
                    if expected != hashlib.sha256(memoryview(f[sl]).cast("B")).hexdigest():
                        raise ValueError("Block hash mismatch")
                    for key0 in fields:
                        q[key0][sl] = z[key0]
                ok = True
            except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
                reuse_log(a, "V015", name, "rows " + str(sl.start), "rebuilding block")
        if not ok:
            for j in range(sl.start, sl.stop, a.infer_batch):
                stop = min(sl.stop, j + a.infer_batch)
                rows, matrix = features_for_batch(bank, local, router, a, j, stop, audit)
                f[j:stop] = matrix
                for key0 in fields:
                    q[key0][j:stop] = rows[key0]
            f.flush()
            matrix_sha = hashlib.sha256(memoryview(f[sl]).cast("B")).hexdigest()
            save_arrays(part, matrix_sha=np.asarray(matrix_sha), **{v: q[v][sl] for v in fields})
        log(name, sl.stop, "/", n)
    info["consistency"] = getattr(bank, "consistency", {"check": "all feature blocks restored"})
    del bank, router, local
    clear(a)
    # Truth is joined only after the independent feature and candidate commits.
    check_queries(x, users, q["ids"], y)
    if y is not None:
        q["truth"] = np.diff(y.indptr)[users]
        if np.any(q["truth"] <= 0):
            raise ValueError("Noneligible query in labeled view")
        q["labels"] = np.concatenate([edge_labels(y, users[b], q["ids"][b]) for b in chunks(n, 512)])
        pop = np.bincount(x.indices, minlength=x.shape[1])
        info["production"] = coverage(dict(labels=q["labels"][:, :k], truth=q["truth"]))
        info["unreachable"] = int((pop[y[users].indices] == 0).sum())
        info["no_direct_share"] = float((f[:, :k, LOCAL_BASE.index("paths")] == 0).mean())
        if audit:
            q["pop"] = pop[q["ids"]].astype(np.int32)
            heads = q.pop("heads")
            q["source_hits"] = edge_labels(y, users, heads.reshape(n, -1)).reshape(heads.shape)
    save_arrays(data, **q)
    info.update(seconds=round(time.monotonic() - start, 2), matrix_gib=needed / GIB)
    write_json(meta, info)
    record_stage(a, name, info)
    make_inventory(a)
    for block in blocks:
        block.unlink(missing_ok=True)
    q["f"] = f
    return q


def retire(a, names):
    # Only our own temporary arrays, only after their consumers have committed.
    for name in names:
        folder = a.root / name
        if (folder / "committed.json").is_file() and not a.keep_cache:
            for filename in ("features.npy", "queries.npz", "generation.json"):
                (folder / filename).unlink(missing_ok=True)


class EvidenceSet(nn.Module):
    """Two masked sets. Symmetric reductions share one scale per token field.
    Peer and history tokens are selected by graph overlap, without catalog scores.
    """

    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList(
            [nn.Sequential(nn.Linear(TOKEN, 16), nn.SiLU(), nn.Linear(16, 9)) for _ in range(2)]
        )

    def forward(self, t, valid):
        parts = []
        for side, net in enumerate(self.encoders):
            z = net(t[:, :, side])
            m = valid[:, :, side]
            values, gate = z[..., :8], z[..., 8:]
            weights = gate.masked_fill(~m, -1.0e4).softmax(-2) * m
            mean = (values * m).sum(-2) / m.sum(-2).clamp_min(1)
            attention = (values * weights).sum(-2)
            parts.extend((mean, attention))
        return torch.cat(parts, -1)


class SlateRanker(nn.Module):
    """Contrast each candidate with the strongest catalog alternatives.

    Deep Sets (https://arxiv.org/abs/1703.06114) motivates pooling learned
    evidence. The nested groups and contrasts below are specific to V015.
    A low-rank cross layer follows DCN V2 (https://arxiv.org/abs/2008.13535).
    Each output can depend on its own evidence and the production set only.
    During an audit, additional candidates can read that context but cannot
    change it. No item IDs or positional embeddings enter the model.
    """

    def __init__(self, name, mu, scale, k):
        super().__init__()
        self.name = name
        self.k = int(k)
        self.register_buffer("mu", mu)
        self.register_buffer("scale", scale)
        self.sets = EvidenceSet()
        inputs = P + 32 + (D - OLD_D)
        self.project = nn.Linear(inputs, 64)
        self.cross = nn.Sequential(nn.Linear(64, 16, bias=False), nn.Linear(16, 64))
        self.point = nn.Sequential(
            nn.Linear(inputs, 48), nn.SiLU(), nn.Dropout(0.14), nn.Linear(48, 24), nn.SiLU()
        )
        # Learn bounded axes of comparison from peer, interest, ridge and
        # other candidate features. No dropout before averaging the sets.
        self.aspects = nn.Sequential(nn.Linear(inputs, 16), nn.Tanh())
        self.compare = nn.Sequential(
            nn.Linear(48, 32), nn.SiLU(), nn.Dropout(0.16), nn.Linear(32, 16), nn.SiLU()
        )
        self.out = nn.Sequential(nn.LayerNorm(64 + 24 + 16), nn.Dropout(0.10), nn.Linear(104, 1))
        nn.init.normal_(self.out[-1].weight, std=0.012)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _front(logits, top, n):
        # Divide the remaining mass evenly across a boundary tie. The group
        # is invariant to candidate order even with quantized catalog logits.
        cutoff = top[:, n - 1 : n]
        above = (logits > cutoff).to(logits.dtype)
        equal = (logits == cutoff).to(logits.dtype)
        portion = (n - above.sum(1, keepdim=True)) / equal.sum(1, keepdim=True).clamp_min(1)
        return (above + portion * equal) / n

    def forward(self, raw):
        b, width, d = raw.shape
        if width < self.k or self.k < 1 or d != D:
            raise ValueError("SlateRanker requires the complete production set and V015 features")
        x = ((raw - self.mu) * self.scale).clamp(-7.0, 7.0)
        shape = (b, width, 2, SLOTS, TOKEN)
        present = raw[:, :, P:OLD_D].reshape(shape)[..., :1] > 0
        sets = self.sets(x[:, :, P:OLD_D].reshape(shape), present)
        v = torch.cat((x[:, :, :P], sets, x[:, :, OLD_D:]), dim=-1)
        z = self.project(v).clamp(-5.0, 5.0)
        crossed = z + 0.5 * z * self.cross(z).clamp(-4.0, 4.0)

        # Three weighted means cost O(batch * k * 16), with no k-by-k tensor.
        # Only the first k positions may contribute to these moments.
        logits = raw[:, : self.k, L].to(x.dtype)
        top = logits.topk(min(32, self.k), dim=1, sorted=True).values
        leaders = self._front(logits, top, min(8, self.k))
        front = self._front(logits, top, min(32, self.k))
        weights = torch.stack((leaders, front, torch.ones_like(logits) / self.k), 1)
        a = self.aspects(v)
        ref = a[:, : self.k]
        means = torch.bmm(weights, ref)
        best, near, pool = means.split(1, dim=1)
        second = torch.bmm(weights[:, 1:2], ref.square())
        # The variance floor limits the influence of nearly constant evidence.
        relative = (a - near) * torch.rsqrt((second - near.square()).clamp_min(0.0) + 0.0625)
        # Compare each candidate against typical contenders, then measure
        # agreement with the evidence that distinguishes leaders from the
        # next contenders and contenders from the broader production pool.
        comparison = torch.cat((relative, a * (best - near), a * (near - pool)), dim=-1)
        features = torch.cat((crossed, self.point(v), self.compare(comparison)), dim=-1)
        return self.out(features).squeeze(-1)


class Ranker(nn.Module):
    """Pointwise comparisons, each using only observable evidence.

    The witness network cannot read any feature between L and P. In particular,
    it gets no source flags, graph anchor selection, candidate positions, rank
    normalizations, raw IDs, catalog network outputs or global latent factors.
    All heads are pointwise at prediction time, including the profile gate.
    """

    def __init__(self, name, mu, scale):
        super().__init__()
        self.name = name
        self.cols = L if name == "witness" else P
        self.register_buffer("mu", mu)
        self.register_buffer("scale", scale)
        self.extra = D - OLD_D if name in EXTENDED else 0
        if name == "linear":
            self.lin = nn.Linear(P, 1, bias=False)
            nn.init.zeros_(self.lin.weight)
            return
        self.sets = EvidenceSet()
        self.project = nn.Linear(self.cols + 32 + self.extra, 64)
        self.cross = nn.ModuleList(
            [nn.Sequential(nn.Linear(64, 16, bias=False), nn.Linear(16, 64)) for _ in range(2)]
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.cols + 32 + self.extra, 64),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.out = nn.Sequential(nn.LayerNorm(96), nn.Dropout(0.10), nn.Linear(96, 3))
        nn.init.normal_(self.out[-1].weight, std=0.012)
        nn.init.zeros_(self.out[-1].bias)
        # Same trainable capacity for the shared and conditioned ablation.
        self.gate = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, raw):
        raw = raw[:, :, : self.mu.numel()]
        x = ((raw - self.mu) * self.scale).clamp(-7.0, 7.0)
        if self.name == "linear":
            return self.lin(x[:, :, :P]).squeeze(-1)
        shape = (*x.shape[:2], 2, SLOTS, TOKEN)
        present = raw[:, :, P:OLD_D].reshape(shape)[..., :1] > 0
        sets = self.sets(x[:, :, P:OLD_D].reshape(shape), present)
        v = torch.cat([x[:, :, : self.cols], sets, x[:, :, OLD_D:]], dim=-1)
        start = z = self.project(v).clamp(-5, 5)
        for cross in self.cross:
            z = z + 0.5 * start * cross(z).clamp(-4.0, 4.0)
        scores = self.out(torch.cat([z, self.mlp(v)], dim=-1))
        # This smooth prior is weak near the cohort boundaries. The gate
        # uses only profile length and visible history popularity moments.
        if self.name == "shared":
            result = scores.mean(-1)
        else:
            hist = raw[:, 0, 0]
            short = torch.sigmoid(3.0 * (math.log(6.5) - hist))
            long = torch.sigmoid(3.0 * (hist - math.log(21.5)))
            prior = torch.stack([short, 1.0 - short - long, long], dim=-1)
            context = x[:, 0, [0, 2, 3]]
            mix = (0.75 * self.gate(context).tanh() + (prior + 0.18).log()).softmax(-1)
            result = (scores * mix[:, None, :]).sum(-1)
        return result + raw[:, :, L] if self.name == "residual" else result


def rank_objective(scores, positive, ideal, discounted):
    """One-vs-unlabeled softmax uses every shortlist alternative. A second term
    uses the exact change in binary DCG on swapping a positive and a nonpositive.
    Only 20 positive ranks or 20 alternative ranks can contribute, so compute
    both rectangles and remove the overlap. No [batch,K,K] allocation, no
    false pairing of co-positives, no sampled rank-20 threshold. Full IDCG.
    """
    outside = ~positive
    log_z = torch.logsumexp(scores.masked_fill(positive, -1.0e4), 1, keepdim=True)
    loss = (F.softplus(log_z - scores) * positive).sum(1)
    if discounted:
        with torch.no_grad():
            t = scores.topk(20, 1).indices
            d = torch.arange(2, 22, device=scores.device, dtype=scores.dtype).log2().reciprocal()
            positions = torch.zeros_like(scores).scatter_(1, t, d.expand_as(t))
            delta = (d[None, :, None] - positions[:, None, :]).abs()
            top_pos = positive.gather(1, t)[:, :, None]
            # Top-positive vs all negatives, then top-negative vs outside positives.
            mask = torch.where(top_pos, outside[:, None, :], (positive & (positions == 0))[:, None, :])
            weight = delta * mask
        diff = scores.gather(1, t)[:, :, None] - scores[:, None, :]
        pair = F.softplus(torch.where(top_pos, -diff, diff))
        # Normalize by list breadth and cutoff so that long
        # profiles and wide lists do not swamp mass near the cutoff.
        first = (pair * weight * top_pos).sum((1, 2)) / outside.sum(1).clamp_min(1)
        second = (pair * weight * (~top_pos)).sum((1, 2)) / 20.0
        loss = loss + 0.85 * (first + second)
    return (loss / ideal.clamp_min(1.0)).mean()


def normalizers(views):
    # Only out-of-fold training features. Same moments for every token slot
    # within a side keep the set reductions permutation invariant.
    total = np.zeros(D, np.float64)
    square = np.zeros_like(total)
    n = 0
    for q in views:
        for p in chunks(len(q["f"]), 256):
            v = np.asarray(q["f"][p, ::4, :], dtype=np.float32).reshape(-1, D)
            total += v.sum(0, dtype=np.float64)
            square += np.square(v).sum(0, dtype=np.float64)
            n += len(v)
    for vec in (total, square):
        slots = vec[P:OLD_D].reshape(2, SLOTS, TOKEN)
        slots[:] = slots.mean(1, keepdims=True)
    mu = total / n
    sd = np.maximum(0.015, np.sqrt(np.maximum(0.0, square / n - mu * mu)))
    return torch.tensor(mu, dtype=torch.float32), torch.tensor(1.0 / sd, dtype=torch.float32)


def from_rows(f, ix, device):
    return torch.from_numpy(np.ascontiguousarray(f[ix])).to(device).float()


@torch.no_grad()
def predict(model, q, a, rows=None):
    if rows is None:
        rows = np.arange(len(q["history"]))
    scores = np.empty((len(rows), q["f"].shape[1]), np.float32)
    model.eval()
    for part in chunks(len(rows), 64):
        scores[part] = model(from_rows(q["f"], rows[part], a.device)).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite prediction")
    cold = q["history"][rows] == 0
    if cold.any():
        scores[cold] = q["f"][rows[cold], :, 1]
    return scores


def rank_metrics(labels, truth, score):
    ix = np.argsort(-score, axis=1, kind="stable")[:, :20]
    return diag_values(np.take_along_axis(labels, ix, axis=1), truth)


def training_probe(model, views, a):
    rows = []
    for train in views:
        ids = np.linspace(0, len(train["history"]) - 1, min(160, len(train["history"])), dtype=np.int64)
        val = predict(model, train, a, ids)
        metric = rank_metrics(train["labels"][ids], train["truth"][ids], val)
        rows.append(np.stack((metric["ndcg20"], metric["recall20"]), axis=1))
    sample = np.concatenate(rows)
    return dict(
        train_probe_rows=len(sample),
        train_probe_ndcg20=float(sample[:, 0].mean()),
        train_probe_recall20=float(sample[:, 1].mean()),
    )


@torch.no_grad()
def validation_objective(a, name, val, labels, truth, hist, ep):
    use = hist > 0
    if name != "gain":
        use &= labels.any(1)
    ids = np.flatnonzero(use)
    if not len(ids):
        return None
    total = 0.0
    for sl in chunks(len(ids), 64):
        ix = ids[sl]
        score = torch.as_tensor(val[ix], device=a.device)
        y = torch.as_tensor(labels[ix], device=a.device, dtype=torch.bool)
        ideal = torch.as_tensor(IDCG[np.minimum(20, truth[ix])], device=a.device, dtype=torch.float32)
        total += float(learning_loss(name, score, y, ideal, ep)) * len(ix)
    return total / len(ids)


def fit_head(a, root, name, views, stats, seed, stop, rounds):
    """Stopping users never participate in blend selection. Save every epoch
    boundary so optimizer state and exact data order can be resumed.
    """
    best, latest = root / (name + "_best.pt"), root / (name + "_last.pt")
    seed_torch(seed, a.device)
    model = build_head(a, name, stats).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    first, best_ep, best_metric = 0, 0, -1.0
    history = []
    snapshot = None
    if latest.is_file():
        try:
            saved = load_state(latest)
            if saved["head"] != name or saved["seed"] != seed or saved["rounds"] != rounds:
                raise ValueError("Optimizer checkpoint key mismatch")
            finite_state(model, saved["model"])
            opt.load_state_dict(saved["optimizer"])
            snapshot = saved["snapshot"]
            first, best_ep, best_metric, history = (
                saved[j] for j in ("epoch", "best", "metric", "curve")
            )
            if (
                len(history) != first
                or not 1 <= best_ep <= first <= rounds
                or snapshot["head"] != name
                or snapshot["epoch"] != best_ep
            ):
                raise ValueError("Optimizer history mismatch")
            save_state(best, snapshot)
        except Exception as exc:
            reuse_log(a, "V015", root.name, name + " optimizer", "restart " + type(exc).__name__)
            latest.replace(root / (name + "_" + uuid.uuid4().hex + ".bad"))
            return fit_head(a, root, name, views, stats, seed, stop, rounds)
        reuse_log(a, "V015", root.name, name + " epoch " + str(first))
        maybe_pause(a, "reuse", root.name)
    if stop is not None:
        q, ids = stop
        ys, counts = q["labels"][ids], q["truth"][ids]
        micro = float(ys.sum() / counts.sum())
    for ep in range(first + 1, rounds + 1):
        if stop is not None and best_ep and ep - 1 - best_ep >= a.patience:
            break
        a.report["active"] = dict(phase="ranking", stage=root.name, head=name, epoch=ep, seed=seed)
        seed_torch(seed + ep, a.device)
        rng = np.random.default_rng(seed + ep)
        lr = (0.008 if name == "linear" else 0.0025) * (0.5 ** ((ep - 1) // 5))
        opt.param_groups[0]["lr"] = lr
        model.train()
        total = torch.zeros((), device=a.device)
        count = 0
        gradients = []
        margin_sum = torch.zeros((), device=a.device)
        margin_n = torch.zeros((), device=a.device)
        # Local blocks bound within-batch reads on CPU and keep T4 memory
        # bounded. Cross-fitting folds are interleaved at every epoch.
        batches = []
        for iq, train in enumerate(views):
            for sl in chunks(len(train["history"]), 1024):
                order = rng.permutation(np.arange(sl.start, sl.stop))
                batches.extend((iq, order[part]) for part in chunks(len(order), 64))
        sequence = rng.permutation(len(batches))
        started = time.monotonic()
        for bi in sequence:
            iq, ix = batches[bi]
            tr = views[iq]
            # The gain head includes all-unlabeled lists. The others have
            # zero gradient there. All reported scores include zero-hit users.
            keep = tr["history"][ix] > 0
            if name != "gain":
                keep &= tr["labels"][ix].any(1)
            ix = ix[keep]
            if not len(ix):
                continue
            a.report["active"].update(update=len(gradients) + 1, view=int(iq), batch_queries=len(ix))
            raw = from_rows(tr["f"], ix, a.device)
            y = torch.as_tensor(tr["labels"][ix], device=a.device, dtype=torch.bool)
            ideal = torch.as_tensor(
                IDCG[np.minimum(20, tr["truth"][ix])], device=a.device, dtype=torch.float32
            )
            score = model(raw)
            loss = learning_loss(name, score, y, ideal, ep)
            if name == "linear":
                loss = loss + 0.008 * model.lin.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            gradients.append(norm.detach())
            with torch.no_grad():
                margin_sum += ((score - score.mean(1, keepdim=True)) * y).sum()
                margin_n += y.sum()
            opt.step()
            batch_event(a, loss, lr)
            total += loss.detach() * len(ix)
            count += len(ix)
        if count == 0:
            raise ValueError("No rankable positive queries in training")
        gn = torch.stack(gradients).float()
        row = dict(
            epoch=ep,
            lr=lr,
            train_loss=float(total) / count,
            queries=count,
            updates=len(gradients),
            grad_mean=float(gn.mean()),
            grad_max=float(gn.max()),
            clip_rate=float((gn > 3).float().mean()),
            train_margin=float(margin_sum / margin_n.clamp_min(1)),
            seconds=round(time.monotonic() - started, 2),
            checkpoint=best.name,
        )
        row.update(training_probe(model, views, a))
        monitor_stop = False
        if stop is not None:
            val = predict(model, q, a, ids)
            row["val_spread"] = float(val.std(1).mean())
            row["val_margin"] = float(
                ((val - val.mean(1, keepdims=True)) * ys).sum() / max(1, int(ys.sum()))
            )
            metric = rank_metrics(ys, counts, val)
            hv = q["history"][ids]
            row["validation_objective"] = validation_objective(a, name, val, ys, counts, hv, ep)
            row["inner_by_history"] = {
                tag: float(metric["ndcg20"][ix].mean())
                for tag, ix in (("0-5", hv <= 5), ("6-20", (hv > 5) & (hv <= 20)), ("21+", hv > 20))
                if ix.any()
            }
            m, r = float(metric["ndcg20"].mean()), float(metric["recall20"].mean())
            record = a.monitor.log_validation(
                step=a.step,
                ndcg_at_20=m,
                recall_at_20=r,
                candidate_recall=micro,
                val_loss=row["validation_objective"],
                train_ndcg_at_20=row["train_probe_ndcg20"],
                train_recall_at_20=row["train_probe_recall20"],
                comparable_train_val=False,
                train_loss=row["train_loss"],
                learning_rate=lr,
            )
            monitor_stop = a.monitor.should_stop
            row.update(inner_ndcg20=m, inner_recall20=r, step=a.step)
            if record.get("is_best"):
                save_state(root / "monitor_best.pt", dict(model=model.state_dict(), head=name, epoch=ep))
        else:
            m = float(ep)
        if m > best_metric:
            best_ep, best_metric = ep, m
            snapshot = dict(
                epoch=ep,
                model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                head=name,
            )
            save_state(best, snapshot)
        history.append(row)
        save_state(
            latest,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                head=name,
                seed=seed,
                rounds=rounds,
                epoch=ep,
                best=best_ep,
                metric=best_metric,
                curve=history,
                snapshot=snapshot,
            ),
        )
        log(
            root.name,
            name,
            "epoch",
            ep,
            "loss",
            round(row["train_loss"], 5),
            "inner NDCG" if stop is not None else "locked refit",
            round(m, 6) if stop is not None else rounds,
            "best",
            best_ep,
        )
        a.report["progress"] = dict(
            stage=root.name, head=name, epoch=ep, best_epoch=best_ep, curve=history
        )
        write_json(a.output / "v015_metrics.json", a.report)
        make_inventory(a)
        if monitor_stop:
            break
    saved = load_state(best)
    if saved["head"] != name or saved["epoch"] != best_ep:
        raise ValueError("Best checkpoint mismatch")
    model.load_state_dict(saved["model"])
    return model.eval(), dict(epoch=best_ep, curve=history, checkpoint=best.name)


# Score scale: center at the 20th score, divide by the top-100 dispersion
# of that head on the production union. This stage never uses labels.
# Alternatives are fixed, deliberately correlated and conservative.
RECIPES = {
    "control": {"residual": 1.0},
    "direct_only": {"direct": 1.0},
    "sparse_mix": {"witness": 0.50, "direct": 0.25, "residual": 0.25},
    "direct_mix": {"residual": 0.40, "direct": 0.40, "stable": 0.20},
    "profile_mix": {"residual": 0.32, "direct": 0.28, "stable": 0.15, "shared": 0.15, "witness": 0.10},
    "diverse": {
        "residual": 0.30,
        "direct": 0.25,
        "stable": 0.15,
        "shared": 0.10,
        "witness": 0.12,
        "linear": 0.08,
    },
    "free": {"direct": 0.50, "stable": 0.25, "shared": 0.15, "witness": 0.10},
}
OLD_RULE = (
    "Prefer residual control unless an alternative beats it on at least four of five "
    "user blocks, gains more than 0.65 paired standard errors, and loses no more "
    "than 0.001 in 6–20 or 0.0025 in either other cohort. Maximize penalized gain. "
    "Blocks share fitted heads. This heuristic offers no formal significance guarantee."
)


def blend(predictions, weights, k):
    if len(weights) == 1:
        return predictions[next(iter(weights))].copy()
    ans = np.zeros_like(predictions[next(iter(weights))], dtype=np.float32)
    for name, weight in weights.items():
        s = predictions[name]
        for part in chunks(len(s), 512):
            z = s[part]
            v = np.sort(z[:, :k], axis=1)
            den = np.maximum(0.08, v[:, -100:].std(axis=1, keepdims=True))
            ans[part] += weight * ((z - v[:, [-20]]) / den).clip(-25.0, 25.0)
    return ans


def old_selector(q, ids, predictions, seed):
    labels = q["labels"][ids]
    truth = q["truth"][ids]
    profile = q["history"][ids]
    slices = [profile <= 5, (profile >= 6) & (profile <= 20), profile >= 21]
    folds = np.array_split(np.random.default_rng(seed).permutation(len(ids)), 5)
    control = rank_metrics(labels, truth, predictions["residual"])["ndcg20"]
    best, best_gain = "control", 0.0
    trials = {}
    for name, weights in RECIPES.items():
        metric = rank_metrics(labels, truth, blend(predictions, weights, labels.shape[1]))
        gain = metric["ndcg20"] - control
        se = float(gain.std(ddof=1) / np.sqrt(len(gain)))
        groups = [float(gain[s].mean()) if s.any() else None for s in slices]
        per_fold = [float(gain[f].mean()) for f in folds]
        adjusted = float(gain.mean() - 0.65 * se)
        reject = []
        if adjusted <= 0:
            reject.append("insufficient paired improvement")
        if sum(v > 0 for v in per_fold) < 4:
            reject.append("inconsistent across user blocks")
        if any(
            v is None or v < -margin for v, margin in zip(groups, (0.0025, 0.001, 0.0025), strict=True)
        ):
            reject.append("cohort safeguard")
        if not reject and adjusted > best_gain:
            best, best_gain = name, adjusted
        trials[name] = dict(
            weights=weights,
            ndcg20=float(metric["ndcg20"].mean()),
            mean_delta=float(gain.mean()),
            se=se,
            adjusted=adjusted,
            cohort_deltas=groups,
            block_deltas=per_fold,
            reject=[] if name == "control" else reject,
        )
    for name, row in trials.items():
        if name != best and not row["reject"]:
            row["reject"].append("lower penalized gain")
    return dict(
        rule=OLD_RULE,
        winner=best,
        weights=RECIPES[best],
        users=len(ids),
        trials=trials,
        note="An inner-only screen. The two evaluation masks fit this rule independently.",
        heads={
            name: diag_summary(rank_metrics(labels, truth, s), np.ones(len(ids), bool))
            for name, s in predictions.items()
        },
    )


# Preserve six controls as a reconstruction of the old *procedure* on this
# mask. It is a valid comparator, not a claim of bitwise historical replay.
# Stable is the decoupled softmax from Gupta et al., ICLR 2024, Eq. 5,
# https://proceedings.iclr.cc/paper_files/paper/2024/file/e97d1081481a4017df96b51be31001d3-Paper-Conference.pdf
BAG = {"stable": 1 / 3, "stable_b": 1 / 3, "stable_c": 1 / 3}
NEW_RECIPES = {
    "bag": BAG,
    "stable": {"stable": 1.0},
    "pair_mean": {"interaction": 0.5, "interaction_b": 0.5},
    "slate_mean": {"slate": 0.5, "slate_b": 0.5},
    "fixed_diverse": RECIPES["diverse"],
    "gain": {"gain": 1.0},
    "balanced": {"balanced": 1.0},
    "mixed": {
        "stable": 0.15,
        "stable_b": 0.15,
        "stable_c": 0.15,
        "interaction": 0.10,
        "interaction_b": 0.10,
        "slate": 0.10,
        "slate_b": 0.10,
        "gain": 0.10,
        "balanced": 0.05,
    },
    "context": {
        "stable": 0.10,
        "stable_b": 0.10,
        "stable_c": 0.10,
        "interaction": 0.175,
        "interaction_b": 0.175,
        "slate": 0.175,
        "slate_b": 0.175,
    },
}
RULE = (
    "Default to a three-seed decoupled softmax. Compare fixed alternatives on the "
    "same selection users. Require positive gain in four of "
    "five disjoint blocks and after one paired standard error. Maximum permitted "
    "drop in the 6–20 cohort is 0.001, elsewhere 0.0025. Maximize adjusted gain. "
    "These are stability heuristics, without multiple-testing or significance claims."
)


def choose_recipe(q, ids, predictions, seed):
    ref = old_selector(q, ids, {k: predictions[k] for k in CLASSIC}, seed)
    proposals = NEW_RECIPES
    y, truth, hist = q["labels"][ids], q["truth"][ids], q["history"][ids]
    groups = [hist <= 5, (hist >= 6) & (hist <= 20), hist > 20]
    rng = np.random.default_rng(seed + 151)
    folds = [[] for _ in range(5)]
    for group in groups:
        for j, part in enumerate(np.array_split(rng.permutation(np.flatnonzero(group)), 5)):
            folds[j].extend(part)

    def measure(w):
        return rank_metrics(y, truth, blend(predictions, w, y.shape[1]))

    baseline = measure(BAG)["ndcg20"]
    best, highest, trials = "bag", 0.0, {}
    for name, weights in proposals.items():
        if not math.isclose(sum(weights.values()), 1.0) or min(weights.values()) <= 0:
            raise ValueError("Invalid blend")
        stats = measure(weights)
        gain = stats["ndcg20"] - baseline
        se = float(gain.std(ddof=1) / np.sqrt(len(ids)))
        gains = [float(gain[g].mean()) if g.any() else None for g in groups]
        per_fold = [float(gain[f].mean()) if f else 0.0 for f in folds]
        adjusted = float(gain.mean() - se)
        reject = []
        if name != "bag":
            if adjusted <= 0:
                reject.append("paired margin")
            if sum(v > 0 for v in per_fold) < 4:
                reject.append("block instability")
            if any(v is None or v < -m for v, m in zip(gains, (0.0025, 0.001, 0.0025), strict=True)):
                reject.append("history safeguard")
            if not reject and adjusted > highest:
                best, highest = name, adjusted
        trials[name] = dict(
            weights=weights,
            ndcg20=float(stats["ndcg20"].mean()),
            recall20=float(stats["recall20"].mean()),
            mean_delta=float(gain.mean()),
            se=se,
            adjusted=adjusted,
            block_deltas=per_fold,
            cohort_deltas=gains,
            reject=reject,
        )
    for name, t in trials.items():
        if name != best and not t["reject"]:
            t["reject"].append("lower adjusted gain")
    return dict(
        winner=best,
        weights=proposals[best],
        v014=ref,
        rule=RULE,
        users=len(ids),
        trials=trials,
        heads={
            n: diag_summary(rank_metrics(y, truth, z), np.ones(len(ids), bool))
            for n, z in predictions.items()
        },
    )


def learning_loss(name, score, y, ideal, ep):
    if name == "gain":
        # Binary normalized gain is the target, with the FULL hidden count
        # in IDCG. Logistic proper-loss adaptation of the conditional target in
        # Ravikumar et al., 2011 https://proceedings.mlr.press/v15/ravikumar11a.html
        # Keep zero-hit slates. The offset starts the model near 1/K.
        target = y.float() / ideal[:, None]
        return (
            F.binary_cross_entropy_with_logits(score - math.log(score.shape[1]), target, reduction="none")
            .sum(1)
            .mean()
        )
    if name == "balanced":
        # Temper the aggregate influence of very long profiles but keep
        # the *evaluation* denominator and the candidate set unchanged.
        mass = y.sum(1) / ideal
        ideal = ideal * mass.clamp_min(1.0).sqrt()
    return rank_objective(
        score, y, ideal, ep >= 2 and name in ("direct", "shared", "residual", "witness")
    )


def build_head(a, name, stats=None):
    if name not in HEADS:
        raise ValueError("Unknown head")
    if stats is None:
        stats = torch.zeros(D), torch.ones(D)
    if name in ("slate", "slate_b"):
        return SlateRanker(name, stats[0].clone(), stats[1].clone(), a.pool_size)
    size = D if name in EXTENDED else OLD_D
    return Ranker(name, *(t[:size].clone() for t in stats))


def model_seed(name, seed):
    return seed + {"stable_b": 131, "stable_c": 277, "interaction_b": 131, "slate_b": 131}.get(name, 0)


def verify_head(a, root, name, detail):
    expected = name + "_best.pt"
    if detail["checkpoint"] != expected:
        raise ValueError("Unexpected checkpoint name")
    if "sha256" in detail and file_sha(root / expected) != detail["sha256"]:
        raise ValueError("Model digest changed")
    saved = load_state(root / expected)
    if saved["head"] != name or saved["epoch"] != detail["epoch"] or not 1 <= saved["epoch"] <= a.epochs:
        raise ValueError("Model or epoch mismatch")
    model = build_head(a, name)
    finite_state(model, saved["model"])
    return model.to(a.device).eval()


def save_done(root, name, detail):
    path = root / (name + "_best.pt")
    detail["sha256"] = file_sha(path)
    write_json(root / (name + "_done.json"), detail)


def available_heads(a, root, stage_key, heads, locked):
    """Skip each verified model independently, including interrupted stages."""
    sources = [(root, "V015", None)]
    for old, run in a.previous:
        src = old / root.name
        try:
            key = read_json(src / "identity.json")
            old_lock = key["locked"]
            # Refitting a head uses only its own epoch budget, never the blend weights.
            if (locked is None) != (old_lock is None):
                continue
            if key != dict(stage_key, run=run, locked=old_lock, features=FEATURES[:OLD_D]):
                continue
            complete = read_json(src / "complete.json")
            if complete["graph"] != key["graph"] or complete["seed"] != key["seed"]:
                continue
            if locked is not None and old_lock != complete["recipe"]:
                continue
            sources.append((src, "V014", complete["fits"]))
        except (KeyError, ValueError, TypeError, OSError):
            continue
    models, details = {}, {}
    for name in heads:
        for src, version, fits in sources:
            if fits is not None and (name not in CLASSIC or name not in fits):
                continue
            marker = src / (name + "_done.json")
            if fits is None and not marker.is_file():
                continue
            try:
                detail = read_json(marker) if fits is None else dict(fits[name])
                if locked is not None and detail["epoch"] != locked["epochs"][name]:
                    raise ValueError("Locked epoch differs")
                model = verify_head(a, src, name, detail)
                if fits is not None:
                    # No previous optimizer state or old selection result enters V015.
                    detail = dict(
                        checkpoint=name + "_best.pt",
                        epoch=detail["epoch"],
                        curve=detail["curve"],
                        origin="V014",
                        seed=stage_key["seed"],
                    )
                    json_bytes(detail)
                    save_state(
                        root / detail["checkpoint"],
                        dict(head=name, epoch=detail["epoch"], model=model.state_dict()),
                    )
                    save_done(root, name, detail)
                models[name] = model
                details[name] = detail
                reuse_log(a, version, root.name, name)
            except Exception as exc:
                reuse_log(a, version, root.name, name, "rejected " + type(exc).__name__)
                continue
            break
    if models:
        maybe_pause(a, "reuse", root.name)
    return models, details


def view_report(q):
    hist = q["history"]
    out = {}
    for name, keep in (("0-5", hist <= 5), ("6-20", (hist > 5) & (hist <= 20)), ("21+", hist > 20)):
        rankable = q["labels"].any(1) & (hist > 0)
        out[name] = dict(
            rows=int(keep.sum()),
            positive_lists=int((keep & rankable).sum()),
            cold=int((keep & (hist == 0)).sum()),
            total_hidden=int(q["truth"][keep].sum()),
            pool_hits=int(q["labels"][keep].sum()),
            supported_pairs=int((keep & (q["f"][:, 0, OLD_D] > 0)).sum()),
        )
    return out


def feature_audit(q, stats):
    # Sparse sample only. No identifiers or raw features in the report.
    width = q["cat_pos"].shape[1] if "cat_pos" in q else q["f"].shape[1]
    x = np.asarray(q["f"][::8, :width:8, :], np.float32).reshape(-1, D)
    mu, scale = [z.detach().cpu().numpy() for z in stats]
    vec = (x[:, : len(mu)] - mu) * scale
    return dict(
        sample_rows=len(x),
        std_at_floor=[FEATURES[j] for j in np.flatnonzero(scale >= 66.65)],
        most_shifted=[
            dict(
                feature=FEATURES[j],
                mean_standardized=float(vec[:, j].mean()),
                clipped_fraction=float((np.abs(vec[:, j]) >= 7).mean()),
            )
            for j in np.argsort(-np.abs(vec.mean(0)))[:12]
        ],
        pair_coverage=float((x[:, OLD_D + 1] > 0).mean()),
        signed_delta_nonzero=float((np.abs(x[:, OLD_D + 6]) > 1e-5).mean()),
    )


def health_report(info, heads):
    """Read-only fit diagnostics. A warning must never veto a head or change stopping.

    Use the recorded epoch order, including the patience tail after the chosen checkpoint.
    A missing signal is unknown. Stopping and blend scores come from different users.
    """
    report = {}
    selection = info.get("selection") or {}
    extended = ("updates", "grad_mean", "grad_max", "clip_rate", "train_margin")
    for head in heads:
        fit = info.get("fits", {}).get(head) or {}
        origin = str(fit.get("origin", "trained" if fit else "unrecorded"))
        legacy = "v014" in origin.lower()
        curve = fit.get("curve") or []
        problems, review = set(), []

        def number(row, field, problems=problems):
            value = row.get(field)
            if value is None:
                return None
            try:
                value = float(value)
            except (ValueError, TypeError, OverflowError):
                value = None
            if value is None or not math.isfinite(value):
                problems.add("Invalid or nonfinite " + field)
                return None
            return value

        names = (
            "epoch",
            "train_loss",
            "queries",
            "lr",
            "inner_ndcg20",
            "inner_recall20",
            "val_spread",
            "val_margin",
        ) + extended
        rows = [{k: number(row, k) for k in names} for row in curve]
        values = {k: [r[k] for r in rows if r[k] is not None] for k in names}
        chosen = number(fit, "epoch")
        picked = next((r for r in rows if r["epoch"] == chosen), {})
        valid = [r for r in rows if r["inner_ndcg20"] is not None]
        expected = extended + (("val_spread", "val_margin") if valid else ())
        missing = [k for k in expected if not values[k]]
        if not rows:
            telemetry = "V014 import with no recorded curve" if legacy else "no recorded curve"
            if fit and not legacy:
                review.append("Check missing fit log before interpreting this score")
        elif missing and legacy:
            telemetry = "historical V014 curve without all V015 diagnostics"
        elif missing:
            telemetry = "partial curve"
        else:
            telemetry = "recorded"
        diagnostics = dict(
            chosen_epoch=chosen,
            logged_epochs=len(rows),
            validation_epochs=len(valid),
            missing=missing,
            observed_counts={k: len(v) for k, v in values.items()},
        )
        if rows:
            epochs = values["epoch"]
            if len(epochs) != len(rows) or any(
                b != a + 1 for a, b in zip(epochs[:-1], epochs[1:], strict=True)
            ):
                problems.add("Missing, repeated or out-of-order epoch")
            if chosen is None or not picked:
                problems.add("Chosen epoch absent from logged curve")
            if len(values["train_loss"]) < len(rows):
                review.append("Incomplete loss history")
        for k in ("queries", "updates"):
            if values[k]:
                diagnostics["min_epoch_" + k] = min(values[k])
                if min(values[k]) <= 0:
                    problems.add("Epoch with no " + k)
        if values["lr"] and max(values["lr"]) <= 0:
            problems.add("No positive learning rate recorded")
        if values["grad_mean"]:
            diagnostics["last_grad_mean"] = values["grad_mean"][-1]
            if max(values["grad_mean"][-2:]) < 1e-7:
                review.append("Near-zero recent gradients. Check masks and gradient flow")
        if values["grad_max"]:
            diagnostics["peak_grad_norm"] = max(values["grad_max"])
        clips = values["clip_rate"]
        if clips:
            diagnostics["peak_clip_rate"] = max(clips)
            if min(clips) < 0 or max(clips) > 1:
                problems.add("Clip rate outside [0,1]")
            elif sum(v >= 0.5 for v in clips) >= 2:
                review.append(
                    "At least half of updates clipped in multiple epochs. Check loss scale and LR"
                )
        loss = values["train_loss"]
        if loss:
            diagnostics.update(first_loss=loss[0], last_loss=loss[-1])
            if len(loss) >= 4 and max(loss[-3:]) - min(loss[-3:]) < 1e-6 * max(1.0, abs(loss[-3])):
                review.append("Flat recent loss. Check optimizer steps and learning rate")
        for k in ("train_margin", "val_margin", "val_spread"):
            if values[k]:
                diagnostics[k] = dict(first=values[k][0], chosen=picked.get(k), last=values[k][-1])
        if picked.get("val_spread") is not None and picked["val_spread"] < 1e-5:
            review.append("Nearly constant validation scores at checkpoint. Inspect ties and features")
        if any(v < 0 or v > 1.000001 for k in ("inner_ndcg20", "inner_recall20") for v in values[k]):
            problems.add("Validation metric outside [0,1]")
        if valid:
            peak = max(valid, key=lambda r: r["inner_ndcg20"])
            last = valid[-1]
            drop = peak["inner_ndcg20"] - last["inner_ndcg20"]
            jumps = [
                abs(b["inner_ndcg20"] - a["inner_ndcg20"])
                for a, b in zip(valid[:-1], valid[1:], strict=True)
            ]
            diagnostics.update(
                peak_epoch=peak["epoch"],
                peak_ndcg20=peak["inner_ndcg20"],
                chosen_ndcg20=picked.get("inner_ndcg20"),
                peak_to_last_drop=drop,
                max_epoch_jump=max(jumps, default=0.0),
            )
            probes = [
                r
                for r in curve
                if r.get("train_probe_ndcg20") is not None and r.get("inner_ndcg20") is not None
            ]
            if probes:
                diagnostics["probe_delta"] = (
                    probes[-1]["train_probe_ndcg20"] - probes[0]["train_probe_ndcg20"]
                )
                diagnostics["stopping_delta"] = probes[-1]["inner_ndcg20"] - probes[0]["inner_ndcg20"]
                if diagnostics["probe_delta"] > 0.005 and diagnostics["stopping_delta"] < -0.001:
                    review.append(
                        "Training probe rose while stopping NDCG fell. Check overfit and cohort shift"
                    )
            if len(valid) == 1:
                review.append("Only one stopping score. Learning trend unknown")
            elif peak is valid[0]:
                review.append("First epoch peaked. Check early overshoot and objective changes")
            elif peak is last:
                review.append("Last epoch peaked. Training budget may bind")
            if jumps and max(jumps) >= 0.003:
                review.append(
                    "Stopping NDCG changed by at least 0.003 in one interval. Check seed sensitivity"
                )
            if (
                drop >= 0.001
                and peak["train_loss"] is not None
                and last["train_loss"] is not None
                and last["train_loss"] < peak["train_loss"]
            ):
                review.append(
                    "Loss improved as stopping NDCG fell. Possible overfit or objective mismatch"
                )
            blend = number(selection.get("heads", {}).get(head, {}), "ndcg20")
            if blend is not None and picked.get("inner_ndcg20") is not None:
                gap = blend - picked["inner_ndcg20"]
                diagnostics.update(blend_users_ndcg20=blend, blend_minus_stop=gap)
                if abs(gap) >= 0.005:
                    review.append(
                        "Stopping and blend cohorts differ by at least 0.005. Inspect cohort mix"
                    )
        report[head] = dict(
            origin=origin,
            telemetry=telemetry,
            integrity_flags=sorted(problems),
            review_flags=review,
            diagnostics=diagnostics,
            note="Heuristic checks only. Missing telemetry is unknown. Cohort noise, changing objectives "
            "and early stopping can mimic fitting problems. Compare like-for-like losses within a head.",
        )
    return report


def training_queries(a, graph, allowed, prefix, seed):
    # Each edge is a teaching target in at most one pass. Rebuild all
    # graph-derived evidence, even for users outside the active query block.
    rng = np.random.default_rng(seed)
    row = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
    assignment = rng.random(graph.nnz)
    users = np.flatnonzero(allowed & (np.diff(graph.indptr) > 0))
    views, names = [], []
    for rep in range(a.passes):
        for fold, group in enumerate(np.array_split(rng.permutation(users), 2)):
            block = np.zeros(graph.shape[0], bool)
            block[group] = True
            mask = block[row] & (assignment >= rep * 0.20) & (assignment < (rep + 1) * 0.20)
            visible, held = partition(graph, mask)
            ids = first_eligible(held, np.sort(group))
            if not len(ids):
                continue
            name = f"{prefix}_pass{rep + 1}_fold{fold + 1}"
            q = view(a, name, visible, ids, held, seed + 300 + 13 * rep + fold)
            views.append({k: q[k] for k in ("f", "history", "truth", "labels")})
            names.append(name)
    if not views:
        raise ValueError("No cross-fitted ranking examples")
    return views, names


def tune_graph(graph, target, seed):
    # Independent of eligibility on the outer split. Select a random target
    # cohort, then stratify *eligible inner* users by their visible history.
    rng = np.random.default_rng(seed)
    group = rng.permutation(target)[: min(6000, len(target) // 2)]
    tr, y = selection_mask(graph, group, seed + 1)
    users = first_eligible(y, group)
    h = np.diff(tr.indptr)[users]
    stop, select = [], []
    for keep in (h <= 5, (h >= 6) & (h <= 20), h > 20):
        eligible = rng.permutation(np.flatnonzero(keep))
        split = int(round(0.36 * len(eligible)))
        stop.extend(eligible[:split])
        select.extend(eligible[split:])
    if len(stop) < 5 or len(select) < 10:
        raise ValueError("Too few users for disjoint stopping and blend cohorts")
    stop, select = np.asarray(stop, np.int64), np.asarray(select, np.int64)
    allowed = np.ones(graph.shape[0], bool)
    allowed[group] = False
    if np.intersect1d(stop, select).size or allowed[users].any() or tr.multiply(y).nnz:
        raise RuntimeError("Inner holdout overlap")
    return tr, y, users, allowed, stop, select


def load_heads(a, root, info, heads):
    if set(info["fits"]) != set(heads):
        raise ValueError("Wrong stage heads")
    return {h: verify_head(a, root, h, info["fits"][h]) for h in heads}


def fit_stage(a, graph, target, prefix, seed, locked=None):
    """Fit without any outer truth argument. A final refit never retunes."""
    name = prefix + "_models"
    stage_key = dict(
        run=a.key,
        graph=fingerprint(graph),
        targets=user_hash(target),
        seed=seed,
        locked=locked,
        features=FEATURES,
    )
    root = checkpoint_path(a, name, stage_key)
    heads = HEADS if locked is None else tuple(h for h in HEADS if h in locked["weights"])
    commit = root / "complete.json"
    if commit.exists():
        try:
            info = read_json(commit)
            if info["graph"] != stage_key["graph"] or info["seed"] != seed:
                raise ValueError("Model graph differs")
            if locked is not None and info["recipe"] != locked:
                raise ValueError("Locked recipe differs")
            if locked is None and info["recipe"]["weights"] != info["selection"]["weights"]:
                raise ValueError("Incorrect selection")
            if any(info["recipe"]["epochs"][h] != info["fits"][h]["epoch"] for h in heads):
                raise ValueError("Changed epoch")
            valid_views = {prefix + "_inner"} | {
                f"{prefix}_pass{j}_fold{k}" for j in range(1, a.passes + 1) for k in (1, 2)
            }
            if not set(info["views"]) <= valid_views:
                raise ValueError("Unexpected stage name")
            models = load_heads(a, root, info, heads)
        except Exception as exc:
            reuse_log(a, "V015", name, "stage", "recheck heads " + type(exc).__name__)
            commit.replace(root / ("incomplete_" + uuid.uuid4().hex + ".json"))
        else:
            for tag in info["views"]:
                meta = a.root / tag / "committed.json"
                if meta.is_file():
                    a.report["stages"][tag] = dict(read_json(meta), restored=True)
            record_stage(a, name, dict(info, restored=True))
            retire(a, info["views"])
            reuse_log(a, "V015", name, "all models")
            maybe_pause(a, "reuse", name)
            return models, info
    started = time.monotonic()
    models, fits = available_heads(a, root, stage_key, heads, locked)
    info = dict(seed=seed, graph=stage_key["graph"], fits=fits)
    stop = None
    if locked is None:
        tr, y, users, allowed, st, sel = tune_graph(graph, target, seed + 10)
        tune = view(a, prefix + "_inner", tr, users, y, seed + 200)
        info["stopping"] = graph_info(tr, users[st])
        info["blending"] = graph_info(tr, users[sel])
        info["cohort_signatures"] = dict(stop=user_hash(users[st]), blend=user_hash(users[sel]))
        stop = (tune, st)
    else:
        tr = graph
        allowed = np.ones(tr.shape[0], bool)
    views, names = [], []
    if len(models) < len(heads):
        views, names = training_queries(a, tr, allowed, prefix, seed + 600)
        stats = normalizers(views)
        info["training_support"] = {tag: view_report(q) for tag, q in zip(names, views, strict=True)}
        info["distribution_audit"] = feature_audit(tune if locked is None else views[0], stats)
        info["distribution_audit"]["sample"] = "inner" if locked is None else "first training view"
        write_json(
            root / "training_audit.json",
            dict(
                training_support=info["training_support"], distribution_audit=info["distribution_audit"]
            ),
        )
        for h in heads:
            if h in models:
                continue
            rounds = a.epochs if locked is None else int(locked["epochs"][h])
            hseed = model_seed(h, seed)
            model, detail = fit_head(a, root, h, views, stats, hseed, stop, rounds)
            detail.update(seed=hseed, origin="trained")
            save_done(root, h, detail)
            info["fits"][h] = detail
            models[h] = model
            a.report.setdefault("fit_log", {}).setdefault(name, {})[h] = detail
            make_inventory(a)
    else:
        # An interruption between the final head and stage commit may leave
        # complete matrices on disk. Recover their summaries, then retire them.
        for j in range(1, a.passes + 1):
            for k in (1, 2):
                tag = f"{prefix}_pass{j}_fold{k}"
                meta = a.root / tag / "committed.json"
                if meta.is_file():
                    try:
                        record = read_json(meta)
                        if record["identity"]["run"] == a.key and record["identity"]["stage"] == tag:
                            names.append(tag)
                            a.report["stages"][tag] = dict(record, restored=True)
                    except (OSError, KeyError, TypeError, ValueError):
                        reuse_log(a, "V015", tag, "metadata", "summary unavailable")
        with contextlib.suppress(OSError, KeyError, TypeError, ValueError):
            audit = read_json(root / "training_audit.json")
            for field in ("training_support", "distribution_audit"):
                info[field] = audit[field]
    if locked is None:
        names.append(prefix + "_inner")
        preds = {h: predict(models[h], tune, a, sel) for h in heads}
        selection = choose_recipe(tune, sel, preds, seed + 720)
        info["selection"] = selection
        info["recipe"] = dict(weights=selection["weights"], epochs={h: fits[h]["epoch"] for h in heads})
        stop = None
        del tune, preds
        log(prefix, "locked on blend users", selection["winner"], info["recipe"])
    else:
        info["recipe"] = locked
    info["views"] = names
    info["health"] = health_report(info, heads)
    for h, r in info["health"].items():
        if r["integrity_flags"] or r["review_flags"]:
            log(name, h, "review", r["integrity_flags"] + r["review_flags"])
    info["seconds"] = round(time.monotonic() - started, 2)
    write_json(commit, info)
    make_inventory(a)
    record_stage(a, name, info)
    del views, models
    clear(a)
    retire(a, names)
    return load_heads(a, root, info, heads), info


def all_scores(a, q, models, recipe, selection=None):
    scores = {name: predict(m, q, a) for name, m in models.items()}
    scores["selected"] = blend(scores, recipe["weights"], a.pool_size)
    if selection is not None:
        scores["catalog"] = np.asarray(q["f"][:, :, L], np.float32)
        scores["bag"] = blend(scores, BAG, a.pool_size)
        scores["v014"] = blend(scores, selection["v014"]["weights"], a.pool_size)
        for name in ("mixed", "context", "pair_mean", "slate_mean", "fixed_diverse"):
            scores[name] = blend(scores, NEW_RECIPES[name], a.pool_size)
    cold = q["history"] == 0
    for s in scores.values():
        s[cold] = q["f"][cold, :, 1]
        if not np.isfinite(s).all():
            raise ArithmeticError("Invalid final score")
    return scores


@torch.no_grad()
def perturbation_report(a, q, models, predictions):
    """Hold the ranker and production pool fixed. Silence one feature family
    with its training mean. These conditional sensitivities cannot be added.
    """
    k = a.pool_size
    y = q["labels"][:, :k]
    truth = q["truth"]
    hist = q["history"]
    report = {}
    for head in ("interaction", "slate"):
        model = models[head]
        full = rank_metrics(y, truth, predictions[head][:, :k])["ndcg20"]
        model.eval()
        for tag, block in (
            ("pairs", slice(OLD_D, OLD_D + PAIR_DIM)),
            ("signed_influence", slice(OLD_D + PAIR_DIM, D)),
        ):
            altered = np.empty(y.shape, np.float32)
            for part in chunks(len(hist), 64):
                raw = from_rows(q["f"], np.arange(part.start, part.stop), a.device)[:, :k]
                raw[:, :, block] = model.mu[block]
                altered[part] = model(raw).cpu().numpy()
            altered[hist == 0] = predictions[head][hist == 0, :k]
            if not np.isfinite(altered).all():
                raise ArithmeticError("Invalid sensitivity prediction")
            delta = full - rank_metrics(y, truth, altered)["ndcg20"]
            result = {}
            for key, group in (
                ("all", np.ones(len(hist), bool)),
                ("0-5", hist <= 5),
                ("6-20", (hist >= 6) & (hist <= 20)),
                ("21+", hist > 20),
            ):
                v = delta[group]
                if len(v):
                    result[key] = dict(
                        users=len(v),
                        full_minus_masked=float(v.mean()),
                        wins=int((v > 0).sum()),
                        losses=int((v < 0).sum()),
                        se=float(v.std() / np.sqrt(len(v))),
                    )
            report[head + "_" + tag] = result
    return report


def compact_archive(path, predictions, history, truth, labels, ranks, k):
    """Keep the union of joint head top 20s and selected top 40.
    The exact selected score and source ranks permit auditing retrieval.
    Quantized head scores are for diagnostics, not an exact blend replay.
    """
    n = len(truth)
    keep = np.zeros((n, k), bool)
    for key, v in predictions.items():
        for sl in chunks(n, 512):
            top = np.argsort(-v[sl, :k], axis=1, kind="stable")[:, : 40 if key == "selected" else 20]
            np.put_along_axis(keep[sl], top, True, axis=1)
    r, c = np.nonzero(keep)
    names = [j for j in predictions if j != "selected"]
    codes, scales, origins = [], [], []
    for name in names:
        v = predictions[name][r, c]
        low = np.full(n, np.inf, dtype=np.float32)
        high = np.full(n, -np.inf, dtype=np.float32)
        np.minimum.at(low, r, v)
        np.maximum.at(high, r, v)
        scale = np.maximum(1.0e-6, (high - low) / 255)
        codes.append(np.rint((v - low[r]) / scale[r]).clip(0, 255).astype(np.uint8))
        origins.append(low)
        scales.append(scale)
    cat, loc = ranks["catalog"][r, c], ranks["local"][r, c]
    note = (
        "Truncated union of top 20 from every joint head and selected top 40. "
        "Offsets delimit anonymous rows. Zero-based joint position. "
        "Catalog and local ranks one-based, zero absent. Source bits 1 joint 2 catalog 4 local. "
        "Head score approx origin[model,row]+scale[model,row]*code[model,entry]. "
        "Larger is better. Selected score stored directly. No exact new blend evaluation."
    )
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as stream:
        np.savez_compressed(
            stream,
            note=note,
            width=k,
            offsets=np.r_[0, keep.sum(1).cumsum()],
            position=c.astype(np.uint16),
            history_size=history,
            full_hidden_count=truth,
            source=(1 + 2 * (cat > 0) + 4 * (loc > 0)).astype(np.uint8),
            catalog_rank=cat,
            local_rank=loc,
            labels=labels[r, c],
            model_names=np.asarray(names),
            origin=np.stack(origins),
            scale=np.stack(scales),
            code=np.stack(codes),
            selected=predictions["selected"][r, c],
        )
    os.replace(partial, path)


def write_submission(a, x, q, scores, names, items, target):
    """Deterministic, atomic, checked again after serializing."""
    if not np.array_equal(target, q["users"]) or len(names) != len(target):
        raise ValueError("Test rows are out of order")
    path = a.output / "submission_v015.csv"
    tmp = path.with_suffix(".part")
    freq = np.bincount(x.indices, minlength=x.shape[1])
    fallback = np.argsort(-freq, kind="stable")
    cold = int((np.diff(x.indptr)[target] == 0).sum())
    rescue = 0
    ordered = np.argsort(-scores, axis=1, kind="stable")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["UserID", "item_list"])
        for i, u in enumerate(target):
            seen = set(x.indices[x.indptr[u] : x.indptr[u + 1]].tolist())
            rec = []
            for j in q["ids"][i, ordered[i]]:
                if 0 <= j < len(items) and j not in seen and freq[j] > 0:
                    rec.append(j)
                    seen.add(j)
                if len(rec) == 20:
                    break
            if len(rec) < 20:
                rescue += 1
                for j in fallback:
                    if j not in seen and freq[j] > 0:
                        rec.append(j)
                        seen.add(j)
                    if len(rec) == 20:
                        break
            if len(rec) != 20:
                raise ValueError("Fewer than 20 valid unseen items")
            out.writerow([names[i], " ".join(items[rec])])
    index = {key: i for i, key in enumerate(items)}
    with tmp.open("r", encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["UserID", "item_list"]:
            raise ValueError("Submission header differs from sample")
        for i, u in enumerate(target):
            row = next(rows, None)
            if not row or len(row) != 2 or row[0] != names[i]:
                raise ValueError("Submission order or row error")
            ids = row[1].split(" ")
            if len(ids) != 20 or len(set(ids)) != 20 or any(j not in index for j in ids):
                raise ValueError("Invalid serialized recommendations")
            if set(x.indices[x.indptr[u] : x.indptr[u + 1]]).intersection(index[j] for j in ids):
                raise ValueError("Seen recommendation after serialization")
        if next(rows, None) is not None:
            raise ValueError("Extra submission rows")
    os.replace(tmp, path)
    return dict(
        file=path.name,
        rows=len(target),
        items_per_user=20,
        checked=True,
        cold_users=cold,
        filled_rows=rescue,
        automatic_submission=False,
    )


@njit
def held_support(up, ui, ip, iu, yp, yi, users):
    """Count all held-out items by support AFTER model choice and prediction.

    Column 0 has no audience, column 1 has an audience but no shared peer,
    column 2 has exactly one shared peer, and column 3 has several.
    No truth item is inserted into any model feature or candidate list.
    """
    flag = np.full(len(up) - 1, -1, np.int32)
    result = np.zeros((len(users), 4), np.int32)
    for b in range(len(users)):
        u = users[b]
        for p in range(up[u], up[u + 1]):
            j = ui[p]
            for t in range(ip[j], ip[j + 1]):
                flag[iu[t]] = b
        for p in range(yp[u], yp[u + 1]):
            i = yi[p]
            if ip[i] == ip[i + 1]:
                result[b, 0] += 1
                continue
            count = 0
            for t in range(ip[i], ip[i + 1]):
                if flag[iu[t]] == b:
                    count += 1
                    if count == 2:
                        break
            result[b, count + 1] += 1
    return result


def support_breakdown(x, y, q, selected, k):
    """Diagnostic sink only. Distinguish popularity from peer corroboration."""
    users = q["users"]
    xt = x.T.tocsr()
    counts = held_support(x.indptr, x.indices, xt.indptr, xt.indices, y.indptr, y.indices, users)
    if not np.array_equal(counts.sum(1), q["truth"]):
        raise ValueError("Support bins do not sum to all positives")
    ix = np.argsort(-selected[:, :k], axis=1, kind="stable")[:, :20]
    found = q["labels"][:, :k].astype(bool)
    # The raw field stores log(1 + number of distinct supporting peers).
    v = q["f"][:, :k, LOCAL_BASE.index("distinct_consumers")]
    level = np.where(v == 0, 1, np.where(v < 0.90, 2, 3))
    retrieved, correct = [], []
    for j in range(4):
        m = found & (level == j)
        retrieved.append(m.sum(1))
        correct.append(np.take_along_axis(m, ix, axis=1).sum(1))
    h = q["history"]
    strata = {"all": h >= 0, "0-5": h <= 5, "6-20": (h > 5) & (h <= 20), "21+": h > 20}
    by_group = {}
    for key, group in strata.items():
        by_group[key] = dict(
            held=counts[group].sum(0).tolist(),
            retrieved=[int(v[group].sum()) for v in retrieved],
            hits20=[int(v[group].sum()) for v in correct],
        )
    d = np.diff(xt.indptr)[y[users].indices]
    pop = q["pop"][:, :k]
    by_degree = {}
    for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 20), (21, 100), (101, x.shape[0])):
        if hi < lo:
            continue
        relevant = found & (pop >= lo) & (pop <= hi)
        hits = np.take_along_axis(relevant, ix, axis=1)
        by_degree[f"{lo}-{hi}"] = dict(
            held=int(((d >= lo) & (d <= hi)).sum()),
            retrieved=int(relevant.sum()),
            hits5=int(hits[:, :5].sum()),
            hits20=int(hits.sum()),
        )
    return dict(
        bins=["no audience", "no shared peer", "one peer", "multiple peers"],
        by_history=by_group,
        by_visible_item_degree=by_degree,
    )


# Outer reporting is a sink. Neither the recipe nor the predictions are modified.
def diag_values(ranked, truth):
    y = ranked[:, :20].astype(np.float64)
    gain = y * DISC[None, :] / IDCG[np.minimum(20, truth), None]
    hits = y.sum(1).astype(np.int64)
    h5 = y[:, :5].sum(1).astype(np.int64)
    return dict(
        ndcg20=gain.sum(1),
        recall20=hits / truth,
        hits=hits,
        hits5=h5,
        hits6_20=hits - h5,
        ndcg_from_1_5=gain[:, :5].sum(1),
        ndcg_from_6_20=gain[:, 5:].sum(1),
    )


def diag_summary(values, group):
    n = int(group.sum())
    result = dict(users=n, zero_hit_users=int((values["hits"][group] == 0).sum()))
    for k, v in values.items():
        result[k] = int(v[group].sum()) if k.startswith("hits") else float(v[group].mean())
    return result


def diag_changes(new, old, labels, truth, new_values, old_values):
    # Column positions align across candidate pools for each individual query.
    # DCG change = new-only gain - removed-only gain + movement of common items.
    common = new[:, :, None] == old[:, None, :]
    added, removed = ~common.any(2), ~common.any(1)
    a = np.take_along_axis(labels, new, axis=1) * added
    b = np.take_along_axis(labels, old, axis=1) * removed
    replace = ((a.astype(float) - b) @ DISC) / IDCG[np.minimum(20, truth)]
    diff = new_values["ndcg20"] - old_values["ndcg20"]
    return dict(
        delta=diff,
        replacement=replace,
        reordering=diff - replace,
        changed_items=added.sum(1),
        added_hits=a.sum(1),
        displaced_hits=b.sum(1),
        rescued=(new_values["hits"] > 0) & (old_values["hits"] == 0),
        lost=(new_values["hits"] == 0) & (old_values["hits"] > 0),
        delta_hits5=new_values["hits5"] - old_values["hits5"],
        delta_hits6_20=new_values["hits6_20"] - old_values["hits6_20"],
        delta_ndcg_1_5=new_values["ndcg_from_1_5"] - old_values["ndcg_from_1_5"],
        delta_ndcg_6_20=new_values["ndcg_from_6_20"] - old_values["ndcg_from_6_20"],
    )


def diag_pair(change, group):
    d = change["delta"][group]
    m = float(d.mean())
    e = float(1.96 * d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None
    up, down = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    out = dict(
        users=len(d),
        improved=up,
        worse=down,
        unchanged=len(d) - up - down,
        descriptive_95pct=[m - e, m + e] if e is not None else None,
    )
    for k, v in change.items():
        out[k] = float(v[group].mean()) if v.dtype.kind == "f" else int(v[group].sum())
    return out


def diag_ranks(pos, shape):
    # One-based source rank. Zero denotes absence from that source.
    r = np.zeros(shape, np.uint16)
    np.put_along_axis(r, pos, np.arange(1, pos.shape[1] + 1, dtype=np.uint16)[None, :], axis=1)
    return r


def diag_archive(path, predictions, history, truth, labels, ranks, k):
    # Save all joint and comparator positions. Never serialize item or user identifiers.
    n, width = labels.shape
    mask = np.zeros_like(labels, dtype=np.uint8)
    for bit, name in enumerate(("joint", "catalog", "local")):
        mask |= (ranks[name] > 0).astype(np.uint8) << bit
    note = (
        "Dense aligned [query,position] arrays. Offsets for C-order flattening. "
        "First K columns are production. Source bits 1=joint 2=catalog 4=local. "
        "Zero bits indicate unused padding outside all pools. Ranks are one-based, 0=absent. "
        "score_<model> stores actual inference scores, larger first. Selected is float32. "
        "Other scores are float16 approximations and can introduce ties. "
        "For exact metrics use the CSVs. No missing positives are inserted."
    )
    payload = dict(
        note=note,
        width=k,
        offsets=np.arange(n + 1, dtype=np.int64) * width,
        position=np.arange(width, dtype=np.int32),
        model_names=np.array(list(predictions)),
        history_size=history,
        full_hidden_count=truth,
        labels=labels,
        source=mask,
    )
    for key, rank in ranks.items():
        payload[key + "_rank"] = rank
    for name, values in predictions.items():
        payload["score_" + name] = (
            np.asarray(values, np.float32)
            if name == "selected"
            else (np.clip(values, -65504.0, 65504.0).astype(np.float16))
        )
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    tmp.replace(path)


def exposure_report(folder, q, top, groups):
    """Aggregate recommendation slots by visible item support and rank.

    For each model and history group, contributions across disjoint bins sum
    to macro NDCG@20 and Recall@20, including users with no hits. Exposure
    counts refer only to recommendations in this offline evaluation.
    """
    truth = np.asarray(q["truth"], dtype=np.int64)
    ideal = IDCG[np.minimum(20, truth)]
    rows = []
    for name in (
        "selected",
        "v014",
        "stable",
        "bag",
        "interaction",
        "gain",
        "slate",
        "balanced",
        "pair_mean",
        "slate_mean",
    ):
        if name not in top:
            continue
        pos = top[name][:, :20]
        degree = np.take_along_axis(q["pop"], pos, axis=1)
        hits = np.take_along_axis(q["labels"], pos, axis=1).astype(bool)
        if (degree <= 0).any():
            raise ValueError("A recommended item has no visible audience")
        buckets = np.searchsorted([2, 5, 20, 100], degree, side="left")
        for label, group in groups.items():
            users = int(group.sum())
            if not users:
                continue
            for lo, hi in ((1, 1), (2, 5), (6, 10), (11, 20)):
                band = slice(lo - 1, hi)
                support = buckets[group, band]
                y = hits[group, band]
                gain = y * DISC[None, band] / ideal[group, None]
                for j, degree_bin in enumerate(("1-2", "3-5", "6-20", "21-100", "101+")):
                    shown = support == j
                    slots = int(shown.sum())
                    correct = (shown & y).sum(1)
                    total = int(correct.sum())
                    rows.append(
                        dict(
                            model=name,
                            history=label,
                            users=users,
                            visible_item_degree=degree_bin,
                            low=lo,
                            high=hi,
                            slots=slots,
                            slot_share=slots / support.size,
                            users_exposed=int(shown.any(1).sum()),
                            hits=total,
                            users_with_hit=int((correct > 0).sum()),
                            precision=total / slots if slots else None,
                            ndcg20_contribution=float(gain[shown].sum() / users),
                            recall20_contribution=float((correct / truth[group]).mean()),
                        )
                    )
    pd.DataFrame(rows).to_csv(folder / "exposure.csv", index=False, float_format="%.10g")


def assess_outer(folder, q, predictions, recipe, full_archive=False):
    """Compare frozen scores at fixed widths. Slate context is the joint production prefix."""
    y = np.asarray(q["labels"], np.uint8)
    n, width = y.shape
    history = np.asarray(q["history"], np.int64)
    truth = np.asarray(q["truth"], np.int64)
    k = q["cat_pos"].shape[1]
    if not n or k < 20 or width >= 65535 or np.any(truth < 1):
        raise ValueError("Invalid outer rows, width or full hidden counts")
    if y.max() > 1 or (y.sum(1) > truth).any():
        raise ValueError("Inconsistent outer labels")
    groups = {
        "all": np.ones(n, bool),
        "0-5": history <= 5,
        "6-20": (history > 5) & (history <= 20),
        "21+": history > 20,
    }
    groups = {s: g for s, g in groups.items() if g.any()}
    pools = dict(
        joint=np.broadcast_to(np.arange(k, dtype=np.int32), (n, k)),
        catalog=q["cat_pos"],
        local=q["local_pos"],
    )
    ranks = {}
    for name, pos in pools.items():
        if pos.shape != (n, k) or pos.min() < 0 or pos.max() >= width:
            raise ValueError(f"Bad positions for {name}")
        ranks[name] = diag_ranks(pos, y.shape)
        if (np.count_nonzero(ranks[name], axis=1) != k).any():
            raise ValueError(f"Repeated positions for {name}")
    user = dict(history_size=history, truth_count=truth, candidate_hits=y[:, :k].sum(1))
    bands, comparisons, paired, models = [], [], {}, {}
    stats, top = {}, {}

    def record(name, relevance, columns=None):
        value = diag_values(relevance, truth)
        stats[name] = value
        if columns is not None:
            top[name] = columns[:, :20].copy()
        for metric, vector in value.items():
            if metric in ("ndcg20", "hits", "hits5", "recall20"):
                user[f"{name}_{metric}"] = vector
        for label, group in groups.items():
            summary = diag_summary(value, group)
            if label == "all":
                models[name] = summary
            comparisons.append(dict(model=name, history=label, **summary))
            for lo, end in ((1, 1), (2, 5), (6, 10), (11, 20), (21, 40), (41, 100), (101, 320), (321, k)):
                hi = min(end, relevance.shape[1])
                if hi < lo:
                    continue
                hits = relevance[group, lo - 1 : hi].sum(1)
                bands.append(
                    dict(
                        model=name,
                        history=label,
                        low=lo,
                        high=hi,
                        users=len(hits),
                        positives=int(hits.sum()),
                        users_with_hit=int((hits > 0).sum()),
                        precision=float(hits.mean() / (hi - lo + 1)),
                    )
                )

    def rerank(head, pos):
        # Stable ties retain the retrieval order for that pool.
        scores = predictions[head]
        cols = np.empty(pos.shape, dtype=np.int32)
        for lo in range(0, n, 512):
            sl = slice(lo, lo + 512)
            v = np.take_along_axis(scores[sl], pos[sl], axis=1)
            if not np.isfinite(v).all():
                raise ArithmeticError(f"Nonfinite outer scores for {head}")
            idx = np.argsort(-v, axis=1, kind="stable")
            cols[sl] = np.take_along_axis(pos[sl], idx, axis=1)
        return cols

    def contrast(a, b):
        change = diag_changes(top[a], top[b], y, truth, stats[a], stats[b])
        key = a + "_vs_" + b
        paired[key] = {s: diag_pair(change, g) for s, g in groups.items()}
        if a == "selected" and b in ("residual", "bag", "v014", "stable"):
            user.update({key + "_" + field: v for field, v in change.items()})
        return paired[key]["all"]

    for head in predictions:
        ordered = rerank(head, pools["joint"])
        record(head, np.take_along_axis(y, ordered, axis=1), ordered)
        del ordered
    for head in predictions:
        if head != "residual":
            contrast(head, "residual")
    for head in predictions:
        if head != "stable":
            contrast(head, "stable")
        if head != "bag":
            contrast(head, "bag")
        if head != "v014":
            contrast(head, "v014")
    for other in ("gain", "slate", "interaction", "balanced", "mixed", "context"):
        contrast("selected", other)
    for first, second in (
        ("interaction_b", "interaction"),
        ("slate_b", "slate"),
        ("slate_mean", "pair_mean"),
        ("pair_mean", "interaction"),
        ("slate_mean", "slate"),
    ):
        contrast(first, second)
    contrast("gain", "interaction")
    contrast("slate", "interaction")
    contrast("stable", "direct")
    contrast("direct", "residual")
    exposure_report(folder, q, top, groups)
    raw = {}
    for j, source in enumerate(SOURCE_NAMES):
        key = "raw_" + str(source)
        record(key, q["source_hits"][:, j, :20])
        raw[str(source)] = models[key]
    for head, pool in (("witness", "local"), ("residual", "catalog")):
        ordered = rerank(head, pools[pool])
        record(head + "_on_" + pool, np.take_along_axis(y, ordered, axis=1), ordered)
        del ordered
    contrast("witness_on_local", "residual_on_catalog")
    contrast("selected", "residual_on_catalog")
    conversion = {}
    for depth in sorted({min(k, 320), k}):
        out = {}
        included = {s: (r > 0) & (r <= depth) for s, r in ranks.items()}
        names = {}
        for pool, positions in pools.items():
            pos = positions[:, :depth]
            key = "selected" if pool == "joint" and depth == k else f"selected_{pool}_{depth}"
            names[pool] = key
            if key != "selected":
                ordered = rerank("selected", pos)
                record(key, np.take_along_axis(y, ordered, axis=1), ordered)
                del ordered
            pre = np.take_along_axis(y, pos, axis=1)
            record(f"retrieved_{pool}_{depth}", pre, pos)
            h = pre.sum(1)
            user[f"{pool}_hits_at_{depth}"] = h
            picked = top[key]
            promoted = np.take_along_axis(ranks[pool], picked, axis=1) > 20
            hits = np.take_along_axis(y, picked, axis=1)
            data = dict(
                selected=models[key],
                positives=int(h.sum()),
                no_hits=int((h == 0).sum()),
                retrieved_but_missed=int(((h > 0) & (stats[key]["hits"] == 0)).sum()),
                micro_recall=float(h.sum() / truth.sum()),
                macro_recall=float((h / truth).mean()),
                promotions=int(promoted.sum()),
                promoted_hits=int((hits * promoted).sum()),
                vs_retrieved=contrast(key, f"retrieved_{pool}_{depth}"),
            )
            out[pool] = data
        for pool, key in names.items():
            for ref, ref_key in names.items():
                if ref == pool:
                    continue
                exclusive = included[pool] & ~included[ref]
                p = np.take_along_axis(exclusive, top[key], axis=1)
                data = dict(
                    pool_only_slots=int(exclusive.sum()),
                    pool_only_hits=int(y[exclusive].sum()),
                    top20_only_from_pool=int(p.sum()),
                    hits_only_from_pool=int((p * np.take_along_axis(y, top[key], axis=1)).sum()),
                    paired=contrast(key, ref_key),
                )
                out[pool]["vs_" + ref] = data
        conversion[str(depth)] = out
    if k > 320:
        contrast("selected", "selected_joint_320")
    for row in comparisons:
        delta = paired.get(row["model"] + "_vs_residual")
        if delta:
            row["vs_residual"] = delta[row["history"]]["delta"]
    for filename, records in (
        ("validation_users", user),
        ("ranker_comparison", comparisons),
        ("rank_bands", bands),
    ):
        pd.DataFrame(records).to_csv(folder / (filename + ".csv"), index=False, float_format="%.10g")
    write_json(folder / "paired_ranking.json", paired)
    write_json(folder / "source_conversion.json", conversion)
    archive = diag_archive if full_archive else compact_archive
    archive(folder / "validation_candidates.npz", predictions, history, truth, y, ranks, k)
    return dict(
        selected=models["selected"],
        rankers=models,
        paired=paired,
        raw_sources=raw,
        source_conversion=conversion,
        recipe=recipe,
        interpretation="Head comparisons use the joint pool unless named otherwise. "
        "Pool swaps hold scores fixed. Intervals describe user variation on one mask. "
        "Raw source scores use their full-catalog top 20. All IDCGs use full hidden counts.",
    )


REVIEW_FILES = (
    "outer_summary.json",
    "paired_ranking.json",
    "source_conversion.json",
    "ranker_comparison.csv",
    "rank_bands.csv",
    "exposure.csv",
    "validation_users.csv",
    "validation_candidates.npz",
    "selection.json",
)


def flush_report(a):
    report = a.report
    report["elapsed_seconds"] = round(time.monotonic() - a.start, 2)
    report["resources"] = dict(
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        disk_free_gib=shutil.disk_usage(a.output).free / GIB,
    )
    if a.device == "cuda" and a.gpu_ready:
        # Notebook-wide high water mark, including work before this invocation.
        report["resources"]["session_peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    if hasattr(a, "root"):
        report["resources"]["checkpoint_gib"] = (
            sum(p.stat().st_size for p in a.root.rglob("*") if p.is_file()) / GIB
        )
    write_json(a.output / "v015_metrics.json", report)


def training_feedback(a):
    result = {tag: stage["health"] for tag, stage in a.report["stages"].items() if "health" in stage}
    for tag, fits in a.report.get("fit_log", {}).items():
        if tag not in result:
            result[tag] = health_report(dict(fits=fits), list(fits))
    progress = a.report.get("progress", {})
    if progress and progress["head"] not in result.get(progress["stage"], {}):
        h = progress["head"]
        partial = dict(origin="incomplete", epoch=progress["best_epoch"], curve=progress["curve"])
        result.setdefault(progress["stage"], {}).update(health_report(dict(fits={h: partial}), [h]))
    return result


def feedback_rows(a):
    """Give each tested method a row even when the blend assigns it zero.
    This reporting function has no return path to training or selection.
    """
    rows = []
    for split, prefix in (("validation", "primary"), ("confirmation", "confirm")):
        assessment = a.report.get(split, {})
        stage = a.report["stages"].get(prefix + "_models", {})
        if "selected" not in assessment or "selection" not in stage:
            continue
        selection = stage["selection"]
        for name in (
            *HEADS,
            "bag",
            "pair_mean",
            "slate_mean",
            "mixed",
            "context",
            "fixed_diverse",
            "v014",
            "selected",
        ):
            metric = assessment["rankers"][name]
            health = stage["health"].get(name, {})
            fit = stage["fits"].get(name, {})
            row = dict(
                split=split,
                model=name,
                selection=selection["winner"],
                weight=selection["weights"].get(name, 0) if name in HEADS else None,
                seed=fit.get("seed"),
                origin=fit.get("origin", "derived scores"),
                epoch=fit.get("epoch"),
                ndcg20=metric["ndcg20"],
                recall20=metric["recall20"],
                hits5=metric["hits5"],
                hits20=metric["hits"],
                zero_hit_users=metric["zero_hit_users"],
                telemetry=health.get("telemetry"),
                integrity_flags=" | ".join(health.get("integrity_flags", [])),
                review_flags=" | ".join(health.get("review_flags", [])),
            )
            if name in selection["heads"]:
                row["inner_blend_ndcg20"] = selection["heads"][name]["ndcg20"]
            elif name in selection["trials"]:
                row["inner_blend_ndcg20"] = selection["trials"][name]["ndcg20"]
            else:
                trial = selection if name == "selected" else selection["v014"]
                row["inner_blend_ndcg20"] = trial["trials"][trial["winner"]]["ndcg20"]
            for ref in ("stable", "bag", "v014"):
                pair = assessment["paired"].get(name + "_vs_" + ref)
                if pair:
                    p = pair["all"]
                    interval = p["descriptive_95pct"]
                    row["delta_vs_" + ref] = p["delta"]
                    if interval is not None:
                        row["low_vs_" + ref], row["high_vs_" + ref] = interval
                    row["mid_history_delta_vs_" + ref] = pair.get("6-20", {}).get("delta")
                    row["users_won_vs_" + ref] = p["improved"]
                    row["users_lost_vs_" + ref] = p["worse"]
            rows.append(row)
    return rows


def package(a):
    """Strict output allowlist. Private checkpoints stay outside the review."""
    make_inventory(a)
    flush_report(a)
    write_json(
        a.output / "training_health.json",
        training_feedback(a),
    )
    rows = feedback_rows(a)
    if rows:
        pd.DataFrame(rows).to_csv(a.output / "model_feedback.csv", index=False, float_format="%.10g")
    note = f"""V015 feedback. Status {a.report["status"]}. Last completed {a.report.get("last_completed")}.
Start with outputs/v015_metrics.json and validation.selected, then confirmation.selected.
Scores on the live monitor are inner stopping scores only. The main recipe is
frozen on separate blend users before evaluation. Confirmation independently
refits the same selection rule on a correlated second split. No test score
is inferred. Only compare past aggregate scores if historical_alignment is true.
Read each split's ranker_comparison.csv, paired_ranking.json and source_conversion.json.
Residual adds a frozen catalog logit. Direct removes the skip. Stable drops
discounted swaps. Shared drops history gating. Witness reads only local
evidence, with training still conditioned on joint candidates. Linear is a
regularized additive control. Raw source top 20s come from the eligible catalog.
V014 denotes the reconstructed old selection rule. Bag is the seed average.
Interaction uses signed influence and higher-order ridge. Gain changes the
target. Balanced tempers high positive mass. Slate learns production context.
Read model_feedback.csv, training_health.json and the reuse log. exposure.csv
shows position and visible support. Sensitivity masks feature groups with
training means at fixed weights. Pool swaps hold joint context fixed.
The top-level stages dictionary includes cross-fit support, epoch logs, seeds,
selection, retained weights and checkpoints. Stage times that include other
stages must not be summed. See validation_candidates.npz field note for layout.
A blank evaluation section means no completed evaluation for that mask.
No submission, raw IDs, credentials, CSV inputs or weights belong in this ZIP.
Keep the checkpoint directory separately to resume in a fresh Kaggle session.
"""
    tmp = a.output / "V015_FULL_REVIEW.part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.write(ROOT, "source/version_015.py")
        archive.writestr("REVIEW.txt", note)
        for file in (
            "v015_metrics.json",
            "training_health.json",
            "model_feedback.csv",
            "dataset_audit.json",
            "monitor_summary.json",
            "training_history.csv",
            "plots/live_dashboard.png",
        ):
            if file == "model_feedback.csv" and not rows:
                continue
            if (a.output / file).is_file():
                archive.write(a.output / file, "outputs/" + file)
        for split in ("validation", "confirmation"):
            if split in a.review:
                for fn in REVIEW_FILES:
                    f = a.review[split] / fn
                    if f.is_file():
                        archive.write(
                            f,
                            "outputs/" + split + "/" + fn,
                            compress_type=zipfile.ZIP_STORED
                            if fn.endswith(".npz")
                            else zipfile.ZIP_DEFLATED,
                        )
    os.replace(tmp, a.output / "V015_FULL_REVIEW.zip")


def evaluate(a, name, visible, y, users, models, train_info, seed, split_seed):
    """Reporting only. No fitted weights or decisions come back from here."""
    started = time.monotonic()
    names = dict(visible=fingerprint(visible), hidden=fingerprint(y), users=user_hash(users))
    recipe = train_info["recipe"]
    state_key = digest({name: fit["sha256"] for name, fit in train_info["fits"].items()})
    folder = checkpoint_path(
        a,
        name + "_assessment",
        dict(run=a.key, signatures=names, recipe=recipe, seed=seed, mask=split_seed, weights=state_key),
    )
    summary_file = folder / "outer_summary.json"
    stage = name + "_outer"
    a.report["active"] = dict(phase="evaluation", stage=stage)
    restored = False
    manifest = folder / "review_hashes.json"
    if manifest.is_file() and all((folder / f).is_file() for f in REVIEW_FILES):
        try:
            hashes = read_json(manifest)
            if any(hashes[f] != file_sha(folder / f) for f in REVIEW_FILES):
                raise ValueError("Assessment digest changed")
            summary = read_json(summary_file)
            if summary["signatures"] != names or summary["recipe"] != recipe:
                raise ValueError("Restored assessment mismatch")
            summary["restored"] = True
            a.report["stages"][stage] = dict(summary["retrieval"], restored=True)
            restored = True
            reuse_log(a, "V015", stage, "evaluation")
        except (KeyError, TypeError, ValueError, OSError):
            reuse_log(a, "V015", stage, "assessment", "recomputing")
    if not restored:
        q = view(a, stage, visible, users, y, seed, audit=True)
        a.report["active"] = dict(phase="evaluation", stage=stage)
        pred = all_scores(a, q, models, recipe, train_info["selection"])
        summary = assess_outer(folder, q, pred, recipe, a.full_archive)
        summary["sensitivity"] = perturbation_report(a, q, models, pred)
        summary["distribution_audit"] = feature_audit(
            q, (models["interaction"].mu.cpu(), models["interaction"].scale.cpu())
        )
        summary["support"] = support_breakdown(visible, y, q, pred["selected"], a.pool_size)
        expected = (
            visible.nnz == 403610
            and y.nnz == 100902
            and len(users) == 13721
            and int(q["truth"].sum()) == 91631
            and summary["support"]["by_history"]["all"]["held"][0] == 171
        )
        aligned = names == HISTORICAL and expected and split_seed == 106139
        summary.update(
            signatures=names,
            mask_seed=split_seed,
            historical_alignment=aligned,
            retrieval=a.report["stages"][stage],
            historical_expected_counts=expected,
            seconds=round(time.monotonic() - started, 2),
        )
        if aligned:
            score = summary["selected"]["ndcg20"]
            summary["historical_aggregate_deltas"] = {j: score - v for j, v in HIST_SCORES.items()}
        elif name == "validation":
            log("Historical signatures or counts differ. Suppressing historical deltas.")
        write_json(folder / "selection.json", train_info["selection"])
        write_json(summary_file, summary)
        write_json(manifest, {f: file_sha(folder / f) for f in REVIEW_FILES})
        del pred, q
    a.review[name] = folder
    a.report[name] = summary
    a.report["last_completed"] = name
    log(name, "outer", summary["selected"])
    package(a)
    clear(a)
    retire(a, [stage])


def audit_data(x, original, target):
    n, m = x.shape
    non = np.setdiff1d(np.arange(n), target)
    actual = dict(
        users=n,
        items=m,
        edges=int(x.nnz),
        targets=len(target),
        cold_targets=int((np.diff(x.indptr)[target] == 0).sum()),
    )
    reference = dict(users=20000, items=34908, edges=504512, targets=15002, cold_targets=0)
    return dict(
        observed=actual,
        reference=reference,
        discrepancies=[k for k in actual if actual[k] != reference[k]],
        original_rows=original,
        duplicate_edges=original - int(x.nnz),
        target=graph_info(x, target),
        non_target_history=summary(np.diff(x.indptr)[non]),
        binary_csr=fingerprint(x),
        caveat="Unknown hidden-test mask. Unobserved pairs are unlabeled. Full data audit is descriptive only.",
    )


def protocol(a):
    return dict(
        outer="Global 20% CSR edges without replacement. Numeric-string order where possible. "
        "All sample targets with any held truth, including cold and zero-hit rows.",
        metric="Mean binary NDCG@20 and mean Recall@20 with every held item in the denominator. "
        "Candidate recall is micro. Unreachable items count as misses.",
        inner="Mask 20% independently for a random target block. Stratify eligible rows by visible "
        "length. 36% for head stopping, remainder for blending. Exclude entire block from ranker training.",
        training="Two query blocks per pass. Disjoint 20% edge bins. Every query graph and nested "
        "catalog fit is rebuilt without that query's targets. Router uses a second mask over "
        "half the users, all eligible positives and corrected hard/uniform comparisons. "
        "Ranking uses all joint alternatives. Scores are not calibrated probabilities. "
        "The probe includes up to 160 fixed train rows per view, weighted equally across sampled rows. "
        "Probe and stopping metrics have different data distributions. Validation objective omits the linear penalty. "
        "Epoch loss includes the current training objective. Swap losses activate in epoch two for four controls.",
        proposal="Best source rank followed by second rank on the deduplicated union. Local votes "
        "from screened SLIM, two regressions, item cosine and overlap lift. No final quotas.",
        widths=[min(a.pool_size, 320), a.pool_size],
        sources=list(SOURCE_NAMES),
        schema=FEATURES,
        comparisons=NEW_RECIPES,
        old_comparisons=RECIPES,
        selection=RULE,
        monitor="Inner stop only. Router and rank losses have different units.",
        confirmation="Independently refit selection procedure on a separate, correlated mask. "
        "Never feeds submission. No reuse of other-mask weights or labels.",
        submission="Primary inner recipe locked before outer evaluation. All-edge cross-fitting and retrieval with verified reuse.",
        archive="All audit positions"
        if a.full_archive
        else "Joint top 20 union plus selected top 40, quantized heads",
    )


def pipeline(a, config):
    x, names, items, target, user_ids, original = read_data(a.data)
    data = audit_data(x, original, target)
    write_json(a.output / "dataset_audit.json", data)
    log(
        "Data",
        data["observed"],
        "duplicates",
        data["duplicate_edges"],
        "mismatches",
        data["discrepancies"],
    )
    mapping = digest([user_ids, items.tolist(), names.tolist()])
    identity = dict(
        source=hashlib.sha256(ROOT.read_bytes()).hexdigest(),
        graph=fingerprint(x),
        mapping=mapping,
        rows=original,
        environment=a.report["environment"],
        parameters={
            k: v
            for k, v in config.items()
            if k not in ("mode", "keep_cache", "skip_confirmation", "no_resume", "pause_after")
        },
    )
    a.key = digest(identity)
    home = a.checkpoint_dir / a.key
    home.mkdir(parents=True, exist_ok=True)
    pointer = home / "active.json"
    generation = None
    if not a.no_resume and pointer.is_file():
        try:
            generation = read_json(pointer)
            if not is_hex(generation, 32) or read_json(home / generation / "run.json") != identity:
                generation = None
        except (ValueError, OSError):
            generation = None
    if generation is None:
        generation = uuid.uuid4().hex
        a.root = home / generation
        a.root.mkdir()
        write_json(a.root / "run.json", identity)
        write_json(pointer, generation)
    else:
        a.root = home / generation
    a.previous = []
    if not a.no_resume:
        restore_portable(a, identity)
        if not a.no_previous:
            a.previous = discover(a, identity, "v014", a.previous_dir or a.checkpoint_dir.parent / "v014")
    a.report.update(dataset=data, identity=identity, checkpoint_root=str(a.root), protocol=protocol(a))
    log("Checkpoints", a.root)
    flush_report(a)
    visible, truth = outer_split(x, a.validation_seed)
    models, info = fit_stage(a, visible, target, "primary", a.seed)
    locked = info["recipe"]
    a.report["locked_for_submission"] = locked
    maybe_pause(a, "primary", "primary_models")
    if a.mode != "submit":
        users = first_eligible(truth, target)
        evaluate(a, "validation", visible, truth, users, models, info, a.seed + 900, a.validation_seed)
    maybe_pause(a, "validation", "validation")
    del models, visible, truth
    clear(a)
    if a.mode != "validate":
        # Protect the submission before spending time on the second mask.
        full, full_info = fit_stage(a, x, target, "refit", a.seed + 20000, locked)
        if full_info["recipe"] != locked:
            raise ValueError("Locked recipe changed")
        # Private index-only receipt. If confirmation is interrupted, rebuild
        # and verify the CSV without paying again for full-catalog inference.
        receipt = a.root / "checked_top20.npz"
        meta = a.root / "submission_graph" / "committed.json"
        receipt_key = digest([a.key, locked, {h: v["sha256"] for h, v in full_info["fits"].items()}])
        ready = False
        if receipt.is_file() and meta.is_file():
            try:
                saved = load_arrays(receipt)
                ids = saved["ids"]
                commit = read_json(meta)
                if (
                    saved["key"].item() != receipt_key
                    or not np.array_equal(saved["users"], target)
                    or ids.shape != (len(target), 20)
                    or ids.dtype.kind not in "iu"
                    or ids.min() < 0
                    or ids.max() >= x.shape[1]
                    or commit["identity"]["x"] != fingerprint(x)
                    or saved["digest"].item() != hashlib.sha256(ids.tobytes()).hexdigest()
                ):
                    raise ValueError("Invalid submission receipt")
                check_queries(x, target, ids, None)
                q = {"ids": ids, "users": target}
                pred = {"selected": np.broadcast_to(-np.arange(20, dtype=np.float32), ids.shape)}
                record_stage(a, "submission_graph", dict(commit, restored=True))
                reuse_log(a, "V015", "submission_graph", "checked recommendations")
                ready = True
            except (KeyError, ValueError, OSError, IndexError, TypeError, EOFError, zipfile.BadZipFile):
                reuse_log(a, "V015", "submission_graph", "receipt", "recomputing")
        if not ready:
            q = view(a, "submission_graph", x, target, None, a.seed + 20900)
            pred = all_scores(a, q, full, locked)
            chosen = next(iter(full.values()))
            a.report["submission_shift"] = feature_audit(q, (chosen.mu.cpu(), chosen.scale.cpu()))
            a.report["submission_shift"]["normalizers_from"] = chosen.name
        a.report["active"] = dict(phase="submission checks")
        a.report["submission"] = write_submission(a, x, q, pred["selected"], names, items, target)
        if not ready and not a.report["submission"]["filled_rows"]:
            ix = np.argsort(-pred["selected"], axis=1, kind="stable")[:, :20]
            ids = np.take_along_axis(q["ids"], ix, axis=1)
            save_arrays(
                receipt,
                users=target,
                ids=ids,
                digest=np.asarray(hashlib.sha256(ids.tobytes()).hexdigest()),
                key=np.asarray(receipt_key),
            )
        a.report["last_completed"] = "submission"
        log("Submission validated", a.report["submission"])
        del q, pred, full
        package(a)
        clear(a)
        retire(a, ["submission_graph"])
    if a.mode != "submit" and not a.skip_confirmation:
        visible, truth = outer_split(x, a.confirmation_seed)
        models, info = fit_stage(a, visible, target, "confirm", a.seed + 10000)
        users = first_eligible(truth, target)
        evaluate(
            a, "confirmation", visible, truth, users, models, info, a.seed + 10900, a.confirmation_seed
        )
    else:
        a.report["confirmation"] = {
            "skipped": "submit mode" if a.mode == "submit" else "--skip-confirmation"
        }


@contextlib.contextmanager
def numerical_context(a):
    """Preserve the calling notebook's thread limits, RNG and precision."""
    old_threads = torch.get_num_threads()
    old_precision = torch.get_float32_matmul_precision()
    old_dtype = torch.get_default_dtype()
    devices = [torch.cuda.current_device()] if a.device == "cuda" else []
    try:
        with threadpool_limits(limits=a.threads), torch.random.fork_rng(devices=devices):
            torch.set_num_threads(a.threads)
            torch.set_default_dtype(torch.float32)
            torch.set_float32_matmul_precision("highest")
            seed_torch(a.seed, a.device)
            yield
    finally:
        torch.set_default_dtype(old_dtype)
        torch.set_float32_matmul_precision(old_precision)
        torch.set_num_threads(old_threads)


def main():
    a = choose_args()
    config = {
        k: v
        for k, v in vars(a).items()
        if k not in ("data", "output", "checkpoint_dir", "previous_dir", "restore_dir")
    }
    a.start = a.clock = time.monotonic()
    a.step, a.gpu_ready, a.review = 0, False, {}
    a.file_hashes = {}
    a.report = dict(
        version=VERSION,
        status="running",
        config=config,
        stages={},
        reuse=[],
        last_completed="setup",
        validation={},
        confirmation={},
    )
    try:
        if a.device == "auto":
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable. Enable the T4 or choose --device cpu."
                )
            a.gpu_ready = True
        env = dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            torch=str(torch.__version__),
            numba=numba.__version__,
            device=a.device,
            threads=a.threads,
            platform=platform.system(),
        )
        if a.gpu_ready:
            env.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        a.report["environment"] = env
        log("Environment", env)
        try:
            from recsys_live_monitor import LiveMonitor
        except ImportError:
            LiveMonitor = LocalMonitor
        a.monitor = LiveMonitor(
            output_dir=a.output,
            version=VERSION,
            run_id=os.environ.get("RECSYS_RUN_ID", a.output.parent.name),
            refresh_seconds=20,
            patience=None,
            min_delta=0.0,
        )
        try:
            with numerical_context(a):
                pipeline(a, config)
        finally:
            try:
                a.monitor.finalize()
            except Exception as exc:
                a.report["monitor_warning"] = type(exc).__name__
                log("Monitor finalization failed", type(exc).__name__)
        if a.mode != "validate" and not (a.output / "submission_v015.csv").is_file():
            raise RuntimeError("Submission missing after refit")
        a.report.pop("active", None)
        a.report["status"] = "complete"
        package(a)
        log("Complete", a.output)
    except PauseRequested as exc:
        a.report.pop("active", None)
        a.report["status"] = "paused"
        package(a)
        log("Paused at", str(exc), "Remove --pause-after to continue", a.root)
    except BaseException as exc:
        a.report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        # Keep stack locations, not arbitrary exceptions that may quote CSV data.
        tb = exc.__traceback__
        locations = []
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == str(ROOT):
                locations.append([tb.tb_frame.f_code.co_name, tb.tb_lineno])
            tb = tb.tb_next
        a.report["error"] = dict(
            type=type(exc).__name__,
            locations=locations,
            message="See notebook traceback or private run.log for the exception text.",
        )
        with contextlib.suppress(Exception):
            flush_report(a)
        with contextlib.suppress(Exception):
            package(a)
        raise


if __name__ == "__main__":
    main()
