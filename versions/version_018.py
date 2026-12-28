"""V018. Local residual relations and top-weighted comparisons.
Standalone, CPU or CUDA. No network calls. All prior checkpoints are optional.
Start from the Fusion control, add three-epoch parameter averaging, a
LambdaRank-style loss and a learned correction using signed partial
similarities among plausible candidates. Report each change separately.
Select against Fusion and verify at most one challenger on different users.
The V017, V016 and earlier release digests are pinned below.
Adapted methods and descriptions:
  Burges et al. Learning to Rank with Nonsmooth Cost Functions, NeurIPS 2006
  Burges. From RankNet to LambdaRank to LambdaMART, MSR-TR-2010-82
  Izmailov et al. Averaging Weights Leads to Wider Optima and Better
      Generalization, UAI 2018, https://arxiv.org/abs/1803.05407
  Gilmer et al. Neural Message Passing, https://arxiv.org/abs/1704.01212
Our loss uses a normalized subset of swaps. The averaging window, block
inverse features, message gate and verification protocol are local designs.
V015 lineage and method references from the user's source
https://github.com/aliekhtera/recSys_Proj/blob/6687937d46cbb7ebb3cbefee8dae804c15807182/versions/version_015.py
https://github.com/aliekhtera/recSys_Proj/blob/main/versions/version_014.py
The exact SHA256 values are recorded in V15_SOURCE and V14_SOURCE.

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
  Denoising and multinomial reconstruction https://arxiv.org/abs/1802.05814
  LightGCN https://arxiv.org/abs/2002.02126
  Alignment and uniformity for CF https://arxiv.org/abs/2206.12811
  Cross-domain similarity local scaling https://arxiv.org/abs/1710.04087
  Local adaptations are explained next to each implementation.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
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

VERSION = "V018"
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
RIVAL_FIELDS = (
    "anchor_pos",
    "residual_cosine",
    "forward_change",
    "direct_cosine",
    "anchor_score",
    "reverse_change",
)
# All cohort cutoffs and model families are frozen before reading any outer scores.
BASIS = ("slim", "history_ridge", "audience_ridge", "cosine", "peer_lift")
EXPERT_NAMES = ("adaptive_item", "adaptive_user", "denoise", "direct_au", "early_au", "csls")
SOURCE_NAMES = CHANNELS + BASIS + ("user_ease", "catalog", "local", "union") + EXPERT_NAMES
CLASSIC = ("stable", "stable_b", "stable_c")
FUSION = ("fusion", "fusion_b", "fusion_c")
SMOOTH = ("smooth", "smooth_b", "smooth_c")
LAMBDA = ("lambda", "lambda_b", "lambda_c")
RIVAL = ("rival", "rival_b", "rival_c")
RIVAL_CE = ("rival_ce", "rival_ce_b", "rival_ce_c")
LINK_HEADS = RIVAL + RIVAL_CE
PAIR_HEADS = LAMBDA + RIVAL
AVERAGED = SMOOTH + LAMBDA + LINK_HEADS
EXTENDED = FUSION + AVERAGED
HEADS = CLASSIC + EXTENDED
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


V15_FEATURES = OLD_FEATURES + PAIR_COLS + INFLUENCE_COLS
V15_D = len(V15_FEATURES)
assert V15_D == OLD_D + PAIR_DIM + INFLUENCE_DIM == 239
RIDGE_COLS = [
    "ar_item",
    "ar_item_rank",
    "ar_item_margin",
    "ar_user",
    "ar_user_rank",
    "ar_user_margin",
    "ar_leverage",
]
DAE_COLS = [
    "dae_logit",
    "dae_rank",
    "dae_margin",
    "dae_residual",
    "dae_decoder_norm",
    "dae_history_mean",
    "dae_history_sd",
    "dae_history_max",
    "dae_history_top3",
]
AU_COLS = [
    "au_cos",
    "au_rank",
    "au_margin",
    "au_early_cos",
    "au_early_rank",
    "au_early_margin",
    "au_csls",
    "au_csls_rank",
    "au_csls_margin",
    "au_hub",
    "au_change",
    "au_history_mean",
    "au_history_sd",
    "au_history_max",
    "au_history_top3",
]
FEATURES = V15_FEATURES + RIDGE_COLS + DAE_COLS + AU_COLS
D = len(FEATURES)
assert D == len(set(FEATURES)) == 270
LINK_WIDTH = 4 * 6
STORED = D + LINK_WIDTH
BLOCKS = {
    "pairs": slice(OLD_D, V15_D),
    "ridge": slice(V15_D, V15_D + len(RIDGE_COLS)),
    "dae": slice(V15_D + len(RIDGE_COLS), D - len(AU_COLS)),
    "au": slice(D - len(AU_COLS), D),
}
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
    "V015": 0.1605054317840978,
    "V017": 0.16113047572858333,
    "V014_Stable": 0.15957144958221509,
}
GIB = 2**30


def log(*args):
    print("[V018]", *args, flush=True)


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


# Accepted source digests are tied to the audited implementations.
V16_ORIGINAL_SOURCE = "681613d802f9a4c04e7edc9e5d8aa95a9cc412a5205401d6e2ece0e1f37cdf9e"
V16_MONITORED_SOURCE = "a7c86e95f2097e4f7643323a19b4343e5aab33fa806396b3ffac225230f4e7bd"
V16_SOURCES = (V16_MONITORED_SOURCE, V16_ORIGINAL_SOURCE)
V16_FUSION = ("fusion", "fusion_b", "fusion_c")
V16_HEADS = ("stable", "stable_b", "stable_c") + V16_FUSION
V17_SOURCE = "85ec3a7281aa8e31832a73257b553857603ee9d7d38d5b26cc2abca0903be7c5"
# Verify the old storage width against its own audited release. Only shared
# factors and control checkpoints are portable. Never transfer feature rows.
ORIGINAL_SOURCES = {"V017": (V17_SOURCE,), "V016": V16_SOURCES}
ORIGINAL_WIDTHS = {"V017": 294, "V016": 270}
V15_SOURCE = "7b522b0314de410216d72a2ce3481ae631ba9d452c540dc318926a76886db815"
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


def discover(a, identity, version, base, original=False):
    found = []
    try:
        for source in runs(base, version):
            try:
                meta = read_json(source / "run.json")
                key = digest(meta)
                if source.resolve() == a.root.resolve():
                    continue
                if original:
                    if meta["source"] not in ORIGINAL_SOURCES.get(version.upper(), ()):
                        continue
                    # Match the audited V017 and V016 fitting policy.
                    # Presentation and import flags do not fit models.
                    # A different confirmation mask must still match the exact
                    # graph and stage fingerprints below before any use.
                    fields = (
                        "device seed validation_seed passes threads epochs patience infer_batch "
                        "als_steps als_rank topics em_steps spectral_rank router_epochs pool_size"
                    ).split()
                    old = meta["parameters"]
                    params = {k: identity["parameters"][k] for k in fields}
                    for k in ("confirmation_seed", "no_previous", "full_archive"):
                        params[k] = old[k]
                    if (
                        type(params["confirmation_seed"]) is not int
                        or params["confirmation_seed"] < 0
                        or params["confirmation_seed"] == params["validation_seed"]
                        or type(params["no_previous"]) is not bool
                        or type(params["full_archive"]) is not bool
                    ):
                        continue
                    expected = dict(identity, source=meta["source"], parameters=params)
                    if meta != expected or key != digest(expected):
                        continue
                elif version == "v018":
                    if key != a.key or meta != identity:
                        continue
                else:
                    if meta["source"] != {"v014": V14_SOURCE, "v015": V15_SOURCE}[version]:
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
    reuse_log(
        a,
        version.upper() if original else version,
        "discovery",
        "compatible generations",
        str(len(found)),
    )
    return found


def find_original(a, identity):
    """Prefer V017, then V016, after checking both run and manifest identities."""
    for version in ORIGINAL_SOURCES:
        base = a.previous_dir or a.checkpoint_dir.parent / version.lower()
        for src, run in discover(a, identity, version.lower(), base, original=True):
            try:
                root = src.resolve()
                if root in a.original:
                    continue
                index = root / "portable.json"
                if not index.resolve().is_relative_to(root):
                    raise ValueError("External manifest")
                manifest = read_json(index)
                if manifest["run"] != run or not isinstance(manifest["files"], dict):
                    raise ValueError("Manifest mismatch")
                a.original[root] = run, manifest["files"], version
            except (KeyError, TypeError, ValueError, OSError, RuntimeError):
                reuse_log(a, version, "discovery", "portable.json", "missing or invalid")


def original_version(a, stage):
    return a.original[stage.parent][2]


def original_file(a, stage, filename):
    # Names come from the local allowlist, never from a deserialized entry.
    root = stage.parent
    _, files, version = a.original[root]
    expected = files.get(stage.name + "/" + filename)
    path = stage / filename
    if (
        not is_hex(expected, 64)
        or not path.is_file()
        or not path.resolve().is_relative_to(root)
        or file_sha(path) != expected
    ):
        raise ValueError(f"Missing or damaged {version} file")
    return path


def _v16_receipts(a, folder, key):
    """Graph keys include the exact visible graph, masks, seed, shape and ordered users.
    For refits the recipe can differ. Check each head's training budget separately.
    """
    for base, (run, _, version) in a.original.items():
        src = base / folder.name
        try:
            if not src.is_dir():
                continue
            old = read_json(original_file(a, src, "identity.json"))
            expected = dict(key, run=run)
            if "shape" in expected:
                expected["shape"] = [*key["shape"][:2], ORIGINAL_WIDTHS[version]]
            old_lock = None
            if key.get("locked") is not None:
                old_lock = old["locked"]
                if folder.name != "refit_models" or not isinstance(old_lock, dict):
                    raise ValueError(f"Expected a locked {version} refit")
                expected["locked"] = old_lock
            if old != expected or digest(old) != digest(expected):
                raise ValueError(f"Different {version} stage")
        except (KeyError, TypeError, ValueError, OSError, RuntimeError):
            reuse_log(a, version, folder.name, "stage", "unverified or different identity")
            continue
        yield src, run, old_lock


def original_stages(a, folder, key):
    for src, run, _ in _v16_receipts(a, folder, key):
        yield src, run


def original_heads(a, root, key, heads):
    # Only these six V017 and V016 control rankers use the same evidence, training rows and
    # loss. Never import the old selector, predictions or optimizer state.
    locked = key["locked"]
    for src, _, old_lock in _v16_receipts(a, root, key):
        version = original_version(a, src)
        records = {}
        for h in heads:
            if h not in V16_HEADS:
                continue
            marker = h + "_done.json"
            if (root / (h + "_last.pt")).is_file() or not (src / marker).is_file():
                continue
            try:
                r = read_json(original_file(a, src, marker))
                curve = r["curve"]
                if (
                    r["seed"] != model_seed(h, key["seed"])
                    or r["checkpoint"] != h + "_best.pt"
                    or not is_hex(r["sha256"], 64)
                    or not isinstance(curve, list)
                    or type(r["epoch"]) is not int
                    or not 1 <= r["epoch"] <= len(curve) <= a.epochs
                    or any(row["epoch"] != i for i, row in enumerate(curve, 1))
                ):
                    raise ValueError(f"Invalid {version} head receipt")
                target = None
                if locked is not None:
                    if (h not in old_lock["weights"] and h not in old_lock.get("challenger", {})) or not (
                        len(curve) == r["epoch"] == old_lock["epochs"][h] == locked["epochs"][h]
                    ):
                        raise ValueError(f"Different {version} refit epoch budget")
                    target = locked.get("update_targets", {}).get(h)
                    previous = old_lock.get("update_targets", {}).get(h)
                    if h in V16_FUSION:
                        if (
                            type(target) is not int
                            or type(previous) is not int
                            or target < 1
                            or previous != target
                        ):
                            raise ValueError(f"Different or missing {version} fusion update target")
                    elif previous is not None or target is not None:
                        raise ValueError("Unexpected update target for stable control")
                if h in V16_FUSION and (
                    r.get("data") != "standard passes"
                    or any(
                        type(row["updates"]) is not int
                        or row["updates"] < 1
                        or type(row["update_target"]) is not type(target)
                        or row["update_target"] != target
                        for row in curve
                    )
                ):
                    raise ValueError(f"Different {version} fusion training protocol")
                if h not in V16_FUSION and any(row.get("update_target") is not None for row in curve):
                    raise ValueError(f"Different {version} control training protocol")
                json_bytes(r)
                # original_file verifies the portable manifest. verify_head
                # checks the receipt digest and validates the saved tensors.
                original_file(a, src, h + "_best.pt")
                records[h] = r
            except (KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
                reuse_log(a, version, root.name, h, "unverified or incompatible head")
        if records:
            yield src, version, records


def original_experts(a, folder, filename, spec):
    """Rebind only a finished model after verifying its complete original spec.
    The caller still runs native trace and tensor checks before writing locally.
    """
    if not a.original:
        return
    key = read_json(folder / "identity.json")
    if key["run"] != a.key or key["stage"] != folder.name or key["x"] != spec["graph"]:
        raise ValueError("Current expert stage mismatch")
    for src, run in original_stages(a, folder, key):
        version = original_version(a, src)
        if not (src / filename).is_file():
            continue
        try:
            value = load_state(original_file(a, src, filename))
            old_spec = dict(spec, run=run)
            if filename == "denoise.pt":
                if set(value) != {"key", "state", "trace"} or value["key"] != old_spec:
                    raise ValueError("Original denoiser mismatch")
                value = dict(value, key=spec)
            elif filename == "direct.pt":
                if (
                    set(value) != {"spec", "trace", "final", "early", "hub"}
                    or value["spec"] != old_spec
                    or value["trace"]["spec"] != old_spec
                ):
                    raise ValueError("Original DirectAU mismatch")
                value = dict(value, spec=spec, trace=dict(value["trace"], spec=spec))
            else:
                raise ValueError("Unknown expert")
        except Exception as exc:
            reuse_log(a, version, folder.name, filename, "rejected " + type(exc).__name__)
            continue
        yield version, value


def portable_files(a):
    """Select compact training state by exact stage and file names.
    Recreate evaluation, predictions and all large feature arrays after transfer.
    """
    stages = ["validation_outer", "confirmation_outer", "submission_graph"]
    for prefix in ("primary", "confirm", "refit"):
        stages.extend([prefix + "_inner", prefix + "_models", prefix + "_check"])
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
            for part in (
                "catalog.pt",
                "catalog_latest.pt",
                "local_ridge.npz",
                "committed.json",
                "denoise.pt",
                "denoise_last.pt",
                "direct.pt",
            ):
                yield Path(tag) / part
            for sub in ("", "catalog_fit"):
                yield Path(tag) / sub / "fit_monitor.json"
                yield Path(tag) / sub / "als_latest.pt"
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
    for src, key in discover(a, identity, "v018", a.restore_dir):
        try:
            index = read_json(src / "portable.json")
            if index["run"] != key or not isinstance(index["files"], dict):
                raise ValueError("Bad manifest")
        except (ValueError, OSError, TypeError, KeyError):
            reuse_log(a, "V018", "restore", "portable.json", "missing or invalid")
            continue
        # This is a recovery path for one's own saved checkpoints. Never
        # overlay a partially trained local generation with another generation.
        if any(p.is_dir() for p in a.root.iterdir()):
            reuse_log(a, "V018", "restore", "local run", "local progress takes priority")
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
                reuse_log(a, "V018", rel.parts[0], rel.name, "skipped " + type(exc).__name__)
        reuse_log(a, "V018", "restore", "verified files", str(count))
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


def retire_nested(a, folder):
    """A committed router already contains everything needed for inference.
    Drop only its own intermediate fits. Preserve all previous-version roots.
    """
    if a.keep_cache or not (folder / "catalog.pt").is_file():
        return
    for part in ("als.pt", "projection.npz", "mixture.pt"):
        (folder / "catalog_fit" / part).unlink(missing_ok=True)


def old_fits(src, key, version):
    """On interrupted V015 runs accept only individually committed heads.
    Old curves are diagnostic only. Selection and optimizer state stay local.
    """
    path = src / "complete.json"
    if path.is_file():
        complete = read_json(path)
        if (
            complete["graph"] != key["graph"]
            or complete["seed"] != key["seed"]
            or (key["locked"] is not None and key["locked"] != complete["recipe"])
        ):
            raise ValueError("Old stage is inconsistent")
        return complete["fits"]
    fits = {}
    if version == "V015":
        for name in CLASSIC:
            with contextlib.suppress(ValueError, KeyError, TypeError, OSError):
                record = read_json(src / (name + "_done.json"))
                if (
                    is_hex(record["sha256"], 64)
                    and record["seed"] == model_seed(name, key["seed"])
                    and (key["locked"] is None or record["epoch"] == key["locked"]["epochs"][name])
                ):
                    fits[name] = record
    return fits


def expert_health(stage):
    """Lightweight diagnostics only. No route back to fitting or selection."""
    records = []
    for tag, v in stage.items():
        facts = v.get("experts", {})
        d = facts.get("denoise", [])
        g = facts.get("direct", {}).get("curve", [])
        if not (d or g):
            continue
        row = dict(stage=tag)
        warnings = []
        if d:
            row.update(
                denoise_start=d[0]["dropped_nll"],
                denoise_last=d[-1]["dropped_nll"],
                prior_last=d[-1]["prior_nll"],
                prior_minus_denoise=d[-1]["prior_nll"] - d[-1]["dropped_nll"],
                denoise_clip_peak=max(r["clip_rate"] for r in d),
            )
            if row["prior_minus_denoise"] <= 0:
                warnings.append("Denoising training NLL did not beat its popularity prior")
            if row["denoise_clip_peak"] >= 0.5:
                warnings.append("Denoising clipped at least half an epoch")
        if g:
            row.update(
                au_start=g[0]["loss"],
                au_last=g[-1]["loss"],
                alignment_start=g[0]["alignment"],
                alignment_last=g[-1]["alignment"],
                gradient_last=g[-1]["grad_norm"],
            )
            if g[-1]["grad_norm"] < 1e-7:
                warnings.append("Near-zero final DirectAU gradient")
            if g[-1]["loss"] >= g[0]["loss"]:
                warnings.append("DirectAU objective did not decrease from first to last step")
        row["review_flags"] = " | ".join(warnings)
        records.append(row)
    return records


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
    places = [(folder, "V018")]
    places.extend((src, original_version(a, src)) for src, _ in original_stages(a, folder, key))
    previous_digests = {}
    for source, run, version in a.previous:
        old = source / name
        try:
            identity = read_json(old / "identity.json")
            dim = V15_D if version == "V015" else OLD_D
            if identity != dict(key, run=run, shape=[*key["shape"][:2], dim]):
                reuse_log(a, version, name, "graph", "different stage, split or shape")
                continue
            manifest = source / "portable.json"
            if version == "V015" and manifest.is_file():
                values = read_json(manifest)
                if (
                    not isinstance(values, dict)
                    or values.get("run") != run
                    or not isinstance(values.get("files"), dict)
                ):
                    reuse_log(a, version, name, "manifest", "different or invalid run")
                    continue
                previous_digests[old] = values["files"]
            places.append((old, version))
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
                if version != VERSION and file in ("catalog.pt", "als.pt"):
                    if (folder / (Path(file).stem + "_latest.pt")).is_file():
                        continue
                if version in ORIGINAL_SOURCES:
                    path = original_file(a, src, file)
                if src in previous_digests:
                    expected = previous_digests[src].get(name + "/" + file)
                    if not is_hex(expected, 64) or file_sha(path) != expected:
                        raise ValueError("Factor digest mismatch")
                obj = load_state(path) if file.endswith(".pt") else load_arrays(path)
                checked_factors(x, a, file, obj, key["seed"])
                if version != VERSION:
                    if file.endswith(".pt"):
                        save_state(dest, obj)
                    else:
                        save_arrays(dest, **obj)
                del obj
            except Exception as exc:
                reuse_log(a, version, name, file, "rejected " + type(exc).__name__)
                if version == "V018":
                    path.replace(folder / (file + "." + uuid.uuid4().hex + ".bad"))
                continue
            count += 1
            reuse_log(a, version, name, file)
            break
    if count:
        maybe_pause(a, "reuse", name)


def choose_args():
    p = argparse.ArgumentParser(description="V018 binary implicit recommendation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("validate", "submit", "both"), default="both")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument(
        "--previous-dir",
        type=Path,
        help="Trusted V017, V016, V015 or V014 checkpoint base, key or generation",
    )
    p.add_argument("--restore-dir", type=Path, help="Trusted V018 checkpoint base, key or generation")
    p.add_argument("--no-previous", action="store_true", help="Disable earlier imports")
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
        ("confirmation-seed", 847271),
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
        a.checkpoint_dir = root / "recsys_checkpoints" / "v018"
    a.output.mkdir(exist_ok=True, parents=True)
    return a


def scoped_monitor(base, a):
    """Retain the runner's event stream and public API. Render one fit at a time."""
    notebook = base is not LocalMonitor

    class History(list):
        def append(self, row):
            # Both monitor implementations append before saving or refreshing.
            m = a.monitor
            phase, stage, head = m.scope
            row.update(
                phase=phase, stage=stage, head=head, epoch=m.epoch, fit_step=int(row["step"]) - m.origin
            )
            if row["event"] == "batch":
                row["window_updates"] = len(m.window)
            elif not row.get("comparable_train_val"):
                for key in ("ndcg_at_20", "recall_at_20"):
                    row["probe_" + key] = row.pop("train_" + key, None)
            if row["event"] == "validation":
                # Both monitors append a mutable row before saving it. Warm-up
                # metrics stay visible but cannot become retained checkpoints.
                allowed = m.epoch >= m.eligible
                row["eligible_for_stop"] = int(allowed)
                if not allowed:
                    row["is_best"] = False
                    m.best_value = None if notebook else -1.0
                    m.best_step, m.bad_steps = None, 0
            super().append(row)

    class Scoped(base):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.history = History()
            self.scope, self.epoch, self.fit = None, None, None
            self.first_validation, self.previous, self.eligible = True, None, 1
            self.first = self.origin = self.drawn = 0
            self.window = []
            self.last_refresh = 0.0
            self.display_handle = None
            self.can_draw = True

        def flush(self):
            if not self.window:
                return
            # One host synchronization per block. The last block may be short.
            loss = float(torch.stack(self.window).mean())
            n = len(self.window)
            elapsed = max(time.monotonic() - a.clock, 1e-6)
            self.log_batch(
                step=a.step,
                train_loss=loss,
                learning_rate=self.lr,
                # A delayed, partial flush may include evaluation time.
                batches_per_second=(n - 1) / elapsed if n == 40 else None,
                gpu_memory_mb=torch.cuda.memory_allocated() / 2**20 if a.device == "cuda" else None,
            )
            self.window.clear()

        def log_validation(self, *args, **kw):
            self.flush()
            if self.first_validation:
                # The latest validation head owns the monitor's best fields.
                # Selection and patience still use the fit's checkpoint history.
                self.best_value = (
                    self.previous if self.previous is not None else (None if notebook else -1.0)
                )
                self.best_step = None
                self.bad_steps = 0
                self.first_validation = False
            return super().log_validation(*args, **kw)

        def refresh(self):
            self.last_refresh = time.time()
            if not self.can_draw or self.drawn == len(self.history):
                return
            try:
                draw_fit(a, self.history[self.first :])
                self.drawn = len(self.history)
            except Exception as exc:
                self.can_draw = False
                log("Live plot unavailable", type(exc).__name__)

        def finalize(self):
            self.flush()
            if notebook:
                return super().finalize()
            # The fallback's default chart connects unrelated validation heads.
            self.refresh()
            if self.history:
                pd.DataFrame(self.history).to_csv(self.out / "training_history.csv", index=False)
                info = dict(
                    version=VERSION,
                    best_step=self.best_step,
                    best_value=self.best_value,
                    history_rows=len(self.history),
                )
                write_json(self.out / "metrics.json", dict(info, history=self.history))
                write_json(self.out / "monitor_summary.json", info)
                return info

    return Scoped


def monitor_begin(a, name, previous=None, eligible=1):
    m = a.monitor
    m.flush()
    m.scope = None
    m.fit, m.previous, m.first_validation, m.eligible = name, previous, True, eligible


def monitor_end(a):
    m = a.monitor
    m.flush()
    m.refresh()
    m.fit = None


def batch_event(a, loss, lr):
    m = a.monitor
    active = a.report["active"]
    phase = active["phase"]
    scope = (phase, active["stage"], m.fit or active.get("head") or phase)
    epoch = int(active["epoch"])
    if scope != m.scope or m.epoch != epoch:
        m.flush()
        if scope != m.scope:
            m.scope, m.origin, m.first = scope, a.step, len(m.history)
            m.last_refresh = 0.0
        m.epoch = epoch
    a.step += 1
    if not m.window:
        a.clock = time.monotonic()
    m.lr = float(lr)
    m.window.append(loss.detach())
    if len(m.window) >= 40:
        m.flush()


def draw_fit(a, rows):
    """Use only this fit's window means and its own inner validation users."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    if not rows:
        return
    last = rows[-1]
    batches = [r for r in rows if r["event"] == "batch"]
    validation = [r for r in rows if r["event"] == "validation"]
    panels = [
        (batches, "fit_step", "train_loss", "Training loss · up to 40 updates per mean", "#285F98"),
        (batches, "fit_step", "learning_rate", "Learning rate", "#426478"),
    ]
    if validation:
        panels.extend(
            [
                (validation, "epoch", "val_loss", "Inner validation loss", "#7857A4"),
                (validation, "epoch", "val_ndcg_at_20", "Inner NDCG@20", "#007A71"),
            ]
        )
    n = len(panels) // 2
    fig = Figure(figsize=(11.5, 2.65 * n + 0.6), dpi=105, facecolor="white", layout="none")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(n, 2, squeeze=False)
    fig.subplots_adjust(
        left=0.085, right=0.98, bottom=0.16 / n, top=1 - 0.25 / n, hspace=0.66, wspace=0.25
    )
    title = (
        f"{last['stage']}   /   {last['head']}      ·      Epoch {last['epoch']}"
        f"      ·      {last['fit_step']:,} updates in this fit"
    )
    fig.suptitle(title, y=1 - 0.035 / n, fontsize=13, fontweight="bold", color="#172D43")
    for ax, (events, x, y, label, color) in zip(axes.flat, panels, strict=True):
        points = [r for r in events if r.get(y) is not None]
        ax.set_facecolor("#F5F8FA")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelsize=8, colors="#536A7C")
        ax.grid(axis="y", color="#DAE4EA", linewidth=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.set_xlabel("Epoch" if x == "epoch" else "Update in this fit", fontsize=8, color="#536A7C")
        ax.set_title(label, loc="left", color=color, fontsize=10, fontweight="bold")
        if points:
            ax.plot(
                [r[x] for r in points],
                [r[y] for r in points],
                marker=".",
                linewidth=1.45,
                markersize=5,
                color=color,
            )
            ax.set_title(f"{points[-1][y]:.6g}", loc="right", color=color, fontsize=10)
    path = a.output / "plots" / "live_dashboard.png"
    path.parent.mkdir(exist_ok=True, parents=True)
    canvas.print_png(str(path))
    fig.clear()
    if not isinstance(a.monitor, LocalMonitor):
        from IPython.display import Image, display

        img = Image(filename=str(path))
        if a.monitor.display_handle is None:
            a.monitor.display_handle = display(img, display_id=True)
        else:
            a.monitor.display_handle.update(img)


# Read-only fit diagnostics. The prediction collectors never see relevance.
# Their data is never consumed by training, stopping or blend selection.
def fit_warning(a, stage, reason):
    warnings = a.report.setdefault("fit_report_warnings", [])
    message = str(stage) + " / " + str(reason)
    if message not in warnings:
        warnings.append(message)
        log("Fit diagnostics", message)


def fit_store(a, folder):
    tag = folder.relative_to(a.root).as_posix()
    book = a.report.setdefault("fit_traces", {})
    if tag not in book:
        book[tag] = {}
        path = folder / "fit_monitor.json"
        if path.is_file():
            try:
                saved = read_json(path)
                if (
                    saved.get("run") != a.key
                    or saved.get("stage") != tag
                    or not isinstance(saved.get("models"), dict)
                ):
                    raise ValueError("Wrong trace identity")
                json_bytes(saved["models"])
                book[tag] = saved["models"]
            except Exception as exc:
                fit_warning(a, tag, "unreadable prior trace " + type(exc).__name__)
    return book[tag]


def save_fit_store(a, folder):
    tag = folder.relative_to(a.root).as_posix()
    try:
        folder.mkdir(exist_ok=True)
        write_json(folder / "fit_monitor.json", dict(run=a.key, stage=tag, models=fit_store(a, folder)))
    except (ValueError, OSError, TypeError) as exc:
        fit_warning(a, tag, "trace cache unavailable " + type(exc).__name__)


def load_completed_traces(a):
    if not hasattr(a, "root"):
        return
    for tag in list(a.report.get("stages", {})):
        for folder in (a.root / tag, a.root / tag / "catalog_fit"):
            if (folder / "fit_monitor.json").is_file():
                fit_store(a, folder)


class FitProbe:
    """Bounded fixed user sample. Store only ephemeral top-20 indices until the view commits."""

    def __init__(self, x, users, indices, seed, width):
        self.x = x
        active = indices[np.diff(x.indptr)[users[indices]] > 0]
        size = min(width, len(active))
        self.indices = np.sort(
            np.random.default_rng(seed + 709381).choice(active, size=size, replace=False)
        )
        self.users = users[self.indices]
        self.cold = np.asarray(x.getnnz(axis=0) == 0)
        self.top = {}
        self.snapshots = {}

    @torch.no_grad()
    def collect(self, model, step, scorer):
        if not len(self.users):
            return
        values = []
        for sl in chunks(len(self.users), 32):
            us = self.users[sl]
            raw = scorer(us)
            mask = (self.x[us].toarray() != 0) | self.cold[None, :]
            if tuple(raw.shape) != mask.shape:
                raise ValueError("Invalid fit probe shape")
            scores = raw.masked_fill(torch.as_tensor(mask, device=raw.device), -torch.inf)
            top = scores.topk(20, dim=1)
            if not torch.isfinite(top.values).all():
                raise ArithmeticError("Invalid fit probe values")
            values.append(top.indices.cpu().numpy().astype(np.int32))
        self.top[(model, step)] = np.concatenate(values, axis=0)

    @torch.no_grad()
    def batch(self, a, start, end, base, mask, cat, ch, lh, expert_heads):
        left, right = np.searchsorted(self.indices, [start, end])
        if left == right:
            return
        ids = torch.as_tensor(self.indices[left:right] - start, device=mask.device)

        def put(model, step, t):
            dest = self.top.setdefault((model, step), np.full((len(self.indices), 20), -1, np.int32))
            dest[left:right] = t[:, :20].cpu().numpy()

        for step, net in self.snapshots.items():
            if step != a.router_epochs:
                tiles = [t if t.shape[0] == 1 else t.index_select(0, ids) for t in base]
                scores = score_every_item(net, tiles, mask.index_select(0, ids))
                put("catalog", step, scores.topk(20, dim=1).indices)
        put("catalog", a.router_epochs, cat.index_select(0, ids))
        # Closed-form scores and the final coordinate-descent solution.
        for label, t in zip(CHANNELS + BASIS, ch + lh, strict=True):
            if label in ("ease", "cascade", "slim", "history_ridge", "audience_ridge"):
                key = "projection" if label == "cascade" else label
                put(key, 0, t.index_select(0, ids))
        for label, t in zip(EXPERT_NAMES, expert_heads, strict=True):
            if label == "adaptive_item":
                put("adaptive_ridge", 0, t.index_select(0, ids))

    def finish(self, a, folder, y):
        if not len(self.users):
            return
        counts = np.diff(y.indptr)[self.users]
        h = np.diff(self.x.indptr)[self.users]
        if (counts < 1).any():
            raise ValueError("Probe row without held targets")
        models = fit_store(a, folder)
        for (name, recorded_step), top in self.top.items():
            step = recorded_step
            if (top < 0).any():
                fit_warning(a, folder.name, "some blocks were reused, incomplete ranking probes omitted")
                continue
            series = models.get(name, {})
            if not step:
                step = max(map(int, series), default=1)
            row = series.get(str(step))
            if row is None:
                continue
            check_queries(self.x, self.users, top, None)
            scores = diag_values(edge_labels(y, self.users, top), counts)
            row.update(
                probe_users=len(counts),
                probe_ndcg20=float(scores["ndcg20"].mean()),
                probe_recall20=float(scores["recall20"].mean()),
                probe_hit_rate=float((scores["hits"] > 0).mean()),
            )
            for tag, group in (("1_5", h <= 5), ("6_20", (h >= 6) & (h <= 20)), ("21_plus", h > 20)):
                if group.any():
                    row["probe_ndcg_" + tag] = float(scores["ndcg20"][group].mean())
                    row["probe_users_" + tag] = int(group.sum())
        save_fit_store(a, folder)


def fit_event(a, folder, model, step, metrics, scorer=None, restored=False):
    """Scalar diagnostics. Missing measurements stay missing. Never modify a model."""
    try:
        step = int(step)
        series = fit_store(a, folder).setdefault(model, {})
        row = series.setdefault(str(step), {})
        scalars = {
            k: v
            for k, v in metrics.items()
            if k not in ("step", "epoch")
            and isinstance(v, (int, float, np.generic))
            and math.isfinite(float(v))
        }
        # Retain earlier diagnostics when replaying a sparse checkpoint trace.
        row.update(scalars)
        row["restored"] = bool(restored)
        probe = getattr(a, "fit_probe", None)
        if scorer is not None and probe is not None and folder == a.fit_folder:
            probe.collect(model, step, scorer)
        if not restored:
            save_fit_store(a, folder)
    except Exception as exc:
        fit_warning(a, folder.name + "/" + model, "measurement unavailable " + type(exc).__name__)


def router_snapshots(a, folder, net, states, info, restored):
    """Replay tiny CatalogNet snapshots on exactly the same graph-local feature rows."""
    try:
        for ep, loss in enumerate(info.get("sampled_loss", []), 1):
            detail = info.get("fit_curve", [])
            stats = detail[ep - 1] if ep <= len(detail) else {}
            fit_event(a, folder, "catalog", ep, dict(stats, train_loss=loss), restored=restored)
        if a.fit_probe is not None:
            for step, state in states.items():
                if int(step) == a.router_epochs:
                    continue
                clone = copy.deepcopy(net).eval().requires_grad_(False)
                finite_state(clone, state)
                a.fit_probe.snapshots[int(step)] = clone
    except Exception as exc:
        fit_warning(a, folder.name, "router replay unavailable " + type(exc).__name__)


def denoise_event(a, folder, model, row, score, restored):
    training = model.training
    try:
        model.eval()
        fit_event(
            a,
            folder,
            "denoise",
            row["epoch"],
            dict(row, train_loss=row["dropped_nll"]),
            scorer=model.score if score else None,
            restored=restored,
        )
    finally:
        model.train(training)


def direct_event(a, folder, row, scorer=None, restored=False):
    fit_event(
        a,
        folder,
        "direct_au",
        row["step"],
        dict(row, train_loss=row["loss"]),
        scorer=scorer,
        restored=restored,
    )


def replay_direct(a, folder, cached, steps, early):
    for r in cached[1]["curve"]:
        scorer = {steps: cached[0].score, early: cached[0].early}.get(r["step"])
        direct_event(a, folder, r, scorer, True)
    return cached


def analytic_event(a, folder, model, measure, *args, restored=False):
    try:
        values = measure(*args)
        fit_event(a, folder, model, 1, values, restored=restored)
    except Exception as exc:
        fit_warning(a, folder.name + "/" + model, "solver measurement unavailable " + type(exc).__name__)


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


def stress_split(x, target, seed):
    """Alternate assumption only. Mask 12% independently on target rows.
    A uniformly chosen edge stays visible if the draw would empty a row.
    Singletons contribute context and never produce cold stress queries.
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros(x.nnz, bool)
    for uid in target:
        lo, hi = x.indptr[uid : uid + 2]
        if hi - lo >= 2:
            held = rng.random(hi - lo) < 0.12
            if held.all():
                held[rng.integers(hi - lo)] = False
            mask[lo:hi] = held
    visible, hidden = partition(x, mask)
    if not hidden.nnz or np.any((np.diff(hidden.indptr) > 0) & (np.diff(visible.indptr) == 0)):
        raise ValueError("Invalid context-preserving stress split")
    return visible, hidden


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


def _factor_scorer(left, right):
    # Raw scores only. The monitor owns its independent row selection and mask.
    def score(us):
        idx = torch.as_tensor(us, device=left.device, dtype=torch.long)
        return left.index_select(0, idx) @ right.T

    return score


def _factor_event(a, folder, name, row, scorer=None, restored=False):
    fields = {k: v for k, v in row.items() if k != "step"}
    fit_event(a, folder, name, row["step"], fields, scorer=scorer, restored=restored)


def _factor_rows(trace, name, limit):
    """Normalize old and new samples to the number of completed updates.

    Earlier topic traces were logged before the indexed M step. Their first
    value is initialization, so it cannot stand in for a trained checkpoint.
    No values are interpolated. Old ALS files may have no recorded trajectory.
    """
    rows = []
    for sample in trace:
        row = dict(sample)
        if name == "topics" and "train_loss" not in row:
            before = int(row["step"])
            if before == 1:
                continue
            row.update(step=before - 1, legacy_before_step=before, train_loss=row["observed_nll"])
        step = row["step"]
        if not 1 <= step <= limit or (rows and step <= rows[-1]["step"]):
            raise ValueError("Inconsistent factor trace steps")
        if not math.isfinite(row["train_loss"]):
            raise ValueError("Nonfinite factor trace")
        rows.append(row)
    return rows


def _nested_factor_events(a, folder, info):
    # A cached router can outlive its nested factors. Replay only the metrics
    # that were actually recorded, without scoring earlier steps with final weights.
    for name, key, steps in (("als", "als", a.als_steps), ("topics", "mixture", a.em_steps)):
        prior = info.get(key, [])
        if name == "topics" and any("train_loss" not in r for r in prior):
            info["mixture_pre_update"] = prior
        rows = _factor_rows(prior, name, steps)
        info[key] = rows
        for row in rows:
            _factor_event(a, folder / "catalog_fit", name, row, restored=True)


@njit(nogil=True)
def _als_observed_sums(ptr, col, users, items):
    # Double precision sums over observed pairs only. No dense prediction matrix.
    seen_sq, err_sq = 0.0, 0.0
    for u in range(len(ptr) - 1):
        for p in range(ptr[u], ptr[u + 1]):
            i = col[p]
            s = 0.0
            for j in range(users.shape[1]):
                s += users[u, j] * items[i, j]
            seen_sq += s * s
            err_sq += (1.0 - s) ** 2
    return seen_sq, err_sq


def _als_metrics(x, u, v):
    """Exact implicit ALS training objective per observed edge.

    All-pair squared predictions equal tr((U' U)(V' V)). Remove observed
    squares, substitute confidence 33 times their residuals, then add the
    ridge term with the same lambda used by both normal equations.
    """
    users, items = u.double(), v.double()
    gu, gi = users.T @ users, items.T @ items
    all_sq = float((gu * gi).sum())
    norm_sq = float(gu.trace() + gi.trace())
    seen_sq, err_sq = _als_observed_sums(x.indptr, x.indices, users.numpy(), items.numpy())
    n = x.nnz
    missing = max(0.0, all_sq - seen_sq) / n
    observed = 33.0 * err_sq / n
    ridge = 12.0 * norm_sq / n
    return dict(
        train_loss=missing + observed + ridge,
        unobserved_loss=missing,
        observed_loss=observed,
        regularization_loss=ridge,
        observed_rmse=math.sqrt(err_sq / n),
        factor_norm=math.sqrt(norm_sq / (len(u) + len(v))),
    )


def _topic_probs(theta, phi, users, items):
    denom = torch.empty(len(users), device=theta.device, dtype=theta.dtype)
    for b in range(0, len(users), 65536):
        sl = slice(b, b + 65536)
        denom[sl] = (theta[users[sl]] * phi[items[sl]]).sum(1)
    return denom.clamp_min_(1e-15)


def _topic_metrics(theta, denom):
    # Report the visible-data NLL AFTER each update, without its smoothing
    # terms. The number of effective topics is exp(H(mean user mixture)).
    nll, ent, effective = (
        torch.stack(
            (
                -denom.log().mean(),
                entropy(theta).mean(),
                entropy(theta.mean(0, keepdim=True)).exp()[0],
            )
        )
        .cpu()
        .tolist()
    )
    return dict(train_loss=nll, observed_nll=nll, mean_user_entropy=ent, effective_topics=effective)


@torch.no_grad()
def als(x, d, steps, path, seed, a):
    """CPU implicit least squares. Confidence is 1+32 for positives."""
    device = torch.device("cpu")
    best = path / "als.pt"
    if best.exists():
        r = load_state(best, device)
        u, v = r["u"], r["v"]
        trace = _factor_rows(r.get("trace", []), "als", steps)
        if not trace or trace[-1]["step"] != steps:
            trace.append(dict(step=steps, **_als_metrics(x, u, v)))
        for row in trace:
            scorer = _factor_scorer(u, v) if row["step"] == steps else None
            _factor_event(a, path, "als", row, scorer, restored=True)
        return u, v, trace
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
    key = dict(run=a.key, graph=fingerprint(x), seed=int(seed), rank=d, steps=steps)
    start, trace = 0, []
    if progress.is_file():
        try:
            state = load_state(progress, device)
            step, prev = state["step"], state["v"]
            if (
                state["key"] != key
                or not 0 < step < steps
                or prev.shape != v.shape
                or prev.dtype != v.dtype
                or not torch.isfinite(prev).all()
            ):
                raise ValueError("Invalid ALS checkpoint")
            rows = _factor_rows(state["trace"], "als", step)
            if len(rows) != step:
                raise ValueError("Incomplete ALS progress trace")
        except Exception as exc:
            log(path.name, "restarting CPU ALS after rejected progress", type(exc).__name__)
        else:
            start, v, trace = step, prev, rows
            log(path.name, "resuming CPU ALS after step", start)
            for row in trace:
                _factor_event(a, path, "als", row, restored=True)
    for step in range(start + 1, steps + 1):
        u = solve(v, up, x.shape[0])
        v = solve(u, vp, x.shape[1])
        row = dict(step=step, **_als_metrics(x, u, v))
        trace.append(row)
        _factor_event(a, path, "als", row, _factor_scorer(u, v))
        if step == 1 or step % 4 == 0 or step == steps:
            log(path.name, "CPU ALS", step, "/", steps)
            if step < steps:
                # The next sweep recomputes u from v.
                save_state(progress, dict(key=key, step=step, v=v, trace=trace))
                make_inventory(a)
    if not (torch.isfinite(u).all() and torch.isfinite(v).all()):
        raise ArithmeticError("ALS failed")
    save_state(best, dict(u=u.cpu(), v=v.cpu(), trace=trace))
    progress.unlink(missing_ok=True)
    return u, v, trace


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
        theta, phi, item = r["theta"], r["phi"], r["item"]
        trace = _factor_rows(r["trace"], "topics", a.em_steps)
        if not trace or trace[-1]["step"] != a.em_steps:
            # Old samples are pre-update. Recover only the missing terminal
            # value from the stored final factors and this visible graph.
            row_ids = np.repeat(np.arange(x.shape[0], dtype=np.int64), np.diff(x.indptr))
            users = torch.as_tensor(row_ids, device=a.device)
            items = torch.as_tensor(x.indices, device=a.device, dtype=torch.long)
            denom = _topic_probs(theta, phi, users, items)
            trace.append(dict(step=a.em_steps, **_topic_metrics(theta, denom)))
        for row in trace:
            scorer = _factor_scorer(theta, phi) if row["step"] == a.em_steps else None
            _factor_event(a, path, "topics", row, scorer, restored=True)
        return theta, phi, item, trace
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
    denom = _topic_probs(theta, phi, u, i)
    for step in range(1, a.em_steps + 1):
        w = torch.sparse_coo_tensor(
            sx.indices(), denom.reciprocal(), (n, m), device=dev, is_coalesced=True
        )
        users = theta * torch.sparse.mm(w, phi)
        counts = phi * torch.sparse.mm(w.transpose(0, 1).coalesce(), theta)
        mass = counts.sum(0, keepdim=True) / x.nnz
        theta = normalize_rows(users + 0.45 * mass + 0.05 / k)
        phi = F.normalize(counts + 6.0 * base, p=1, dim=0)
        # Reuse this post-update likelihood as the next E-step denominator.
        denom = _topic_probs(theta, phi, u, i)
        row = dict(step=step, **_topic_metrics(theta, denom))
        trace.append(row)
        _factor_event(a, path, "topics", row, _factor_scorer(theta, phi))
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
        u, v, self.als_trace = als(x, a.als_rank, a.als_steps, folder, seed, a)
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
        fit_event(a, folder, "ease", 1, _ridge_fit_metrics(den, 65.0, x.nnz))
        self.den = self.ft(den)
        self.diag = self.ft(inv.diagonal().numpy().copy())
        self.h = inv.index_select(0, torch.as_tensor(users, dtype=torch.long, device="cpu")).to(a.device)
        del inv
        log(folder.name, "residual projection, rank", a.spectral_rank)
        projected = (folder / "projection.npz").is_file()
        left, right = residual_projection(self.xt, weights, a, folder, seed + 17)
        analytic_event(
            a,
            folder,
            "projection",
            _projection_fit_metrics,
            self.xt,
            weights,
            left,
            right,
            restored=projected,
        )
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
        _nested_factor_events(a, folder, ck["info"])
        net.load_state_dict(ck["state"])
        router_snapshots(a, folder, net, ck.get("curve_states", {}), ck["info"], True)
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
        als=bank.als_trace,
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
    states = {}
    info["fit_curve"] = []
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
            states = ck.get("curve_states", {})
            info["fit_curve"] = ck.get("fit_curve", [{} for _ in ck["loss"]])
            reuse_log(a, "V018", folder.name, "catalog epoch " + str(first))
        except Exception as exc:
            reuse_log(a, "V018", folder.name, "router optimizer", "restart " + type(exc).__name__)
            mid.replace(folder / ("catalog_" + uuid.uuid4().hex + ".bad"))
            first = 0
            info["sampled_loss"] = []
            states = {}
            info["fit_curve"] = []
            seed_torch(seed + 20, a.device)
            net = CatalogNet(stats.mean(0), stats.std(0, unbiased=False).clamp_min(0.04)).to(a.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    for ep in range(first, a.router_epochs):
        a.report["active"] = dict(phase="catalog", stage=folder.name, epoch=ep + 1)
        seed_torch(seed + 2000 + ep, a.device)
        order = torch.randperm(len(rows), device=a.device)
        total = torch.zeros((), device=a.device)
        norms = []
        for ix in order.split(8192):
            block = rows.index_select(0, ix)
            logits = net(block[:, :-3]) + block[:, -2]
            loss = F.binary_cross_entropy_with_logits(
                logits, block[:, -3], weight=block[:, -1], reduction="sum"
            ) / len(ix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(
                nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True).detach()
            )
            opt.step()
            total += loss.detach() * len(ix)
            batch_event(a, loss, 0.003)
        info["sampled_loss"].append(float(total) / len(rows))
        gn = torch.stack(norms).float()
        states[ep + 1] = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        stats_row = dict(
            updates=len(norms),
            grad_mean=float(gn.mean()),
            grad_max=float(gn.max()),
            clip_rate=float((gn > 2).float().mean()),
            lr=0.003,
        )
        info["fit_curve"].append(stats_row)
        fit_event(a, folder, "catalog", ep + 1, dict(stats_row, train_loss=info["sampled_loss"][-1]))
        if ep + 1 < a.router_epochs:
            save_state(
                mid,
                dict(
                    state=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=ep + 1,
                    loss=info["sampled_loss"],
                    fit_curve=info["fit_curve"],
                    curve_states=states,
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
    save_state(path, {"state": net.state_dict(), "info": info, "curve_states": states})
    router_snapshots(a, folder, net, states, info, False)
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
def _rival_index(ip, iu, user, candidates, positions, first):
    """Index the visible audience of each nominated rival, including fresh peers."""
    first.fill(-1)
    slot = np.full(len(candidates), -1, np.int32)
    size = 0
    for t in range(len(positions)):
        k = positions[t]
        if slot[k] >= 0:
            raise ValueError("Duplicate rival position")
        slot[k] = t
        j = candidates[k]
        size += ip[j + 1] - ip[j]
    prev = np.empty(size, np.int32)
    owner = np.empty(size, np.int32)
    n = 0
    for t in range(len(positions)):
        j = candidates[positions[t]]
        for p in range(ip[j], ip[j + 1]):
            v = iu[p]
            if v == user:
                continue
            prev[n] = first[v]
            owner[n] = t
            first[v] = n
            n += 1
    return slot, prev, owner


@njit(nogil=True)
def _rival_reduce(positions, overlap, rhs, anchor_beta, prior, residual, score, out):
    """Signed links after conditioning on the same visible profile as the legacy fit.

    For audience x_i, k_i = X'W x_i and beta_i = G^-1 k_i. With W, X
    and penalties fixed, the Schur complement of G has off-diagonal
    c_ij = x_i'W x_j - k_i' beta_j and diagonal d_j = prior_j - k_j' beta_j.
    Adding j to X with query value 1 changes the fitted response for i by
    (1 - score_j) c_ij / d_j. Neither candidate is added to the actual graph.
    The first field is a zero-based union position. Use field 1 as the mask.
    """
    a = len(positions)
    projection = np.empty(a, np.float64)
    best = np.empty(4, np.int32)
    rho = np.empty(a, np.float64)
    for i in range(len(score)):
        projection.fill(0.0)
        for p in range(rhs.shape[1]):
            z = rhs[i, p]
            if z != 0.0:
                for t in range(a):
                    projection[t] += z * anchor_beta[p, t]
        # Positive diagonal ridge implies d_i is at least its own penalty.
        if not (3.0 + 0.08 * ((prior[i] - 3.0) / 1.08) - 1e-6 <= residual[i]):
            raise ArithmeticError("Conditional rival diagonal below penalty")
        used = 0
        for t in range(a):
            j = positions[t]
            if j == i:
                # The independent audience index must recover the full diagonal.
                check = 3.0 + 1.08 * overlap[i, t] - projection[t]
                if not abs(check - residual[i]) < 1e-6:
                    raise ArithmeticError("Rival projection and local regression disagree")
                continue
            cov = overlap[i, t] - projection[t]
            r = cov / math.sqrt(residual[i] * residual[j])
            mag = abs(r)
            if not mag <= 1.000001:
                raise ArithmeticError("Invalid residual cosine")
            # Avoid half-precision underflow. Equal strengths keep catalog order.
            if mag < 1e-6:
                continue
            rho[t] = r
            p = used
            while p and mag > abs(rho[best[p - 1]]):
                if p < 4:
                    best[p] = best[p - 1]
                p -= 1
            if p < 4:
                best[p] = t
                used = min(4, used + 1)
        for p in range(used):
            t = best[p]
            j = positions[t]
            cov = overlap[i, t] - projection[t]
            out[i, p, 0] = j
            out[i, p, 1] = rho[t]
            out[i, p, 2] = (1.0 - score[j]) * cov / residual[j]
            out[i, p, 3] = overlap[i, t] / math.sqrt(prior[i] * prior[j])
            out[i, p, 4] = score[j]
            out[i, p, 5] = (1.0 - score[i]) * cov / residual[i]


def _rival_refit_error(x, xt, users, candidates, links):
    """Spot-check a stored link with two independent, explicitly augmented fits.

    Skip capped histories to avoid depending on tie order in Numba's screening.
    This diagnostic never reads a held label or feeds back to model fitting.
    """
    for b, u in enumerate(users):
        h = x.indices[x.indptr[u] : x.indptr[u + 1]]
        h = h[xt.indptr[h + 1] - xt.indptr[h] > 1]
        if len(h) > 48 or len(h) == 0:
            continue
        valid = np.flatnonzero(links[b, :, 0, 1])
        if not len(valid):
            continue
        i = valid[0]
        token = links[b, i, 0]
        j = int(token[0])
        z = xt[np.r_[h, candidates[b, j], candidates[b, i]]].astype(np.float64)
        w = np.sqrt(32.0 / (12.0 + np.diff(x.indptr)))
        w[u] = 0.0
        g = (z.multiply(w[None, :]) @ z.T).toarray()
        d = np.diag_indices_from(g)
        g[d] += 3.0 + 0.08 * g[d]
        beta = np.linalg.solve(g[:-2, :-2], g[:-2, -2:])
        sj, si = beta.sum(axis=0)
        sub = g[-2:, -2:] - g[-2:, :-2] @ beta
        forward = np.linalg.solve(g[:-1, :-1], g[:-1, -1]).sum() - si
        ix = np.r_[np.arange(len(h)), len(h) + 1]
        reverse = np.linalg.solve(g[np.ix_(ix, ix)], g[ix, -2]).sum() - sj
        expected = np.array(
            [
                sub[0, 1] / np.sqrt(sub[0, 0] * sub[1, 1]),
                forward,
                g[-2, -1] / np.sqrt(g[-2, -2] * g[-1, -1]),
                sj,
                reverse,
            ]
        )
        if not np.allclose(expected, token[1:], rtol=1e-5, atol=2e-6):
            raise ArithmeticError("Conditional links failed explicit refit check")
        return float(np.max(np.abs(expected - token[1:])))
    return None


@njit(nogil=True)
def _conditional13(up, ui, ip, iu, users, candidates, rival_pos):
    """Fit all candidate responses against the same query-specific design.

    X[v,j] indicates a peer v who consumed history item j. The query user
    never enters X. For a candidate's binary audience y, the prediction is
    1' beta, where beta = (X'WX + D)^-1 X'Wy. The two deletion diagnostics
    hold the selected history, weights and penalty fixed. No refits needed.
    """
    batch, width = candidates.shape
    out = np.zeros((batch, width, LOCAL13_DIM), np.float32)
    extra = np.zeros((batch, width, PAIR_DIM), np.float32)
    rivals = np.zeros((batch, width, 4, 6), np.float32)
    rival_first = np.empty(len(up) - 1, np.int32)
    a = rival_pos.shape[1]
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
        slot, prev, owner = _rival_index(ip, iu, u, candidates[row], rival_pos[row], rival_first)
        # Query-local storage only. Reuse each legacy fit and the candidate
        # audience traversal, even for a response with no support in X.
        overlap = np.zeros((width, a), np.float64)
        all_rhs = np.empty((width, h), np.float64)
        anchor_beta = np.zeros((h, a), np.float64)
        prior = np.empty(width, np.float64)
        residual = np.empty(width, np.float64)
        fitted_score = np.zeros(width, np.float64)
        beta = np.empty(h, np.float64)
        for k in range(width):
            c = candidates[row, k]
            rhs = all_rhs[k]
            rhs.fill(0.0)
            ns = 0
            total = 0.0
            for t in range(ip[c], ip[c + 1]):
                v = iu[t]
                if v == u:
                    continue
                w = weight[v]
                total += w
                at = rival_first[v]
                while at >= 0:
                    overlap[k, owner[at]] += w
                    at = prev[at]
                p = head[v]
                if p < 0:
                    continue
                support[ns] = v
                ns += 1
                while p >= 0:
                    rhs[column[p]] += w
                    p = link[p]
            dc = ip[c + 1] - ip[c]  # candidates are unseen in the visible CSR
            prior[k] = 3.0 + 1.08 * total
            residual[k] = prior[k]
            if h == 0:
                continue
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
            fitted_score[k] = score
            residual[k] -= energy
            if slot[k] >= 0:
                for i in range(h):
                    anchor_beta[i, slot[k]] = beta[i]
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
        _rival_reduce(
            rival_pos[row], overlap, all_rhs, anchor_beta, prior, residual, fitted_score, rivals[row]
        )
        for t in range(npeer):
            head[peers[t]] = -1
    return out, extra, rivals


def conditional13(x, xt, users, candidates, rival_pos):
    if rival_pos.shape != (len(users), 16) or candidates.shape[0] != len(users):
        raise ValueError("Inconsistent rival dimensions")
    if np.any(rival_pos < 0) or np.any(rival_pos >= min(32, candidates.shape[1])):
        raise ValueError("Catalog rival is missing from the production prefix")
    return _conditional13(x.indptr, x.indices, xt.indptr, xt.indices, users, candidates, rival_pos)


def _ridge_fit_metrics(den, penalty, target_mass):
    """Exact optimum of the weighted leave-one-item-out ridge objective.

    With P=(X'WX+D)^-1 and b_j[j]=0, the cost for column j is
    (1/P[j,j] - D[j,j])/2, including its coefficient penalty. The
    zero-predictor cost is half the total weighted interaction mass.
    """
    d = np.asarray(den, np.float64)
    objective = 0.5 * float(np.sum(np.asarray(penalty, np.float64) * (1.0 / d - 1.0)))
    return dict(
        objective=objective,
        objective_ratio=2.0 * objective / max(float(target_mass), 1.0e-15),
        denominator_min=float(d.min()),
        effective_dimension=float((1.0 - d).sum()),
    )


def _projection_fit_metrics(xt, weights, left, right):
    """Energy in the resolved spectral directions on the enhanced graph.

    For B = Du^(-1/2) R Di^(-1/2), the stored left factor equals
    Du^(1/2) B V. Both degrees include the solver's smoothing constant.
    No second decomposition or dense reconstruction is needed.
    """
    mass = np.asarray(weights, np.float64)
    user = np.bincount(xt.indices, weights=mass, minlength=xt.shape[1]) + 3.0
    item_ids = np.repeat(np.arange(xt.shape[0]), np.diff(xt.indptr))
    item = np.bincount(item_ids, weights=mass, minlength=xt.shape[0]) + 3.0
    total = np.sum(mass * mass / (user[xt.indices] * item[item_ids]))
    projected = np.sum(np.einsum("ij,ij->i", left, left, dtype=np.float64) / user)
    return dict(
        projection_energy_ratio=float(projected / max(total, 1.0e-15)),
        resolved_directions=int(np.count_nonzero(np.any(right != 0, axis=0))),
        requested_directions=int(right.shape[1]),
    )


def _local_fit_metrics(x, coef, weight):
    """Check the local normal equations on at most 32 evenly spaced rows.
    Check only stored nonzero coordinates. Other coefficients include
    ineligible singletons and anchors omitted by the width cap.
    """
    values = coef.data
    nonzero = int(np.count_nonzero(values))
    rows = np.flatnonzero(np.diff(x.indptr) > 0)
    rows = rows[np.linspace(0, len(rows) - 1, min(32, len(rows)), dtype=np.int64)]
    result = dict(
        coefficient_norm=math.sqrt(float(np.einsum("i,i->", values, values, dtype=np.float64))),
        nonzero_weights=nonzero,
        nonzero_fraction=nonzero / max(1, x.nnz),
        negative_fraction=int(np.count_nonzero(values < 0)) / max(1, nonzero),
        checked_weights=0,
    )
    block = coef[rows].astype(np.float64, copy=True)
    block.eliminate_zeros()
    if block.nnz:
        # Each column of response excludes the row defining its own solve.
        response = (x @ block.T).toarray()
        response[rows, np.arange(len(rows))] = 0.0
        response *= weight[:, None]
        t = block.tocoo()
        support = (x.T @ weight)[t.col] - weight[rows[t.row]]
        residual = (x.T @ response)[t.col, t.row] + (3.0 + 0.08 * support) * t.data - 1.0
        result.update(
            checked_weights=int(block.nnz),
            normal_equation_rmse=float(np.sqrt(np.mean(residual * residual))),
        )
    return result


def _slim_fit_events(a, folder, x, model, trace, restored):
    """Each row summarizes the same sweep index across independent targets.
    A converged target keeps its last coefficients. Updates count only
    targets visited on that sweep. Legacy caches have no sweep history.
    """
    m = x.shape[1]
    if (
        trace is None
        or trace.ndim != 2
        or trace.shape[1] != 7
        or not len(trace)
        or trace[0, 0] < 1
        or not np.isfinite(trace).all()
    ):
        values = model.data
        fit_event(
            a,
            folder,
            "slim",
            0,
            dict(
                nonzero_weights=int(np.count_nonzero(values)),
                coefficient_norm=math.sqrt(float(np.einsum("i,i->", values, values, dtype=np.float64))),
                nonzero_fraction=int(np.count_nonzero(values)) / max(1, m * (m - 1)),
            ),
            restored=restored,
        )
        return
    degree = np.diff(x.indptr)
    baseline = 0.5 * float(np.sum(degree * np.sqrt(44.0 / (24.0 + degree)).clip(0.25, 1.35)))
    for step, row in enumerate(trace, 1):
        active, peak, decrease, nz, kkt, converged, squared_norm = row
        if active < 1:
            break
        objective = baseline - float(decrease)
        fit_event(
            a,
            folder,
            "slim",
            step,
            dict(
                objective=objective,
                objective_ratio=objective / max(baseline, 1.0e-15),
                max_update=float(peak),
                max_kkt_violation=float(kkt),
                nonzero_weights=int(nz),
                nonzero_fraction=int(nz) / max(1, m * (m - 1)),
                coefficient_norm=math.sqrt(float(squared_norm)),
                active_targets=int(active),
                converged_targets=int(converged),
            ),
            restored=restored,
        )


@njit
def _local_columns(up, ui, ip, iu, w, tie, width, sweeps, l1, l2):
    """Screen each target column and solve its restricted positive elastic net."""
    n, m = len(up) - 1, len(ip) - 1
    initial_rhs = np.empty(width, np.float64)
    trace = np.zeros((sweeps, 7), np.float64)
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
            initial_rhs[a] = rhs[a]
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
            # Read-only diagnostics for the restricted nonnegative solve.
            # rhs = initial_rhs - offdiag(G) beta. The gradient is therefore
            # diag(G) beta - rhs. Against the zero vector the exact decrease
            # in the penalized objective is beta' (initial_rhs - grad) / 2.
            decrease, kkt, squared_norm = 0.0, 0.0, 0.0
            retained = 0
            for coord in range(k):
                value = beta[coord]
                grad = diagonal[cols[coord]] * value - rhs[coord]
                decrease += 0.5 * value * (initial_rhs[coord] - grad)
                kkt = max(kkt, abs(grad) if value > 0.0 else max(0.0, -grad))
                if value > 1.0e-6:
                    retained += 1
                    squared_norm += value * value
            trace[_step, 0] += 1.0
            trace[_step, 1] = max(trace[_step, 1], largest)
            stopped = largest < 1.0e-5
            for s in range(_step, sweeps if stopped else _step + 1):
                trace[s, 2] += decrease
                trace[s, 3] += retained
                trace[s, 4] = max(trace[s, 4], kkt)
                if stopped:
                    trace[s, 5] += 1.0
                trace[s, 6] += squared_norm
            if largest < 1.0e-5:
                break
        for a in range(k):
            if beta[a] > 1.0e-6:
                sources[nz] = cols[a]
                values[nz] = beta[a]
                nz += 1
        ptr[j + 1] = nz
    return ptr, sources[:nz], values[:nz], trace


def fit_local_items(x, folder, a):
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
    restored = path.is_file()
    if path.is_file():
        pack = load_arrays(path)
        model = sp.csr_matrix((pack["v"], pack["i"], pack["p"]), shape=(m, m))
        trace = pack.get("fit_sweeps")
    else:
        xt = x.T.tocsr()
        w = np.sqrt(44.0 / (24.0 + np.diff(x.indptr))).clip(0.25, 1.35)
        # Seeded jitter only breaks equivalent screening scores.
        tie = np.random.default_rng(12141).random(m)
        log(folder.name, "screened SLIM, maximum sources per target", width)
        p, i, v, trace = _local_columns(
            x.indptr, x.indices, xt.indptr, xt.indices, w, tie, width, sweeps, 0.35, 12.0
        )
        model = sp.csc_matrix((v, i, p), shape=(m, m)).tocsr()
    if not np.isfinite(model.data).all() or (model.data < 0.0).any() or model.diagonal().any():
        raise ArithmeticError("Invalid screened SLIM coefficients")
    if not path.is_file():
        save_arrays(path, p=model.indptr, i=model.indices, v=model.data, fit_sweeps=trace)
    _slim_fit_events(a, folder, x, model, trace, restored)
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

    def __init__(self, bank, folder, seed, a):
        self.slim = fit_local_items(bank.x, folder, a)
        restored = (folder / "local_ridge.npz").is_file()
        left, right, wu, wi = two_sided(bank.x, bank.xt, folder, seed)
        analytic_event(
            a, folder, "history_ridge", _local_fit_metrics, bank.x, left, wu, restored=restored
        )
        analytic_event(
            a, folder, "audience_ridge", _local_fit_metrics, bank.xt, right, wi, restored=restored
        )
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


@njit
def adaptive_denominator(ptr, idx, h, root, penalty):
    """Diagonal of I - D^-1 X' sqrt(W) H sqrt(W) X in item order."""
    den = np.ones(len(penalty), np.float32)
    for i in range(len(penalty)):
        start, end = ptr[i], ptr[i + 1]
        total = 0.0
        for a in range(start, end):
            u = idx[a]
            dot = 0.0
            for b in range(start, end):
                v = idx[b]
                dot += h[u, v] * root[v]
            total += root[u] * dot
        den[i] = 1.0 - total / penalty[i]
    return den


class AdaptiveRidge:
    """Activity-weighted, degree-regularized variant of Steck's EASE.
    https://arxiv.org/abs/1905.03375

    Minimize ||sqrt(W)(X-XB)||²_F + ||sqrt(D)B||²_F with diag(B)=0.
    For P=(X'WX + D)^-1, prediction is X - XP diag(P)^-1.
    Woodbury gives XP = W^(-1/2) H sqrt(W) X D^-1 where
    H=(I + sqrt(W) X D^-1 X' sqrt(W))^-1 and den_i = D_i P_ii.
    Fit solely on the current visible graph, including for the inner folds.
    """

    @torch.no_grad()
    def __init__(self, x, users, a):
        if not x.has_canonical_format or not np.all(x.data == 1):
            raise ValueError("Adaptive ridge requires canonical binary CSR")
        degree = np.diff(x.indptr)
        weight = np.sqrt(26.0 / (6.0 + degree)).clip(0.28, 1.65).astype(np.float32)
        root = np.sqrt(weight)
        xt = x.T.tocsr()
        mass = np.asarray(xt @ weight).ravel()
        penalty = 6.0 + 0.45 * mass
        # precision(z) performs in-place CPU Cholesky for (zz' + 65 I)^-1.
        # The matched scale on z and the inverse cancels that fixed constant.
        z = x.astype(np.float32, copy=True)
        z.data *= np.repeat(root, degree)
        z.data *= np.sqrt(65.0 / penalty)[z.indices]
        inv = precision(z).mul_(65.0)
        del z
        den = adaptive_denominator(xt.indptr, xt.indices, inv.numpy(), root, penalty)
        diag = inv.diagonal().numpy().copy()
        # Removing column i leaves a Gram >= I, so den_i >= D_i/(D_i+mass_i).
        # The inverse diagonal of any SPD matrix is >= reciprocal diagonal.
        lower = 1.0 / (1.0 + weight * np.asarray(x @ (1.0 / penalty)).ravel())
        for values, bound in ((den, penalty / (penalty + mass)), (diag, lower)):
            if not np.isfinite(values).all() or np.any(values < bound - 2e-4) or np.any(values > 1.0002):
                raise ArithmeticError("Invalid adaptive ridge diagonal")
        self.fit_metrics = _ridge_fit_metrics(den, penalty, np.sum(mass, dtype=np.float64))
        self.den = torch.from_numpy(den).to(a.device)
        self.diag = torch.from_numpy(diag).to(a.device)
        self.root = torch.from_numpy(root).to(a.device)
        self.users = np.ascontiguousarray(users, dtype=np.int64)
        # Keep only query rows on the scoring device. Bound the temporary CPU
        # gather to 512 rows even on a large submission graph.
        self.h = torch.empty((len(users), x.shape[0]), device=a.device, dtype=torch.float32)
        for start in range(0, len(users), 512):
            ids = torch.as_tensor(self.users[start : start + 512], device="cpu")
            self.h[start : start + len(ids)].copy_(inv.index_select(0, ids))
        del inv

    @torch.no_grad()
    def batch(self, bank, start, end):
        """Return item and user regressions on all columns. Mask seen items downstream."""
        us = self.users[start:end]
        if not np.array_equal(us, bank.users[start:end]):
            raise ValueError("Mismatched adaptive ridge query order")
        u = torch.as_tensor(us, device=bank.dev, dtype=torch.long)
        # Dropping self is exact for unseen endpoints. The user regression
        # divides the same residual by H_uu, analogous to a leave-one-row-out fit.
        peers = self.h[start:end] * self.root
        peers[torch.arange(len(us), device=bank.dev), u] = 0.0
        numerator = bank.votes(peers).neg_().div_(self.root[u, None])
        item = numerator / self.den
        user = numerator.div_(self.diag[u, None])
        return item, user


class DenoisingCatalog(nn.Module):
    """Multinomial denoising adapted from Liang et al., https://arxiv.org/abs/1802.05814.

    Encode an L2-normalized binary context with an untied tanh bottleneck.
    Predict only dropped items, relative to a fixed graph-local popularity prior.
    """

    def __init__(self, x, width):
        super().__init__()
        self.x = x
        self.encoder_items = nn.Parameter(torch.empty(x.shape[1], width))
        self.decoder_items = nn.Parameter(torch.empty(x.shape[1], width))
        nn.init.normal_(self.encoder_items, std=0.15)
        nn.init.normal_(self.decoder_items, std=0.025)
        pop = torch.as_tensor(x.getnnz(axis=0), dtype=torch.float32)
        # Both buffers are reconstructed from the fingerprinted visible graph.
        self.register_buffer("pop_offset", (pop + 0.5).log(), persistent=False)
        self.register_buffer("inactive", pop == 0, persistent=False)

    def forward(self, items, ptr):
        h = F.embedding_bag(items, self.encoder_items, ptr, mode="sum", include_last_offset=True)
        size = (ptr[1:] - ptr[:-1]).float().clamp_min_(1.0)
        h = torch.tanh(h * size.rsqrt()[:, None])
        h = F.dropout(h, p=0.2, training=self.training)
        return F.linear(h, self.decoder_items, self.pop_offset)

    @torch.no_grad()
    def score(self, us):
        """Unmasked scores. An empty profile receives exactly the prior."""
        z = self.x[us]
        if not z.nnz:
            return self.pop_offset.expand(z.shape[0], -1).clone()
        dev = self.pop_offset.device
        items = torch.as_tensor(z.indices, dtype=torch.long, device=dev)
        ptr = torch.as_tensor(z.indptr, dtype=torch.long, device=dev)
        return self(items, ptr)


def dae_epoch_rows(x, eligible, rng, prior, device):
    """Independent edge dropout, correcting only all-dropped or all-kept rows."""
    z = x[rng.permutation(eligible)]
    degree = np.diff(z.indptr)
    start = z.indptr[:-1]
    hide = rng.random(z.nnz) < 0.35
    dropped = np.add.reduceat(hide.astype(np.int64), start)
    repair = start + rng.integers(degree)
    hide[repair[dropped == 0]] = True
    hide[repair[dropped == degree]] = False
    dropped = np.add.reduceat(hide.astype(np.int64), start)
    if np.any((dropped < 1) | (dropped >= degree)):
        raise ArithmeticError("Invalid denoising mask")

    def pack(columns, counts):
        ptr = np.r_[0, counts.cumsum()]
        rows = np.repeat(np.arange(len(counts)), counts)
        data = (columns, ptr, rows)
        tensors = tuple(torch.as_tensor(t, device=device, dtype=torch.long) for t in data)
        return ptr, tensors

    kept, targets = z.indices[~hide], z.indices[hide]
    context = pack(kept, degree - dropped)
    hidden = pack(targets, dropped)
    # Same normalizer and equal per-profile weighting as the network loss.
    available = prior.sum() - np.add.reduceat(prior[kept], context[0][:-1])
    target_log = np.add.reduceat(np.log(prior[targets]), hidden[0][:-1]) / dropped
    prior_nll = float((np.log(available) - target_log).mean())
    return context, hidden, int(len(targets)), prior_nll


@torch.enable_grad()
def train_dae(a, folder, x, seed):
    """One self-supervised fit per visible graph, with no outer labels or early stopping."""
    if not x.has_canonical_format or not np.all(x.data == 1):
        raise ValueError("Denoising requires canonical binary CSR")
    epochs, width, batch = 20, 96, 512
    dev = a.device
    key = dict(run=a.key, graph=fingerprint(x), seed=int(seed), width=width, epochs=epochs)
    final, last = folder / "denoise.pt", folder / "denoise_last.pt"
    eligible = np.flatnonzero(np.diff(x.indptr) >= 2)
    updates = math.ceil(len(eligible) / batch)
    pop = x.getnnz(axis=0).astype(np.float64)
    prior = np.where(pop > 0, pop + 0.5, 0.0)

    def fresh():
        seed_torch(seed, dev)
        net = DenoisingCatalog(x, width).to(dev)
        return net, torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.03)

    model, opt = fresh()
    if not len(eligible):
        # No conditional evidence exists even for a single training query.
        for p in model.parameters():
            p.detach().zero_()
        return model.eval().requires_grad_(False), []

    def restore(path, ck=None):
        if ck is None:
            ck = load_state(path)
        trace = ck["trace"]
        done = len(trace)
        if ck["key"] != key or not 0 < done <= epochs or (path == final) != (done == epochs):
            raise ValueError("Denoising checkpoint identity or epoch mismatch")
        json_bytes(trace)
        for ep, row in enumerate(trace, 1):
            if (row["epoch"], row["queries"], row["updates"]) != (ep, len(eligible), updates):
                raise ValueError("Denoising trace mismatch")
            if not (
                row["dropped"] >= len(eligible) and row["dropped_nll"] >= 0 and row["prior_nll"] >= 0
            ):
                raise ValueError("Invalid denoising loss")
            if not (0 <= row["clip_rate"] <= 1 and row["grad_norm"] >= 0):
                raise ValueError("Invalid denoising gradient telemetry")
        finite_state(model, ck["state"])
        if path == last:
            opt.load_state_dict(ck["optimizer"])
            for p in model.parameters():
                state = opt.state[p]
                if int(state["step"]) != updates * done:
                    raise ValueError("Invalid denoising update count")
                for k in ("exp_avg", "exp_avg_sq"):
                    value = state[k]
                    if (
                        value.shape != p.shape
                        or value.dtype != p.dtype
                        or not torch.isfinite(value).all()
                    ):
                        raise ValueError("Invalid denoising Adam moments")
        return trace

    trace = []
    for path in (final, last):
        if path.is_file():
            try:
                trace = restore(path)
            except Exception as exc:
                log(folder.name, "discarding incompatible", path.name, type(exc).__name__)
                model, opt = fresh()
            else:
                reuse_log(a, VERSION, folder.name, "denoise epoch " + str(len(trace)))
                maybe_pause(a, "reuse", folder.name)
                for r in trace:
                    denoise_event(a, folder, model, r, r["epoch"] == len(trace), True)
                if path == final:
                    return model.eval().requires_grad_(False), trace
                break

    if not trace:
        for source_version, ck in original_experts(a, folder, final.name, key):
            try:
                imported = restore(final, ck)
            except Exception as exc:
                reuse_log(a, source_version, folder.name, final.name, "rejected " + type(exc).__name__)
                model, opt = fresh()
                continue
            save_state(final, ck)
            make_inventory(a)
            reuse_log(a, source_version, folder.name, final.name)
            maybe_pause(a, "reuse", folder.name)
            for r in imported:
                denoise_event(a, folder, model, r, r["epoch"] == len(imported), True)
            return model.eval().requires_grad_(False), imported

    def part(pack, i, j):
        offsets, (items, ptr, rows) = pack
        lo, hi = offsets[i], offsets[j]
        return items[lo:hi], ptr[i : j + 1] - int(lo), rows[lo:hi] - i

    for ep in range(len(trace) + 1, epochs + 1):
        a.report["active"] = dict(phase="denoise", stage=folder.name, epoch=ep)
        # Reseed by epoch so resume does not replay a corruption pattern.
        seed_torch(seed + 5000 + ep, dev)
        rng = np.random.default_rng([int(seed), ep, 16])
        context, hidden, n_drop, prior_nll = dae_epoch_rows(x, eligible, rng, prior, dev)
        lr = 0.001 + 0.007 * (0.5 + 0.5 * math.cos(math.pi * (ep - 1) / (epochs - 1)))
        for group in opt.param_groups:
            group["lr"] = lr
        total = torch.zeros((), device=dev)
        grad_norms = []
        for i in range(0, len(eligible), batch):
            j = min(i + batch, len(eligible))
            ci, cp, cr = part(context, i, j)
            ti, tp, tr = part(hidden, i, j)
            opt.zero_grad(set_to_none=True)
            logits = model(ci, cp)
            logits.masked_fill_(model.inactive[None, :], -torch.inf)
            logits[cr, ci] = -torch.inf
            count = (tp[1:] - tp[:-1]).float()
            # Each profile contributes its mean multinomial NLL over dropped
            # positives. A long history cannot dominate solely via label count.
            logp = F.log_softmax(logits, dim=1)[tr, ti]
            loss = -(logp / count[tr]).sum() / (j - i)
            loss.backward()
            grad_norms.append(
                nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True).detach()
            )
            opt.step()
            batch_event(a, loss, lr)
            total += loss.detach() * (j - i)
            del logits, loss, logp
        nll = float(total) / len(eligible)
        if not math.isfinite(nll) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ArithmeticError("Nonfinite denoising fit")
        g = torch.stack(grad_norms).float()
        trace.append(
            dict(
                epoch=ep,
                queries=len(eligible),
                dropped=n_drop,
                updates=updates,
                grad_norm=float(g.mean()),
                clip_rate=float((g > 2).float().mean()),
                dropped_nll=nll,
                prior_nll=prior_nll,
                lr=lr,
            )
        )
        denoise_event(a, folder, model, trace[-1], True, False)
        if ep == 1 or ep % 5 == 0:
            log(
                folder.name,
                "denoising epoch",
                ep,
                "dropped NLL",
                round(nll, 5),
                "prior",
                round(prior_nll, 5),
            )
        if ep % 5 == 0 and ep < epochs:
            save_state(
                last, dict(key=key, state=model.state_dict(), optimizer=opt.state_dict(), trace=trace)
            )
            make_inventory(a)
    opt.zero_grad(set_to_none=True)
    save_state(final, dict(key=key, state=model.state_dict(), trace=trace))
    last.unlink(missing_ok=True)
    make_inventory(a)
    return model.eval().requires_grad_(False), trace


class _DirectGraphProduct(torch.autograd.Function):
    """Multiply by the fixed symmetric, unweighted bipartite adjacency.

    The adjoint uses the same matrix. SciPy handles CPU CSR products and
    PyTorch handles CUDA sparse products. Neither needs a dense graph.
    """

    @staticmethod
    def multiply(graph, z):
        z = z.contiguous()
        if z.is_cuda:
            return torch.sparse.mm(graph, z)
        return torch.from_numpy(graph @ z.detach().numpy())

    @staticmethod
    def forward(ctx, graph, z):
        ctx.graph = graph
        return _DirectGraphProduct.multiply(graph, z)

    @staticmethod
    def backward(ctx, grad):
        return None, _DirectGraphProduct.multiply(ctx.graph, grad)


class DirectFactors:
    def __init__(self, n, final, early, hub):
        self.users, self.items = final[:n], final[n:]
        self._early_users, self._early_items = early[:n], early[n:]
        self.hub = hub

    @staticmethod
    @torch.no_grad()
    def _cosine(us, users, items):
        idx = torch.as_tensor(np.ascontiguousarray(us, dtype=np.int64), device=users.device)
        return users.index_select(0, idx) @ items.T

    def score(self, us):
        return self._cosine(us, self.users, self.items)

    def early(self, us):
        return self._cosine(us, self._early_users, self._early_items)


@torch.no_grad()
def _direct_hub(x, z, k):
    """Item-side neighborhood mean for CSLS, adapted from Eq. 6 of
    https://arxiv.org/abs/1710.04087. Include every warm graph user
    eligible to receive this item, irrespective of their query fold.
    """
    n, m = x.shape
    xt = x.T.tocsr()
    cold = torch.as_tensor(np.diff(x.indptr) == 0, device=z.device)
    hub = z.new_zeros(m)
    for start in range(0, m, 512):
        end = min(m, start + 512)
        scores = z[n + start : n + end] @ z[:n].T
        scores.masked_fill_(cold[None, :], -torch.inf)
        seen = xt[start:end].tocoo()
        row = torch.as_tensor(seen.row, device=z.device, dtype=torch.long)
        col = torch.as_tensor(seen.col, device=z.device, dtype=torch.long)
        scores[row, col] = -torch.inf
        best = scores.topk(min(k, n), dim=1, sorted=False).values
        keep = torch.isfinite(best)
        hub[start:end] = best.masked_fill(~keep, 0).sum(1) / keep.sum(1).clamp_min(1)
    return hub


@torch.enable_grad()
def train_direct(a, folder, x, seed):
    """LightGCN (https://arxiv.org/abs/2002.02126) with a full-graph
    adaptation of DirectAU (https://arxiv.org/abs/2206.12811, Sec. 5.4).
    Both checkpoints are fixed in advance. No ranking labels enter this fit.
    """
    if x.format != "csr" or not x.has_canonical_format or not x.nnz or not np.all(x.data == 1):
        raise ValueError("DirectAU needs a nonempty canonical binary CSR graph")
    n, m = x.shape
    device = a.device
    d, steps, early, width = 64, 90, 30, 64
    spec = dict(
        run=a.key,
        graph=fingerprint(x),
        seed=int(seed),
        dim=d,
        layers=2,
        steps=steps,
        early=early,
        block=width,
        gamma=1.0,
        lr=0.008,
        end_lr=0.001,
        hub_k=20,
    )
    du = np.diff(x.indptr)
    di = np.bincount(x.indices, minlength=m)
    degrees = np.concatenate((du, di))
    warm = torch.from_numpy((degrees > 0).astype(np.float32))
    path = folder / "direct.pt"

    def rate(step):
        ratio = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / (steps - 1)))
        return spec["end_lr"] + (spec["lr"] - spec["end_lr"]) * ratio

    def unpack(saved):
        if saved["spec"] != spec:
            raise ValueError("Wrong DirectAU graph or settings")
        trace = saved["trace"]
        curve = trace["curve"]
        if trace["spec"] != spec or len(curve) != steps:
            raise ValueError("Incomplete DirectAU trace")
        json_bytes(trace)
        for step, r in enumerate(curve, 1):
            objective = r["alignment"] + 0.5 * spec["gamma"] * (
                r["user_uniformity"] + r["item_uniformity"]
            )
            if (
                r["step"] != step
                or not math.isclose(r["lr"], rate(step))
                or r["grad_norm"] < 0
                or not math.isclose(r["loss"], objective, abs_tol=2e-6)
            ):
                raise ValueError("Invalid DirectAU training record")
        for key, shape in (("final", (n + m, d)), ("early", (n + m, d)), ("hub", (m,))):
            v = saved[key]
            if (
                not isinstance(v, torch.Tensor)
                or v.dtype != torch.float32
                or v.shape != shape
                or v.device.type != "cpu"
                or v.requires_grad
                or not torch.isfinite(v).all()
            ):
                raise ValueError("Invalid DirectAU tensor")
            if key == "hub":
                empty = torch.from_numpy((di == 0) | (di == np.count_nonzero(du)))
                if (v.abs() > 1.0001).any() or (v[empty] != 0).any():
                    raise ValueError("Invalid DirectAU hub scores")
            elif not torch.allclose(v.norm(dim=1), warm, atol=1e-5):
                raise ValueError("Invalid DirectAU embedding lengths")
        return DirectFactors(n, *(saved[k].to(device) for k in ("final", "early", "hub"))), trace

    if path.is_file():
        try:
            cached = unpack(load_state(path))
        except Exception as exc:
            log(folder.name, "DirectAU cache rejected", type(exc).__name__)
        else:
            reuse_log(a, VERSION, folder.name, "direct.pt")
            maybe_pause(a, "reuse", folder.name)
            return replay_direct(a, folder, cached, steps, early)

    for source_version, ck in original_experts(a, folder, path.name, spec):
        try:
            cached = unpack(ck)
        except Exception as exc:
            reuse_log(a, source_version, folder.name, path.name, "rejected " + type(exc).__name__)
            continue
        save_state(path, ck)
        make_inventory(a)
        reuse_log(a, source_version, folder.name, path.name)
        maybe_pause(a, "reuse", folder.name)
        return replay_direct(a, folder, cached, steps, early)

    graph = sp.bmat(((None, x), (x.T, None)), format="csr", dtype=np.float32)
    if torch.device(device).type == "cuda":
        graph = sparse(graph, device)
    deg = torch.as_tensor(degrees, dtype=torch.float32, device=device)
    inv = deg.clamp_min(1).rsqrt()[:, None]
    mass = deg / x.nnz
    rows = torch.as_tensor(np.repeat(np.arange(n, dtype=np.int64), du), device=device)
    cols = torch.as_tensor(x.indices, dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(int(seed))
    param = nn.Parameter(torch.randn(n + m, d, device=device, generator=rng) * 0.04)
    optimizer = torch.optim.Adam([param], lr=spec["lr"])

    def encode():
        first = inv * _DirectGraphProduct.apply(graph, inv * param)
        second = inv * _DirectGraphProduct.apply(graph, inv * first)
        z = F.normalize((param + first + second) / 3, dim=1)
        return z.masked_fill(deg[:, None] == 0, 0.0)

    def uniformity(z, prob, endpoints):
        # Integrate the first endpoint exactly using the empirical degree
        # marginal. Random blocks share independent samples of the other
        # endpoint. Even a degree-one node participates in every update.
        order = torch.randperm(len(z), device=device, generator=rng)
        lhs = F.pad(z.index_select(0, order), (0, 0, 0, (-len(z)) % width)).view(-1, width, d)
        draw = torch.randint(x.nnz, (len(lhs), width), device=device, generator=rng)
        rhs = z[endpoints[draw]]
        cosine = torch.bmm(lhs, rhs.transpose(1, 2))
        kernel = (4.0 * cosine - 4.0).exp().mean(2).flatten()[: len(z)]
        return torch.dot(prob[order], kernel).log()

    trace = dict(spec=spec, curve=[])
    for step in range(1, steps + 1):
        lr = rate(step)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        z = encode()
        # Each visible edge occurs twice in the symmetric adjacency.
        # This is the exact mean squared distance between unit endpoints.
        align = 2.0 - (z * _DirectGraphProduct.apply(graph, z)).sum() / x.nnz
        user = uniformity(z[:n], mass[:n], rows)
        item = uniformity(z[n:], mass[n:], cols)
        loss = align + 0.5 * spec["gamma"] * (user + item)
        loss.backward()
        with torch.no_grad():
            metrics = torch.stack((loss, align, user, item, param.grad.norm())).cpu().tolist()
        if not all(math.isfinite(v) for v in metrics):
            raise ArithmeticError("Nonfinite DirectAU loss or gradient")
        optimizer.step()
        trace["curve"].append(
            dict(
                step=step,
                lr=lr,
                loss=metrics[0],
                alignment=metrics[1],
                user_uniformity=metrics[2],
                item_uniformity=metrics[3],
                grad_norm=metrics[4],
            )
        )
        if a.fit_probe is not None and (step == 1 or step % 10 == 0 or step in (early, steps)):
            # Score only post-update embeddings. DirectAU loss measures the
            # objective before that update, as logged by the original fit.
            with torch.no_grad():
                embedding = encode()
                direct_event(a, folder, trace["curve"][-1], _factor_scorer(embedding[:n], embedding[n:]))
                del embedding
        else:
            direct_event(a, folder, trace["curve"][-1])
        if step == 1 or step % 30 == 0:
            log(folder.name, "DirectAU", step, "/", steps, "loss", round(metrics[0], 5))
        if step == early:
            with torch.no_grad():
                snapshot = encode().cpu()
    with torch.no_grad():
        final = encode()
        hub = _direct_hub(x, final, spec["hub_k"])
        saved = dict(spec=spec, trace=trace, final=final.cpu(), early=snapshot, hub=hub.cpu())
    result = unpack(saved)
    save_state(path, saved)
    make_inventory(a)
    return result


@torch.no_grad()
def expert_features(bank, us, start, end, c, mask, depth, audit):
    """Extra full-catalog scorers. Only the frozen catalog/local union enters training.
    All ranks and margins below refer to unseen, supported items on this graph.
    """
    u = torch.as_tensor(us, device=bank.dev, dtype=torch.long)
    cold = bank.degree[u] == 0
    ridge, peer = bank.ridge.batch(bank, start, end)
    dae = bank.dae.score(us)
    au = bank.direct.score(us)
    au0 = bank.direct.early(us)

    def take(t):
        return t.gather(1, c)

    def rank_score(value, floor):
        # Use a scale floor so empty contexts and ties cannot explode.
        valid = value.masked_fill(mask, -torch.inf)
        valid[cold] = bank.lp.masked_fill(bank.pop <= 0, -torch.inf)
        high, top = valid.topk(depth, 1)
        scale = high[:, :100].std(1, keepdim=True).clamp_min(floor)
        margin = (take(valid) - high[:, 19:20]) / scale
        order = take(ranks_like(valid, top))
        return [take(value), order.log1p(), margin.clamp(-12, 12)], top

    ir, itop = rank_score(ridge, 0.002)
    ur, utop = rank_score(peer, 0.002)
    dr, dtop = rank_score(dae, 0.06)
    ar, atop = rank_score(au, 0.01)
    early, etop = rank_score(au0, 0.01)
    # CSLS. Subtracting the user neighborhood does not affect ranking,
    # but changes the feature seen by a pointwise learner.
    csls = 2 * au - bank.direct.hub[None, :] - take_top_mean(au, atop)
    cr, ctop = rank_score(csls, 0.01)
    # Two item spaces. One compares a history item's *input* direction
    # with the candidate decoder, the other compares graph embeddings.
    h, valid = expert_history(bank, us)
    d_affinity = history_affinity(bank.dec_unit[c], bank.enc_unit[h], valid)
    g_affinity = history_affinity(bank.direct.items[c], bank.direct.items[h], valid)
    ridge_cols = ir + ur + [1 - bank.ridge.den[c]]
    dae_cols = dr + [dr[0] - bank.dae.pop_offset[c], bank.dec_norm[c]] + d_affinity
    graph_cols = ar + early + cr + [bank.direct.hub[c], ar[0] - early[0]] + g_affinity
    for values, schema in ((ridge_cols, RIDGE_COLS), (dae_cols, DAE_COLS), (graph_cols, AU_COLS)):
        if len(values) != len(schema):
            raise AssertionError("Expert schema mismatch")
    features = torch.stack(ridge_cols + dae_cols + graph_cols, -1)
    features[cold] = 0
    tops = [itop, utop, dtop, atop, etop, ctop] if audit else []
    return features.cpu().numpy(), tops


def take_top_mean(z, top):
    return z.gather(1, top[:, :20]).mean(1, keepdim=True)


def expert_history(bank, us):
    # Bounded, deterministic coverage across support quantiles for long users.
    width = max(3, min(128, int(bank.history[us].max())))
    h = np.zeros((len(us), width), np.int64)
    valid = np.zeros_like(h, dtype=bool)
    for j, user in enumerate(us):
        seq = bank.x.indices[bank.x.indptr[user] : bank.x.indptr[user + 1]]
        if len(seq) > width:
            order = np.argsort(bank.xt.indptr[seq + 1] - bank.xt.indptr[seq], kind="stable")
            seq = seq[order[np.linspace(0, len(seq) - 1, width, dtype=int)]]
        h[j, : len(seq)] = seq
        valid[j, : len(seq)] = True
    return torch.as_tensor(h, device=bank.dev), torch.as_tensor(valid, device=bank.dev)[:, None, :]


def history_affinity(item, history, valid):
    s = torch.bmm(item, history.transpose(1, 2))
    n = valid.sum(2).clamp_min(1)
    mean = (s * valid).sum(2) / n
    std = (((s - mean[:, :, None]).square() * valid).sum(2) / n).sqrt()
    high = s.masked_fill(~valid, -2).topk(3, 2).values
    high = high.masked_fill(high < -1.5, 0)
    return [mean, std, high[:, :, 0], high.sum(2) / n.clamp_max(3)]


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

    addition, expert_heads = expert_features(
        bank, us, start, end, c, mask, depth, audit or a.fit_probe is not None
    )
    if a.fit_probe is not None:
        try:
            a.fit_probe.batch(a, start, end, base, mask, cat, ch, lh, expert_heads)
        except Exception as exc:
            fit_warning(a, a.fit_folder.name, "partial catalog probe " + type(exc).__name__)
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
        all_heads = ch + lh + [ue_top, cat, loc, c] + expert_heads
        result["novel"] = (
            torch.stack([mapping.gather(1, t[:, :20]) >= k for t in expert_heads], 1).cpu().numpy()
        )
        # A top source hit can also lie beyond the entire audit union.
        result["novel"] |= (
            torch.stack([mapping.gather(1, t[:, :20]) < 0 for t in expert_heads], 1).cpu().numpy()
        )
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
    rival_pos = to_ids(mapping.gather(1, cat[:, :16]))
    diagnostics, pair_info, rivals = conditional13(bank.x, bank.xt, us, ids, rival_pos)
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
            rival_refit_error=_rival_refit_error(bank.x, bank.xt, us, ids, rivals),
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
    matrix = np.concatenate((evidence, side, graph[:, :, 20:], pair_info, signed, addition), axis=2)
    if not np.isfinite(matrix).all() or matrix.shape[-1] != D:
        raise ArithmeticError("Invalid ranking features")
    if rivals.shape != (*ids.shape, 4, 6) or not np.isfinite(rivals).all():
        raise ArithmeticError("Invalid residual links")
    pos = rivals[..., 0]
    valid_links = rivals[..., 1] != 0
    if (
        pos.min() < 0
        or pos.max() >= min(32, k)
        or np.any(pos != np.rint(pos))
        or np.any(valid_links & (pos == np.arange(width)[None, :, None]))
        or np.any(np.abs(rivals[..., 1]) > 1.00001)
        or np.any(rivals[~valid_links])
    ):
        raise ArithmeticError("Anchor exclusion, bounds or padding failure")
    matrix = np.concatenate((matrix, rivals.reshape(*ids.shape, LINK_WIDTH)), axis=2)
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
    load_completed_traces(a)
    update_fit_reports(a)
    write_json(a.output / "v018_metrics.json", a.report)
    preview_feedback(a)


def preview_feedback(a):
    # Keep a recent snapshot on disk even if the kernel is killed abruptly.
    try:
        export_feedback(json.loads(json_bytes(a.report)), a.output)
    except Exception as exc:
        fit_warning(a, "report", "feedback snapshot unavailable " + type(exc).__name__)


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
        reuse_log(a, "V018", name, "identity", "mismatch, separate stage created")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(path, key)
    return folder


def view(a, name, x, users, y, seed, audit=False, probe_rows=None):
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
        shape=[n, w, STORED],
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
                q["f"].shape != (n, w, STORED)
                or q["f"].dtype != np.float16
                or not np.array_equal(q["users"], users)
                or info["identity"] != key
                or not np.array_equal(q["history"], np.diff(x.indptr)[users])
                or q["ids"].shape != (n, w)
                or q["ids"].min() < 0
                or q["ids"].max() >= x.shape[1]
            ):
                raise ValueError("Invalid feature cache")
            # Model inputs contain gather indices. Never index a CUDA tensor
            # with pointers from an unverified or partially written matrix.
            expected = info.get("block_digests", [])
            if len(expected) != (n + 959) // 960 or info.get("queries_sha") != file_sha(data):
                raise ValueError("Incomplete feature receipt")
            for j, sl in enumerate(chunks(n, 960)):
                if hashlib.sha256(memoryview(q["f"][sl]).cast("B")).hexdigest() != expected[j]:
                    raise ValueError("Committed feature block changed")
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
                or q["novel"].shape != (n, len(EXPERT_NAMES), 20)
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
            reuse_log(a, "V018", name, "features", "rebuild " + type(exc).__name__)
            q = None
            epoch.unlink(missing_ok=True)
        else:
            record_stage(a, name, dict(info, restored=True))
            reuse_log(a, "V018", name, "features")
            maybe_pause(a, "reuse", name)
            return q
    log(name, "visible edges", x.nnz, "queries", n)
    needed = n * w * STORED * 2
    if not cache.exists() and shutil.disk_usage(folder).free < needed + 768 * 2**20:
        raise OSError(
            f"Insufficient checkpoint space for {name}, need {needed / GIB:.2f} GiB plus working space"
        )
    prepare_factors(a, folder, key, x)
    if name == "primary_inner" and a.pause_after == "reuse":
        reuse_log(
            a,
            "V018",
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
            if not is_hex(generation, 32) or prev.shape != (n, w, STORED) or prev.dtype != np.float16:
                generation = None
            del prev
        except (ValueError, EOFError, OSError):
            generation = None
    if generation is None:
        meta.unlink(missing_ok=True)
        epoch.unlink(missing_ok=True)
        f = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float16, shape=(n, w, STORED))
        generation = uuid.uuid4().hex
        write_json(epoch, generation)
    else:
        f = np.load(cache, mmap_mode="r+", allow_pickle=False)
    clear(a)
    a.fit_folder = folder
    a.fit_probe = None
    # Probes have no access to blend users or to any outer truth. A training
    # view reuses only its own out-of-fold queries, before they train a ranker.
    if (
        y is not None
        and not audit
        and not name.endswith("_check")
        and name not in ("validation_outer", "confirmation_outer")
    ):
        if name.endswith("_inner") and probe_rows is None:
            raise ValueError("Inner probes require the disjoint stopping subset")
        indices = np.arange(n) if probe_rows is None else probe_rows
        a.fit_probe = FitProbe(x, users, indices, seed, 384 if name.endswith("_inner") else 96)
    router, fit = train_router(x, a, folder, seed + 31)
    retire_nested(a, folder)
    clear(a)
    experts = {}
    a.report["active"] = dict(phase="features", stage=name, learner="masked DAE")
    dae, experts["denoise"] = train_dae(a, folder, x, seed + 1103)
    a.report["active"] = dict(phase="features", stage=name, learner="DirectAU")
    direct, experts["direct"] = train_direct(a, folder, x, seed + 1411)
    clear(a)
    a.report["active"] = dict(phase="features", stage=name, learner="catalog and regressions")
    bank = CatalogBank(x, users, a, folder, seed)
    bank.dae, bank.direct = dae, direct
    del dae, direct
    with torch.no_grad():
        bank.enc_unit = F.normalize(bank.dae.encoder_items, dim=1)
        bank.dec_unit = F.normalize(bank.dae.decoder_items, dim=1)
        bank.dec_norm = bank.dae.decoder_items.norm(dim=1)
    log(name, "fitting activity-weighted ridge on CPU")
    bank.ridge = AdaptiveRidge(x, users, a)
    fit_event(a, folder, "adaptive_ridge", 1, bank.ridge.fit_metrics)
    experts["ridge"] = dict(
        denominator=summary(bank.ridge.den.cpu().numpy()), diagonal=summary(bank.ridge.diag.cpu().numpy())
    )
    local = LocalBank(bank, folder, seed + 43, a)
    info = dict(
        identity=key,
        graph=graph_info(x, users),
        catalog_fit=fit,
        experts=experts,
        als=bank.als_trace,
        topics=bank.trace,
        interest=bank.interest_info,
    )
    q = dict(users=users, history=np.diff(x.indptr)[users], ids=np.empty((n, w), np.int32))
    if audit:
        q.update(
            cat_pos=np.empty((n, k), np.int32),
            local_pos=np.empty((n, k), np.int32),
            heads=np.empty((n, len(SOURCE_NAMES), 20), np.int32),
            novel=np.empty((n, len(EXPERT_NAMES), 20), bool),
        )
    blocks = []
    info["block_digests"] = []
    fields = [j for j in q if j not in ("users", "history")]
    for sl in chunks(n, 960):
        part = folder / f"rows_{generation}_{sl.start}.npz"
        blocks.append(part)
        ok = False
        if part.is_file():
            try:
                with np.load(part, allow_pickle=False) as z:
                    matrix_sha = z["matrix_sha"].item()
                    if matrix_sha != hashlib.sha256(memoryview(f[sl]).cast("B")).hexdigest():
                        raise ValueError("Block hash mismatch")
                    for key0 in fields:
                        q[key0][sl] = z[key0]
                ok = True
            except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
                reuse_log(a, "V018", name, "rows " + str(sl.start), "rebuilding block")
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
        info["block_digests"].append(matrix_sha)
        log(name, sl.stop, "/", n)
    info["consistency"] = getattr(bank, "consistency", {"check": "all feature blocks restored"})
    # Count only production slots. Stream blocks to keep the audit small.
    count = negative = linked = 0
    mass = 0.0
    for sl in chunks(n, 256):
        rho = np.asarray(f[sl, :k, D + 1 :: 6], np.float32)
        count += int(np.count_nonzero(rho))
        negative += int((rho < 0).sum())
        linked += int((rho != 0).any(axis=2).sum())
        mass += float(np.abs(rho).sum(dtype=np.float64))
    info["rival_coverage"] = dict(
        slots=n * k,
        links=count,
        linked_share=linked / (n * k),
        negative_share=negative / max(1, count),
        mean_abs_correlation=mass / max(1, count),
    )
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
            info["outside_pool"] = {}
            for j, source in enumerate(EXPERT_NAMES):
                novel = q["novel"][:, j]
                good = novel & q["source_hits"][:, SOURCE_NAMES.index(source)].astype(bool)
                info["outside_pool"][source] = dict(
                    slots=int(novel.sum()),
                    hits=int(good.sum()),
                    new_covered_users=int((good.any(1) & ~q["labels"][:, :k].any(1)).sum()),
                )
    if a.fit_probe is not None:
        try:
            a.fit_probe.finish(a, folder, y)
        except Exception as exc:
            fit_warning(a, name, "probe summary unavailable " + type(exc).__name__)
        finally:
            a.fit_probe = None
    for dest in (folder, folder / "catalog_fit"):
        if dest.relative_to(a.root).as_posix() in a.report.get("fit_traces", {}):
            save_fit_store(a, dest)
    save_arrays(data, **q)
    info["queries_sha"] = file_sha(data)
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


class Ranker(nn.Module):
    """Common trunk. Only the rival families can access the links."""

    def __init__(self, name, mu, scale):
        super().__init__()
        self.name = name
        self.cols = P
        self.register_buffer("mu", mu)
        self.register_buffer("scale", scale)
        self.extra = D - OLD_D if name in EXTENDED else 0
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
        # Visible profile features only.
        self.gate = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        if name in LINK_HEADS:
            self.rival = RivalMessages()

    def forward(self, raw, silence=None):
        links = raw[..., D:]
        raw = raw[:, :, : self.mu.numel()]
        x = ((raw - self.mu) * self.scale).clamp(-7.0, 7.0)
        shape = (*x.shape[:2], 2, SLOTS, TOKEN)
        present = raw[:, :, P:OLD_D].reshape(shape)[..., :1] > 0
        sets = self.sets(x[:, :, P:OLD_D].reshape(shape), present)
        v = torch.cat([x[:, :, : self.cols], sets, x[:, :, OLD_D:]], dim=-1)
        start = z = self.project(v).clamp(-5, 5)
        for cross in self.cross:
            z = z + 0.5 * start * cross(z).clamp(-4.0, 4.0)
        hidden = torch.cat([z, self.mlp(v)], dim=-1)
        scores = self.out(hidden)
        # This smooth prior is weak near the cohort boundaries. The gate
        # uses only profile length and visible history popularity moments.
        hist = raw[:, 0, 0]
        short = torch.sigmoid(3.0 * (math.log(6.5) - hist))
        long = torch.sigmoid(3.0 * (hist - math.log(21.5)))
        prior = torch.stack([short, 1.0 - short - long, long], dim=-1)
        context = x[:, 0, [0, 2, 3]]
        mix = (0.75 * self.gate(context).tanh() + (prior + 0.18).log()).softmax(-1)
        base = (scores * mix[:, None, :]).sum(-1)
        if self.name in LINK_HEADS:
            return self.rival(hidden, base, links, silence)
        return base


class RivalMessages(nn.Module):
    """A small, bounded residual on the Fusion logit.

    Four links use the same function and the same scale. The input is
    permutation equivariant when the pointer columns are remapped with the
    candidates. A pointer is used to gather an embedding, never as a number.
    """

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 8), nn.Tanh())
        # 5 edge attributes, 3 score comparisons, local key, rival key and product.
        self.edge = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 10))
        self.mix = nn.Sequential(nn.Linear(8 + 8 + 3, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.normal_(self.mix[-1].weight, std=0.012)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, hidden, base, links, silence=None):
        if silence == "links":
            return base
        b, k = base.shape
        link = links.reshape(b, k, 4, 6)
        pos = link[..., 0].long()
        rho, shift, cosine, prior, reverse = link[..., 1:].unbind(-1)
        mask = rho != 0
        if silence == "signed":
            rho, shift, reverse = (
                torch.zeros_like(rho),
                torch.zeros_like(shift),
                torch.zeros_like(reverse),
            )
        # One simultaneous pass through the graph prevents feedback loops.
        key = self.context(hidden)
        q = key.unsqueeze(2).expand(-1, -1, 4, -1)
        batch = torch.arange(b, device=base.device)[:, None, None]
        other = key[batch, pos]
        score = base[batch, pos]
        here = base.unsqueeze(-1).expand_as(score)
        if silence == "neighbors":
            other, score = torch.zeros_like(other), torch.zeros_like(score)
        attrs = torch.stack(
            (
                torch.asinh(20 * rho),
                torch.asinh(30 * shift),
                torch.asinh(20 * cosine),
                torch.asinh(5 * prior),
                torch.asinh(30 * reverse),
                here / 3,
                score / 3,
                (score - here) / 2,
            ),
            -1,
        ).clamp(-6, 6)
        message = self.edge(torch.cat((attrs, q, other, q * other), -1))
        weight = message[..., 8].sigmoid() * mask.float()
        mass = weight.sum(2, keepdim=True)
        summary = (message[..., :8].tanh() * weight[..., None]).sum(2) / (1 + mass)
        signed = (message[..., 9].tanh() * weight).sum(2, keepdim=True) / (1 + mass)
        fields = torch.cat((key, summary, signed, mass.log1p(), mask.float().mean(2, keepdim=True)), 2)
        # Leave the original score exactly intact on isolated items.
        correction = self.mix(fields).squeeze(-1).tanh()
        return base + 1.25 * correction * (mass / (1 + mass)).squeeze(-1)


def learning_loss(name, scores, positive, ideal):
    """Decoupled softmax plus a bounded-mass LambdaRank-style logistic term.

    Rank positions reflect the complete list including other positives.
    The 48 highest current unlabelled scores are hard *alternatives*. A
    co-positive never enters this set. Use the same objective from step 1
    through validation. The DCG swap weights are detached as in LambdaRank.
    The top-20 cutoff and exact log discounts emphasize the first positions.
    """
    ce = rank_objective(scores, positive, ideal)
    if name not in PAIR_HEADS:
        return ce, ce.detach(), None
    with torch.no_grad():
        batch, k = scores.shape
        order = scores.detach().argsort(dim=1, descending=True, stable=True)
        pos = torch.arange(k, device=scores.device)[None, :].expand(batch, -1)
        ranks = torch.empty_like(order).scatter_(1, order, pos)
        discount = (ranks < 20).float() / torch.log2(2.0 + ranks.float())
        # Move all positive items past the tail only when sampling alternatives.
        # A row with <48 available alternatives gets masked padding.
        hard = (ranks + positive.long() * k).topk(min(48, k), dim=1, largest=False).indices
        row, col = positive.nonzero(as_tuple=True)
        neg = hard.index_select(0, row)
        alt = row[:, None]
        valid = ~positive[alt, neg]
        raw = (discount[row, col, None] - discount[alt, neg]).abs() * valid
        # Regularize the total mass per positive, especially at rank 1.
        # Denominator 1+mass cannot amplify insignificant swaps at the cutoff.
        weights = raw / ((1 + raw.sum(1, keepdim=True)) * ideal[row, None].clamp_min(1))
    gaps = scores[alt, neg] - scores[row, col, None]
    pair = (weights * F.softplus(gaps)).sum() / batch
    return ce + 0.35 * pair, ce.detach(), pair.detach()


@torch.no_grad()
def averaged_copy(model, window):
    """A sliding average of consecutive SGD/AdamW iterates at epoch ends.
    Keep normalization buffers fixed and the live optimizer on the raw model.
    """
    window.append({key: p.detach().cpu().clone() for key, p in model.named_parameters()})
    del window[:-3]
    result = copy.deepcopy(model)
    for key, p in result.named_parameters():
        p.copy_(torch.stack([w[key] for w in window]).mean(0))
    return result.eval()


def check_window(model, window, epoch):
    if len(window) != min(3, epoch):
        raise ValueError("Wrong averaging window")
    params = dict(model.named_parameters())
    for snap in window:
        if snap.keys() != params.keys():
            raise ValueError("Wrong window layout")
        for key, p in params.items():
            v = snap[key]
            if v.shape != p.shape or v.dtype != p.dtype or not torch.isfinite(v).all():
                raise ValueError("Damaged averaging checkpoint")


def rank_objective(scores, positive, ideal):
    """Decoupled softmax over every unlabelled alternative. Co-positives do
    not compete with one another. Scale by IDCG of the FULL hidden profile.
    """
    log_z = torch.logsumexp(scores.masked_fill(positive, -1.0e4), 1, keepdim=True)
    loss = (F.softplus(log_z - scores) * positive).sum(1)
    return (loss / ideal.clamp_min(1.0)).mean()


def normalizers(views):
    # Only out-of-fold training features. Same moments for every token slot
    # within a side keep the set reductions permutation invariant.
    total = np.zeros(D, np.float64)
    square = np.zeros_like(total)
    n = 0
    for q in views:
        for p in chunks(len(q["f"]), 256):
            v = np.asarray(q["f"][p, ::4, :D], dtype=np.float32).reshape(-1, D)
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
        probe_objective = validation_objective(
            a, val, train["labels"][ids], train["truth"][ids], train["history"][ids], model.name
        )
        matched = (train["history"][ids] > 0) & train["labels"][ids].any(1)
        objective = np.where(matched, probe_objective if probe_objective is not None else np.nan, np.nan)
        rows.append(np.stack((metric["ndcg20"], metric["recall20"], objective), axis=1))
    sample = np.concatenate(rows)
    return dict(
        train_probe_rows=len(sample),
        train_probe_loss=float(np.nanmean(sample[:, 2])) if np.isfinite(sample[:, 2]).any() else None,
        train_probe_ndcg20=float(sample[:, 0].mean()),
        train_probe_recall20=float(sample[:, 1].mean()),
    )


@torch.no_grad()
def validation_objective(a, val, labels, truth, hist, name):
    use = hist > 0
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
        total += float(learning_loss(name, score, y, ideal)[0]) * len(ix)
    return total / len(ids)


def rank_batches(views, rng, update_target):
    """Match optimizer exposure more closely on full-data challengers.
    Keep classic heads' original 64-row batching and seed stream exactly.
    The entire refit set is still seen in every epoch, once per example.
    """
    batches = []
    if update_target is None:
        for iq, train in enumerate(views):
            for sl in chunks(len(train["history"]), 1024):
                order = rng.permutation(np.arange(sl.start, sl.stop))
                batches.extend((iq, order[part]) for part in chunks(len(order), 64))
        return batches
    active = [np.flatnonzero((q["history"] > 0) & q["labels"].any(1)) for q in views]
    total = sum(map(len, active))
    if total == 0 or update_target <= 0:
        raise ValueError("Invalid refit batch budget")
    used = 0
    # Cumulative rounding gives each view its share of the update budget.
    # Cap the largest fit even if the input scale changes drastically.
    for iq, rows in enumerate(active):
        if not len(rows):
            continue
        target = round((used + len(rows)) * update_target / total) - round(used * update_target / total)
        count = min(len(rows), max(math.ceil(len(rows) / 128), target, 1))
        used += len(rows)
        # Local shuffles avoid random reads across a multi-GB mmap.
        shuffled = np.concatenate([rng.permutation(rows[sl]) for sl in chunks(len(rows), 1024)])
        batches.extend((iq, ix) for ix in np.array_split(shuffled, count))
    return batches


def fit_head(a, root, name, views, stats, seed, stop, rounds, update_target):
    """Stopping users never participate in blend selection. Save every epoch
    boundary so optimizer state and exact data order can be resumed.
    """
    best, latest = root / (name + "_best.pt"), root / (name + "_last.pt")
    seed_torch(seed, a.device)
    model = build_head(name, stats).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    first, best_ep, best_metric = 0, 0, -1.0
    history = []
    snapshot = None
    window = []
    average = name in AVERAGED
    eligible = min(5, rounds) if average else 1
    floor = min(7, rounds) if average else 1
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
            if average:
                window = saved["window"]
                check_window(model, window, first)
            save_state(best, snapshot)
        except Exception as exc:
            reuse_log(a, "V018", root.name, name + " optimizer", "restart " + type(exc).__name__)
            latest.replace(root / (name + "_" + uuid.uuid4().hex + ".bad"))
            return fit_head(a, root, name, views, stats, seed, stop, rounds, update_target)
        reuse_log(a, "V018", root.name, name + " epoch " + str(first))
        maybe_pause(a, "reuse", root.name)
    if stop is not None:
        q, ids = stop
        ys, counts = q["labels"][ids], q["truth"][ids]
        micro = float(ys.sum() / counts.sum())
    monitor_begin(a, name, best_metric if first >= eligible and stop is not None else None, eligible)
    for ep in range(first + 1, rounds + 1):
        if stop is not None and ep > floor and best_ep and ep - 1 - best_ep >= a.patience:
            break
        a.report["active"] = dict(phase="ranking", stage=root.name, head=name, epoch=ep, seed=seed)
        seed_torch(seed + ep, a.device)
        rng = np.random.default_rng(seed + ep)
        lr = 0.0025 * (0.5 ** ((ep - 1) // 5))
        opt.param_groups[0]["lr"] = lr
        model.train()
        initial = [p.detach().clone() for p in model.parameters()]
        total = torch.zeros((), device=a.device)
        count = 0
        gradients = []
        margin_sum = torch.zeros((), device=a.device)
        margin_n = torch.zeros((), device=a.device)
        components = torch.zeros(3, device=a.device)
        if name in LINK_HEADS:
            peer_start = [p.detach().clone() for p in model.rival.parameters()]
        # Local blocks bound within-batch reads on CPU and keep T4 memory
        # bounded. Cross-fitting folds are interleaved at every epoch.
        batches = rank_batches(views, rng, update_target)
        sequence = rng.permutation(len(batches))
        started = time.monotonic()
        for bi in sequence:
            iq, ix = batches[bi]
            tr = views[iq]
            # Zero-hit lists contribute no positive gradient. They remain in all ranking metrics.
            keep = (tr["history"][ix] > 0) & tr["labels"][ix].any(1)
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
            loss, ce, pair = learning_loss(name, score, y, ideal)
            components[0] += ce * len(ix)
            if pair is not None:
                components[1] += pair * len(ix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            gradients.append(norm.detach())
            with torch.no_grad():
                if name in LINK_HEADS:
                    # Measured after the global clipping step, before AdamW.
                    components[2] += sum(p.grad.square().sum() for p in model.rival.parameters()).sqrt()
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
            total_updates=len(gradients) + sum(h["updates"] for h in history),
            update_target=update_target,
            mean_batch_queries=count / len(gradients),
            grad_mean=float(gn.mean()),
            grad_max=float(gn.max()),
            clip_rate=float((gn > 3).float().mean()),
            train_margin=float(margin_sum / margin_n.clamp_min(1)),
            seconds=round(time.monotonic() - started, 2),
            checkpoint=best.name,
        )
        with torch.no_grad():
            energy = sum(v.square().sum() for v in initial)
            change = sum((v - p).square().sum() for v, p in zip(initial, model.parameters(), strict=True))
            row["relative_weight_change"] = float((change / energy.clamp_min(1e-12)).sqrt())
            row["parameter_delta_norm"] = float(change.sqrt())
            del initial
        row["ce_loss"] = float(components[0] / count)
        if name in PAIR_HEADS:
            row["pair_loss"] = float(components[1] / count)
        if name in LINK_HEADS:
            with torch.no_grad():
                change = sum(
                    (p - v).square().sum()
                    for p, v in zip(model.rival.parameters(), peer_start, strict=True)
                )
                energy = sum(v.square().sum() for v in peer_start)
                row["rival_change"] = float((change / energy.clamp_min(1e-12)).sqrt())
                row["rival_grad"] = float(components[2] / len(gradients))
        # Validation, the retained checkpoint and later predictions must
        # all refer to the same parameters. The optimizer is never averaged.
        evaluated = averaged_copy(model, window) if average else model
        row.update(averaged_epochs=len(window) if average else 1, eligible_for_stop=int(ep >= eligible))
        row.update(training_probe(evaluated, views, a))
        monitor_stop = False
        if stop is not None:
            val = predict(evaluated, q, a, ids)
            row["val_spread"] = float(val.std(1).mean())
            row["val_margin"] = float(
                ((val - val.mean(1, keepdims=True)) * ys).sum() / max(1, int(ys.sum()))
            )
            metric = rank_metrics(ys, counts, val)
            if average:
                # Matched epoch, same users. Raw parameters are diagnostic
                # only. Keep all decisions tied to the averaged checkpoint.
                live = predict(model, q, a, ids)
                raw_metric = rank_metrics(ys, counts, live)["ndcg20"]
                row.update(
                    raw_inner_ndcg20=float(raw_metric.mean()),
                    averaging_gain=float((metric["ndcg20"] - raw_metric).mean()),
                )
            row.update(
                inner_gain5=float(metric["ndcg_from_1_5"].mean()),
                inner_gain6_20=float(metric["ndcg_from_6_20"].mean()),
            )
            hv = q["history"][ids]
            row["validation_objective"] = validation_objective(a, val, ys, counts, hv, name)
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
            row.update(inner_ndcg20=m, inner_recall20=r, step=a.step, validation_users=len(ids))
            if ep >= eligible and record.get("is_best"):
                save_state(
                    root / "monitor_best.pt", dict(model=evaluated.state_dict(), head=name, epoch=ep)
                )
        else:
            m = float(ep)
        # Until the first eligible epoch a snapshot is provisional for
        # recovery only. The first eligible epoch always supersedes it.
        if m > best_metric or ep <= eligible:
            best_ep, best_metric = ep, m
            snapshot = dict(
                epoch=ep,
                model={k: v.detach().cpu().clone() for k, v in evaluated.state_dict().items()},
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
                window=window,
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
        write_json(a.output / "v018_metrics.json", a.report)
        if ep == 1 or ep % 3 == 0 or ep == rounds:
            update_fit_reports(a)
            preview_feedback(a)
        make_inventory(a)
        if monitor_stop and ep >= floor:
            break
    monitor_end(a)
    saved = load_state(best)
    if saved["head"] != name or saved["epoch"] != best_ep:
        raise ValueError("Best checkpoint mismatch")
    model.load_state_dict(saved["model"])
    return model.eval(), dict(epoch=best_ep, curve=history, checkpoint=best.name)


# Score scale: center at the 20th score, divide by the top-100 dispersion
# of that head on the production union. This stage never uses labels.
# Alternatives are fixed, deliberately correlated and conservative.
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


def mean_seeds(family):
    return {h: 1.0 / len(family) for h in family}


def mixture(*parts):
    answer = {}
    for family, share in parts:
        for h in family:
            if h in answer or h not in HEADS or share <= 0:
                raise ValueError("Invalid family mixture")
            answer[h] = share / len(family)
    if not math.isclose(sum(answer.values()), 1):
        raise ValueError("Recipe weight sum")
    return answer


BAG = mean_seeds(CLASSIC)
REFERENCE = mean_seeds(FUSION)
# An explicit reference share in each candidate limits extrapolation.
CHALLENGERS = ("smoothed", "top_weighted", "contextual", "balanced")
NEW_RECIPES = {
    "full_mean": REFERENCE,
    "smoothed": mixture((FUSION, 0.35), (SMOOTH, 0.65)),
    "top_weighted": mixture((FUSION, 0.40), (LAMBDA, 0.60)),
    "contextual": mixture((FUSION, 0.40), (RIVAL, 0.60)),
    "balanced": mixture((FUSION, 0.40), (LAMBDA, 0.20), (RIVAL, 0.20), (RIVAL_CE, 0.20)),
    "bag": BAG,
    "smooth_mean": mean_seeds(SMOOTH),
    "lambda_mean": mean_seeds(LAMBDA),
    "rival_mean": mean_seeds(RIVAL),
    "rival_ce_mean": mean_seeds(RIVAL_CE),
}
RULE = (
    "Screen four fixed blends against three-seed Fusion. Require four of five positive user blocks, "
    "a net gain exceeding one paired standard error and no material top-five or history regression. "
    "Only the screen winner may challenge Fusion on disjoint users with freshly rebuilt graph features. "
    "No retries on the check group. Correlated users and multiple comparisons preclude a significance claim."
)


def selection_groups(hist):
    return (hist <= 5, (hist >= 6) & (hist <= 20), hist > 20)


def reserve_check(tune, selection, seed):
    """Stratify before looking at ranker results. All reserved users were
    excluded from ranking supervision and from the stopping probes.
    """
    rng = np.random.default_rng(seed + 2831)
    screen, check = [], []
    for mask in selection_groups(tune["history"][selection]):
        group = rng.permutation(selection[mask])
        n = round(0.60 * len(group))
        screen.extend(group[:n])
        check.extend(group[n:])
    left, right = np.asarray(screen, np.int64), np.asarray(check, np.int64)
    if (
        min(len(left), len(right)) < 2
        or np.intersect1d(left, right).size
        or not np.array_equal(np.sort(np.r_[left, right]), np.sort(selection))
    ):
        raise ValueError("Invalid disjoint selection blocks")
    return left, right


def choose_recipe(q, ids, predictions, seed):
    """Use screening labels only. Verify one winner separately below."""
    y, truth, hist = q["labels"][ids], q["truth"][ids], q["history"][ids]
    groups = selection_groups(hist)
    rng = np.random.default_rng(seed + 151)
    folds = [[] for _ in range(5)]
    for group in groups:
        for j, part in enumerate(np.array_split(rng.permutation(np.flatnonzero(group)), 5)):
            folds[j].extend(part)

    def measure(w):
        return rank_metrics(y, truth, blend(predictions, w, y.shape[1]))

    baseline = measure(REFERENCE)
    best, highest, trials = "full_mean", 0.0, {}
    for name, weights in NEW_RECIPES.items():
        stats = measure(weights)
        gain = stats["ndcg20"] - baseline["ndcg20"]
        top5 = float((stats["ndcg_from_1_5"] - baseline["ndcg_from_1_5"]).mean())
        se = float(gain.std(ddof=1) / np.sqrt(len(ids)))
        gains = [float(gain[g].mean()) if g.any() else None for g in groups]
        blocks = [float(gain[f].mean()) if f else 0.0 for f in folds]
        adjusted = float(gain.mean() - se)
        reject = []
        if name in CHALLENGERS:
            if adjusted <= 0:
                reject.append("paired margin")
            if sum(x > 0 for x in blocks) < 4:
                reject.append("block instability")
            if top5 < -0.00010:
                reject.append("top-five safeguard")
            if any(x is None or x < -m for x, m in zip(gains, (0.002, 0.00075, 0.001), strict=True)):
                reject.append("history safeguard")
            if not reject and adjusted > highest:
                best, highest = name, adjusted
        elif name != "full_mean":
            reject.append("diagnostic only")
        trials[name] = dict(
            weights=weights,
            ndcg20=float(stats["ndcg20"].mean()),
            recall20=float(stats["recall20"].mean()),
            mean_delta=float(gain.mean()),
            top5=top5,
            se=se,
            adjusted=adjusted,
            block_deltas=blocks,
            cohort_deltas=gains,
            reject=reject,
        )
    for name, t in trials.items():
        t["screen_winner"] = name == best
        if name in CHALLENGERS and name != best and not t["reject"]:
            t["reject"].append("lower adjusted gain")
    return dict(
        winner="full_mean",
        weights=REFERENCE,
        rule=RULE,
        reference="full_mean",
        screen_winner=best,
        users=len(ids),
        trials=trials,
        heads={
            n: diag_summary(rank_metrics(y, truth, z), np.ones(len(ids), bool))
            for n, z in predictions.items()
        },
    )


def verify_recipe(a, selection, models, visible, held, users, seed, tag):
    """Verify at most one nominated challenger with a lower-rate mask.

    Thin only the edges withheld from these reserved users. Edges released
    as context here stay absent from every ranking fit and selection model.
    No newly hidden edge can have leaked into the training graph. This
    graph is used only for verification. Never try a second candidate.
    """
    candidate = selection["screen_winner"]
    if candidate == "full_mean":
        selection["verification"] = "reference retained by screening"
        return None
    rng = np.random.default_rng(seed + 725)
    reveal = np.zeros(held.nnz, bool)
    for u in users:
        lo, hi = held.indptr[u : u + 2]
        reveal[lo:hi] = rng.random(hi - lo) < 0.40
    still_hidden, released = partition(held, reveal)
    augmented = (visible + released).tocsr()
    augmented.sort_indices()
    if augmented.multiply(still_hidden).nnz or augmented.nnz != visible.nnz + released.nnz:
        raise RuntimeError("Revealed and hidden sets overlap")
    check = first_eligible(still_hidden, users)
    trial = selection["trials"][candidate]
    trial.update(check_users=len(check))
    if len(check) < 10:
        trial["reject"].append("verification failed")
        selection["verification"] = "too few eligible users"
        return None
    q = view(a, tag, augmented, check, still_hidden, seed + 391)
    names = set(trial["weights"]) | set(REFERENCE)
    scores = {name: predict(models[name], q, a) for name in HEADS if name in names}

    def metric(weights):
        return rank_metrics(q["labels"], q["truth"], blend(scores, weights, a.pool_size))

    ref = metric(REFERENCE)
    new = metric(trial["weights"])
    delta = new["ndcg20"] - ref["ndcg20"]
    gain = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    top = float((new["ndcg_from_1_5"] - ref["ndcg_from_1_5"]).mean())
    cohort = [float(delta[g].mean()) if g.any() else None for g in selection_groups(q["history"])]
    trial.update(check_delta=gain, check_se=se, check_top5=top, check_cohort_deltas=cohort)
    selection["check"] = dict(
        reference=float(ref["ndcg20"].mean()),
        challenger=float(new["ndcg20"].mean()),
        users=len(check),
        released=int(released.nnz),
        graph=graph_info(augmented, check),
    )
    passed = (
        gain > se
        and top >= -0.0001
        and all(x is not None and x >= -m for x, m in zip(cohort, (0.0025, 0.001, 0.0015), strict=True))
    )
    if passed:
        selection.update(winner=candidate, weights=trial["weights"], verification="passed")
        selection["trials"]["full_mean"]["reject"].append("lower adjusted gain")
    else:
        trial["reject"].append("verification failed")
        selection["verification"] = "failed, fallback to Fusion"
    return tag


def build_head(name, stats=None):
    if name not in HEADS:
        raise ValueError("Unknown head")
    if stats is None:
        stats = torch.zeros(D), torch.ones(D)
    size = D if name in EXTENDED else OLD_D
    return Ranker(name, *(t[:size].clone() for t in stats))


def model_seed(name, seed):
    return seed + (131 if name.endswith("_b") else 277 if name.endswith("_c") else 0)


def verify_head(a, root, name, detail):
    expected = name + "_best.pt"
    if detail["checkpoint"] != expected:
        raise ValueError("Unexpected checkpoint name")
    if "sha256" in detail and file_sha(root / expected) != detail["sha256"]:
        raise ValueError("Model digest changed")
    saved = load_state(root / expected)
    if saved["head"] != name or saved["epoch"] != detail["epoch"] or not 1 <= saved["epoch"] <= a.epochs:
        raise ValueError("Model or epoch mismatch")
    model = build_head(name)
    finite_state(model, saved["model"])
    return model.to(a.device).eval()


def save_done(root, name, detail):
    path = root / (name + "_best.pt")
    detail["sha256"] = file_sha(path)
    write_json(root / (name + "_done.json"), detail)


def available_heads(a, root, stage_key, heads, locked):
    """Skip each verified model independently, including interrupted stages."""
    sources = [(root, "V018", None)]
    sources.extend(original_heads(a, root, stage_key, heads))
    for old, run, version in a.previous:
        src = old / root.name
        try:
            key = read_json(src / "identity.json")
            old_lock = key["locked"]
            # Refitting a head uses only its own epoch budget, never the blend weights.
            if (locked is None) != (old_lock is None):
                continue
            if key != dict(
                stage_key,
                run=run,
                locked=old_lock,
                features=V15_FEATURES if version == "V015" else OLD_FEATURES,
            ):
                continue
            previous_fits = old_fits(src, key, version)
            if previous_fits:
                sources.append((src, version, previous_fits))
        except (KeyError, ValueError, TypeError, OSError):
            continue
    models, details = {}, {}
    for name in heads:
        for src, version, fits in sources:
            if fits is not None and (
                name not in fits
                or (root / (name + "_last.pt")).is_file()
                or (version in ORIGINAL_SOURCES and name not in V16_HEADS)
                or (version not in ORIGINAL_SOURCES and name not in CLASSIC)
                or (version == "V014" and name != "stable")
            ):
                continue
            marker = src / (name + "_done.json")
            if fits is None and not marker.is_file():
                continue
            try:
                detail = read_json(marker) if fits is None else dict(fits[name])
                if detail.get("seed", model_seed(name, stage_key["seed"])) != model_seed(
                    name, stage_key["seed"]
                ):
                    raise ValueError("Wrong initialization seed")
                if locked is not None and detail["epoch"] != locked["epochs"][name]:
                    raise ValueError("Locked epoch differs")
                model = verify_head(a, src, name, detail)
                if fits is not None:
                    # No previous optimizer state or old selection result enters V018.
                    detail = dict(
                        checkpoint=name + "_best.pt",
                        epoch=detail["epoch"],
                        curve=detail["curve"],
                        origin=version + " via " + str(detail.get("origin", "original")),
                        seed=model_seed(name, stage_key["seed"]),
                    )
                    if version in ORIGINAL_SOURCES and "data" in fits[name]:
                        detail["data"] = fits[name]["data"]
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
        a.report.setdefault("fit_log", {}).setdefault(root.name, {}).update(details)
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
    x = np.asarray(q["f"][::8, :width:8, :D], np.float32).reshape(-1, D)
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
            telemetry = "historical V014 curve without all recent diagnostics"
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


def validate_recipe(info, prefix):
    """Reject inconsistent decisions, including partial local restores."""
    recipe, selection = info["recipe"], info["selection"]
    name = recipe["name"]
    if (
        selection["winner"] != name
        or recipe["weights"] != NEW_RECIPES[name]
        or selection["weights"] != recipe["weights"]
        or selection["reference"] != "full_mean"
    ):
        raise ValueError("Inconsistent blend identity")
    if name != "full_mean":
        trial = selection["trials"][name]
        if (
            name not in CHALLENGERS
            or selection["screen_winner"] != name
            or selection.get("verification") != "passed"
            or trial["reject"]
            or not trial["check_delta"] > trial["check_se"]
            or trial["check_users"] < 10
        ):
            raise ValueError("Unverified challenger")
    if prefix == "primary":
        comparison = "contextual" if name == "full_mean" else "full_mean"
        if recipe["alternative"] != comparison or recipe["challenger"] != NEW_RECIPES[comparison]:
            raise ValueError("Unexpected alternate blend")
    for h in EXTENDED:
        curve = info["fits"][h]["curve"]
        expected = int(round(np.median([r["updates"] for r in curve])))
        if recipe["update_targets"][h] != expected or expected <= 0:
            raise ValueError("Unexpected refit update budget")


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
    heads = (
        HEADS
        if locked is None
        else tuple(h for h in HEADS if h in locked["weights"] or h in locked.get("challenger", {}))
    )
    commit = root / "complete.json"
    if commit.exists():
        try:
            info = read_json(commit)
            if info["graph"] != stage_key["graph"] or info["seed"] != seed:
                raise ValueError("Model graph differs")
            if locked is not None and info["recipe"] != locked:
                raise ValueError("Locked recipe differs")
            if locked is None:
                validate_recipe(info, prefix)
            if any(info["recipe"]["epochs"][h] != info["fits"][h]["epoch"] for h in heads):
                raise ValueError("Changed epoch")
            valid_views = {prefix + "_inner", prefix + "_check"} | {
                f"{prefix}_pass{j}_fold{k}" for j in range(1, a.passes + 1) for k in (1, 2)
            }
            if not set(info["views"]) <= valid_views:
                raise ValueError("Unexpected stage name")
            models = load_heads(a, root, info, heads)
        except Exception as exc:
            reuse_log(a, "V018", name, "stage", "recheck heads " + type(exc).__name__)
            commit.replace(root / ("incomplete_" + uuid.uuid4().hex + ".json"))
        else:
            for tag in info["views"]:
                meta = a.root / tag / "committed.json"
                if meta.is_file():
                    a.report["stages"][tag] = dict(read_json(meta), restored=True)
            record_stage(a, name, dict(info, restored=True))
            retire(a, info["views"])
            reuse_log(a, "V018", name, "all models")
            maybe_pause(a, "reuse", name)
            return models, info
    started = time.monotonic()
    models, fits = available_heads(a, root, stage_key, heads, locked)
    info = dict(seed=seed, graph=stage_key["graph"], fits=fits)
    stop = None
    if locked is None:
        tr, y, users, allowed, st, sel = tune_graph(graph, target, seed + 10)
        tune = view(a, prefix + "_inner", tr, users, y, seed + 200, probe_rows=st)
        sel, reserved = reserve_check(tune, sel, seed)
        check_users = users[reserved]
        if np.intersect1d(users[st], np.r_[users[sel], check_users]).size or allowed[check_users].any():
            raise ValueError("Verification user overlap")
        info["stopping"] = graph_info(tr, users[st])
        info["blending"] = graph_info(tr, users[sel])
        info["reserved"] = graph_info(tr, check_users)
        info["cohort_signatures"] = dict(
            stop=user_hash(users[st]), blend=user_hash(users[sel]), check=user_hash(check_users)
        )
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
        audit_file = root / "training_audit.json"
        write_json(audit_file, {k: info[k] for k in ("training_support", "distribution_audit")})
        for h in heads:
            if h in models:
                continue
            rounds = a.epochs if locked is None else int(locked["epochs"][h])
            hseed = model_seed(h, seed)
            update_target = locked["update_targets"].get(h) if locked is not None else None
            model, detail = fit_head(a, root, h, views, stats, hseed, stop, rounds, update_target)
            detail.update(
                seed=hseed,
                origin="trained",
                data="standard passes",
            )
            save_done(root, h, detail)
            info["fits"][h] = detail
            models[h] = model
            a.report.setdefault("fit_log", {}).setdefault(name, {})[h] = detail
            update_fit_reports(a)
            preview_feedback(a)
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
                        reuse_log(a, "V018", tag, "metadata", "summary unavailable")
        with contextlib.suppress(OSError, KeyError, TypeError, ValueError):
            audit = read_json(root / "training_audit.json")
            for field in ("training_support", "distribution_audit"):
                info[field] = audit[field]
    if locked is None:
        names.append(prefix + "_inner")
        preds = {h: predict(models[h], tune, a, sel) for h in heads}
        selection = choose_recipe(tune, sel, preds, seed + 720)
        stop = None
        del tune, preds
        views.clear()
        clear(a)
        # Verification has no access to the outer graph's held-out edges.
        # The screen is complete, and no alternate candidate gets a retry.
        checked = verify_recipe(a, selection, models, tr, y, check_users, seed + 810, prefix + "_check")
        if checked is not None:
            names.append(checked)
        info["selection"] = selection
        info["recipe"] = dict(
            name=selection["winner"],
            weights=selection["weights"],
            epochs={h: fits[h]["epoch"] for h in heads},
        )
        recipe = info["recipe"]
        recipe["update_targets"] = {
            h: int(round(np.median([r["updates"] for r in fits[h]["curve"]]))) for h in EXTENDED
        }
        if prefix == "primary":
            # A predeclared secondary output, never chosen on outer scores.
            alternative = "contextual" if selection["winner"] == "full_mean" else "full_mean"
            recipe["alternative"] = alternative
            recipe["challenger"] = dict(NEW_RECIPES[alternative])
        validate_recipe(info, prefix)
        log(prefix, "inner selection", selection["winner"], selection["verification"], info["recipe"])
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
        for name, weights in NEW_RECIPES.items():
            scores[name] = blend(scores, weights, a.pool_size)
        # Evaluate the locked primary mixture even if the independent
        # confirmation run selects a different blend. Fits are mask-specific.
        locked = a.report["locked_for_submission"]
        if locked["weights"] != NEW_RECIPES[locked["name"]]:
            raise RuntimeError("Unexpected locked blend")
        scores["deployed"] = scores[locked["name"]].copy()
    cold = q["history"] == 0
    for s in scores.values():
        s[cold] = q["f"][cold, :, 1]
        if not np.isfinite(s).all():
            raise ArithmeticError("Invalid final score")
    return scores


@torch.no_grad()
def perturbation_report(a, q, models, predictions):
    """Hold the ranker and production pool fixed. Silence one feature family
    with its training mean. Removing signed attributes preserves the four
    links chosen by absolute partial similarity. Removing neighboring scores
    and keys preserves the edge attributes. Sensitivities are non-additive.
    """
    k = a.pool_size
    y = q["labels"][:, :k]
    truth = q["truth"]
    hist = q["history"]
    report = {}
    for head in ("fusion", "rival", "rival_ce"):
        model = models[head]
        full = rank_metrics(y, truth, predictions[head][:, :k])["ndcg20"]
        model.eval()
        tests = dict(BLOCKS)
        if head in LINK_HEADS:
            tests.update(links=None, signed=None, neighbors=None)
        # Transfer only the production prefix once for every test in
        # this batch. An intervention cannot mutate input for later tests.
        alterations = {tag: np.empty(y.shape, np.float32) for tag in tests}
        for part in chunks(len(hist), 64):
            raw = torch.from_numpy(np.array(q["f"][part, :k], copy=True, order="C")).to(a.device).float()
            if part.start == 0:
                # The audit union can be twice as wide. A production
                # candidate may never depend on an anchor from that tail.
                probe = model(raw).cpu().numpy()
                warm = hist[part] > 0
                if not np.allclose(
                    probe[warm], predictions[head][part, :k][warm], rtol=0.0002, atol=0.0002
                ):
                    raise ArithmeticError("Production and audit scoring disagree")
            for tag, block in tests.items():
                if block is None:
                    score = model(raw, silence=tag)
                else:
                    altered = raw.clone()
                    altered[:, :, block] = model.mu[block]
                    score = model(altered)
                alterations[tag][part] = score.cpu().numpy()
        for tag, altered in alterations.items():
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


def write_submission(a, x, q, scores, names, items, target, role):
    """Deterministic, atomic, checked again after serializing."""
    if not np.array_equal(target, q["users"]) or len(names) != len(target):
        raise ValueError("Test rows are out of order")
    path = a.output / ("submission_v018.csv" if role == "selected" else "submission_v018_challenger.csv")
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
    for name in ("selected", "deployed", "stable", "fusion", "rival", "lambda", *NEW_RECIPES):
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
    """Compare frozen scores at fixed widths. Shortlist production width is fixed before fitting."""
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
        if a == "selected" and b in ("bag", "full_mean", "rival_mean", "lambda_mean", "stable"):
            user.update({key + "_" + field: v for field, v in change.items()})
        return paired[key]["all"]

    for head in predictions:
        ordered = rerank(head, pools["joint"])
        record(head, np.take_along_axis(y, ordered, axis=1), ordered)
        del ordered
    for head in predictions:
        for ref in ("bag", "stable", "full_mean"):
            if head != ref:
                contrast(head, ref)
    for smooth, lam, rival, ce, ref in zip(SMOOTH, LAMBDA, RIVAL, RIVAL_CE, FUSION, strict=True):
        contrast(smooth, ref)
        contrast(lam, smooth)
        contrast(rival, lam)
        contrast(rival, ce)
        contrast(ce, smooth)
    contrast("lambda_mean", "smooth_mean")
    contrast("rival_mean", "lambda_mean")
    contrast("rival_mean", "rival_ce_mean")
    contrast("rival_ce_mean", "smooth_mean")
    contrast("selected", "rival_mean")
    contrast("selected", "lambda_mean")
    exposure_report(folder, q, top, groups)
    raw = {}
    for j, source in enumerate(SOURCE_NAMES):
        key = "raw_" + str(source)
        record(key, q["source_hits"][:, j, :20])
        raw[str(source)] = models[key]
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
        delta = paired.get(row["model"] + "_vs_bag")
        if delta:
            row["vs_bag"] = delta[row["history"]]["delta"]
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
    write_json(a.output / "v018_metrics.json", report)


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
        for name in (*HEADS, *NEW_RECIPES, "selected", "deployed"):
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
            elif name == "deployed":
                key = a.report["locked_for_submission"]["name"]
                row["inner_blend_ndcg20"] = selection["trials"][key]["ndcg20"]
            else:
                trial = selection
                row["inner_blend_ndcg20"] = trial["trials"][trial["winner"]]["ndcg20"]
            for ref in ("stable", "bag", "full_mean", "fusion"):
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


def stage_plots(a):
    """Headless per-model curves from committed stages, with one epoch axis per row."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
    except (ImportError, OSError):
        return []

    ink, muted, line = "#172D43", "#536A7C", "#DAE4EA"
    panels = [
        ("train_loss", "Training loss", "#285F98"),
        ("validation_objective", "Validation loss", "#7857A4"),
        ("inner_ndcg20", "Inner NDCG@20", "#007A71"),
        ("grad_mean", "Mean gradient norm", "#426478"),
        ("clip_rate", "Clipped updates", "#AD5719"),
    ]
    stages = (
        ("primary_models", "Primary training"),
        ("refit_models", "Submission refit"),
        ("confirm_models", "Confirmation training"),
    )
    dest = a.output / "curves"
    paths = []
    # Packaging is repeated after each major stage. Keep only a reference
    # to completed stages already rendered in this invocation.
    if not hasattr(a, "_curve_cache"):
        a._curve_cache = {}

    def number(value):
        try:
            x = float(value)
        except (TypeError, ValueError, OverflowError):
            return float("nan")
        return x if math.isfinite(x) else float("nan")

    def label(key, value):
        if key == "clip_rate":
            return f"{100 * value:.2f}%"
        return f"{value:.5f}" if key == "inner_ndcg20" else f"{value:.4f}"

    def render(stage, title, refit, rows, page, count, tmp):
        metrics = [panels[0], *panels[3:]] if refit else panels
        left, cell, header, row_height = 2.20, 2.78, 1.32, 1.25
        w = left + len(metrics) * cell + 0.12
        h = header + len(rows) * row_height + 0.54
        fig = Figure(figsize=(w, h), dpi=112, facecolor="white", layout="none")
        canvas = FigureCanvasAgg(fig)

        def text(x, y, message, size=9, color=muted, bold=False, align="left"):
            fig.text(
                x / w,
                1 - y / h,
                message,
                color=color,
                fontsize=size,
                fontfamily="DejaVu Sans",
                weight="bold" if bold else "normal",
                ha=align,
                va="center",
            )

        def divider(y):
            fig.add_artist(
                Line2D(
                    [0.18 / w, 1 - 0.18 / w],
                    [1 - y / h] * 2,
                    transform=fig.transFigure,
                    linewidth=0.75,
                    color=line,
                )
            )

        text(0.20, 0.31, title, 16, ink, True)
        text(w - 0.20, 0.31, f"V018   /   {page} of {count}", 10, ink, True, "right")
        if refit:
            text(
                0.20,
                0.68,
                "Epoch counts were fixed before refitting. The highlighted dot marks the final epoch.",
                9,
            )
        else:
            text(
                0.20,
                0.68,
                "Each highlighted dot marks the chosen epoch. Validation uses the inner stopping users. "
                "Training and validation losses use different samples and scales.",
                9,
            )
        text(0.20, 1.09, "Model", 10, ink, True)
        for j, (_, heading, color) in enumerate(metrics):
            text(left + cell * j + 0.05, 1.09, heading, 10, color, True)

        for i, (name, fit) in enumerate(rows):
            y = header + i * row_height
            divider(y)
            history = fit.get("curve") or []
            chosen = fit.get("epoch")
            origin = str(fit.get("origin") or "Unknown origin")
            if origin == "trained":
                origin = "Trained"
            elif origin.upper().startswith("V01"):
                origin = "Imported " + origin
            limited = stage.get("health", {}).get(name, {}).get("missing")
            if limited or not any(r.get("grad_mean") is not None for r in history):
                origin += " · partial log"
            text(0.20, y + 0.27, name, 10, ink, True)
            text(0.20, y + 0.54, origin, 8)
            text(0.20, y + 0.79, f"Seed {fit.get('seed', '–')}", 8)
            text(0.20, y + 1.02, f"Chosen epoch {chosen or '–'}", 8, ink, True)
            # Break the line if an intermediate epoch is missing.
            by_epoch = {r["epoch"]: r for r in history if isinstance(r.get("epoch"), int)}
            end = max(by_epoch, default=1)
            epochs = list(range(1, end + 1))
            for j, (key, _, color) in enumerate(metrics):
                x = left + j * cell
                values = [number(by_epoch.get(e, {}).get(key)) for e in epochs]
                available = [v for v in values if math.isfinite(v)]
                if not available:
                    text(x + cell / 2, y + 0.62, "Not recorded", 9, muted, False, "center")
                    continue
                lo, hi = min(available), max(available)
                pad = max((hi - lo) * 0.19, 1e-6)
                ax = fig.add_axes(
                    [(x + 0.08) / w, 1 - (y + 0.92) / h, (cell - 0.32) / w, 0.56 / h], facecolor="#F5F8FA"
                )
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.grid(False)
                ax.set_xlim(0.6, end + 0.4)
                ax.set_ylim(lo - pad, hi + pad)
                ax.set_yticks([])
                ticks = sorted({1, end} | ({chosen} if chosen in by_epoch else set()))
                ax.set_xticks(ticks, labels=[str(e) for e in ticks])
                ax.tick_params(axis="x", length=0, pad=3, colors=muted, labelsize=8)
                ax.plot(epochs, values, color=color, linewidth=1.55, marker="o", markersize=2.6)
                value = number(by_epoch.get(chosen, {}).get(key))
                if math.isfinite(value):
                    ax.axvline(chosen, color=color, alpha=0.3, linewidth=1.0)
                    ax.scatter(
                        [chosen], [value], color=color, s=42, edgecolors="white", linewidths=1.1, zorder=3
                    )
                extent = label(key, lo) if lo == hi else f"{label(key, lo)} – {label(key, hi)}"
                text(x + 0.08, y + 0.20, extent, 7.7)
                if math.isfinite(value):
                    text(x + cell - 0.24, y + 0.20, label(key, value), 9, color, True, "right")
        divider(h - 0.54)
        text(
            0.20,
            h - 0.27,
            "Horizontal axis shows epochs. Each plot lists the observed range and the "
            "chosen value in bold. Gradient norms precede clipping.",
            8,
        )
        canvas.print_png(str(tmp))
        fig.clear()

    for tag, title in stages:
        stage = a.report.get("stages", {}).get(tag) or {}
        fits = list((stage.get("fits") or {}).items())
        count = (len(fits) + 5) // 6
        for ix in range(count):
            path = dest / f"{tag}_{ix + 1:02d}.png"
            if a._curve_cache.get(path) is not stage or not path.is_file():
                tmp = path.with_suffix(".part")
                try:
                    dest.mkdir(exist_ok=True, parents=True)
                    render(
                        stage, title, tag == "refit_models", fits[6 * ix : 6 * ix + 6], ix + 1, count, tmp
                    )
                    tmp.replace(path)
                    a._curve_cache[path] = stage
                except Exception as exc:
                    # An optional chart must never block a checkpoint or submission.
                    print("[V018] Skipping curve page", path.name, type(exc).__name__, flush=True)
                    continue
            paths.append(path)
    return paths


FIT_HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fit explorer · RecSys</title>
<style>
:root{--navy:#142d3d;--soft:#587083;--line:#dae3e9;--accent:#00786b;--warm:#97560a;--bg:#f3f6f8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);font:14px/1.48 system-ui,sans-serif;color:var(--navy);font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}button,select,input{font:inherit;color:inherit;cursor:pointer}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #0d9387}header{display:flex;align-items:center;gap:17px;padding:18px 3vw;background:var(--navy);color:white}
header b{color:#a6f1e2;font-weight:650;letter-spacing:1.2px}h1{font-size:21px;letter-spacing:-.6px}header span{margin-left:auto;font-size:13px;color:#d8e6ed}nav{display:flex;gap:6px;flex-wrap:wrap;background:white;border-bottom:1px solid var(--line);padding:0 3vw}
nav button{background:transparent;border:0;border-bottom:3px solid transparent;color:var(--soft);padding:13px 15px;font-weight:600}
nav button.on{border-color:var(--accent);color:var(--accent)}
section{max-width:1610px;margin:22px auto;padding:0 3vw}#grid{display:grid;grid-template-columns:255px minmax(0,1fr);gap:21px}
aside,article,details,.box{background:white;border:1px solid var(--line);border-radius:12px}
aside{overflow:hidden;align-self:start;padding:16px 12px}label,.tag{display:block;font-weight:680;font-size:11px;text-transform:uppercase;color:var(--soft);letter-spacing:.8px;margin:0 0 6px}
select,input{width:100%;background:white;border:1px solid #bfcdd6;border-radius:7px;padding:9px 7px;font-size:13px;margin-bottom:13px}
#list{max-height:62vh;overflow:auto}#list button{align-items:center;display:flex;justify-content:space-between;border:0;background:white;border-radius:7px;width:100%;padding:11px 9px;text-align:left;overflow-wrap:anywhere;gap:4px}
#list button:hover,tr.pick:hover{background:#f4faf9}#list button.on{background:#d9f2ec;color:#00675e;font-weight:660}
#list small{font-size:11px;line-height:1.1;color:var(--soft);white-space:nowrap}
#list .warn{color:var(--warm)}#count{color:var(--soft);font-size:12px;padding:0 6px 8px}h2{font-size:26px;letter-spacing:-.8px;overflow-wrap:anywhere}h3{font-size:14px;font-weight:640}
main{min-width:0}.box,article{padding:17px 19px}.hero{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px}
.badge{border-radius:20px;background:#e5f1ef;color:var(--accent);padding:4px 10px;font-size:12px;font-weight:650}.warn{color:var(--warm)}.badge.warn,.notice{background:#fff2d9}
.muted,.note{color:var(--soft);font-size:13px}.note{margin-top:10px;max-width:100ch}.notice{color:#815010;padding:11px 15px;border-radius:8px;font-size:13px;margin-top:13px}
.stats,.charts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:14px 0}.stats>div{background:white;border:1px solid var(--line);border-radius:10px;padding:12px 15px}
.stats strong{font-size:21px;font-weight:650}.stats small{font-size:12px;color:var(--soft);display:block;margin-bottom:4px}
.charts{grid-template-columns:repeat(2,minmax(0,1fr))}.cap{display:flex;justify-content:space-between;align-items:center;gap:10px}.cap b{font-size:14px}
figure{margin:0}svg{display:block;width:100%;overflow:visible}svg text{font:12px system-ui,sans-serif;fill:#587083}figcaption{font-size:12px;color:var(--soft)}
.scroll{overflow:auto;max-height:66vh;margin-top:13px;border-radius:6px}table{width:100%;border-collapse:separate;border-spacing:0;font-size:12.5px;white-space:nowrap}td,th{padding:9px 12px;text-align:right;border-bottom:1px solid #e2e9ed;background:white}th{font-weight:620;background:#f0f4f7;position:sticky;top:0;z-index:2}th:first-child,td:first-child{text-align:left;position:sticky;left:0;z-index:1}th:first-child{z-index:3}tr.kept td{background:#e3f5ef}tr.pick{cursor:pointer}tr.pick:hover td{background:#f1fbf8}tr:hover td{color:#00675e}summary{padding:13px 19px;font-weight:600;cursor:pointer}details .scroll{margin:0 13px 14px}details{margin-bottom:12px}#all select{width:auto;margin:10px 6px 0 0;max-width:100%}
#warnings:empty{display:none}footer{padding:0 3vw 20px;font-size:12px;color:#627789}
@media(max-width:1000px){#grid{grid-template-columns:210px minmax(0,1fr);gap:13px}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.charts{grid-template-columns:1fr}}
@media(max-width:700px){header{gap:8px;flex-wrap:wrap}header span{font-size:11px}h1{font-size:17px}#grid{grid-template-columns:minmax(0,1fr)}#list{max-height:155px}nav button{padding:10px 7px;font-size:13px}h2{font-size:22px}.box,article{padding:13px}.stats>div{padding:10px}.stats strong{font-size:18px}}
</style>
<header><b id="version"></b><h1>Fit explorer</h1><span id="meta"></span></header>
<nav><button id="by" class="on">Individual fit</button><button id="compare">Compare fits</button><button id="decisions">Blend selection</button><button id="outcome">Outer scores</button></nav>
<section id="warnings" class="notice"></section>
<section id="grid"><aside><label for="graph">Graph or stage</label><select id="graph"></select><label for="search">Find a model</label><input id="search" type="search" placeholder="Name across stages"><div id="count"></div><div id="list"></div></aside>
<main id="main"></main></section><section id="all" hidden></section>
<footer>Read-only diagnostics · Gaps are missing observations. Review flags are heuristics. No test labels are used.</footer>
<script id="payload" type="application/json">__FIT_DATA__</script>
<script>
"use strict";
const db=JSON.parse(document.getElementById("payload").textContent),fits=db.fits;
const $=id=>document.getElementById(id), el=(p,t,x="",c="")=>{let n=document.createElement(t);n.textContent=x;if(c)n.className=c;p.append(n);return n};
const fmt=x=>x==null?"—":typeof x!="number"?String(x):Number.isInteger(x)?String(x):Math.abs(x)>0&&Math.abs(x)<0.00001?x.toExponential(3):x.toFixed(6).replace(/0+$/,"").replace(/\.$/,"");
const lab=x=>x.replaceAll("_"," "), isNum=x=>typeof x==="number"&&Number.isFinite(x);
let focus=Math.max(0,fits.findIndex(f=>f.summary.stage==="primary_models"&&f.summary.model===(db.version==="V015"?"stable_b":db.version==="V017"?"trust":db.version==="V018"?"rival":"fusion"))),stage="";
$("version").textContent=db.version+" / RECSYS";
$("meta").textContent=fits.length+" fits · "+db.status;
$("warnings").textContent=db.warnings.join(" · ");
let stages=[...new Set(fits.map(f=>f.summary.stage))];
const opt=(p,title,value)=>{let e=el(p,"option",title);e.value=value;return e};
stages.forEach(t=>opt($("graph"),t,t));
function tab(key){for(const k of ["by","compare","decisions","outcome"])$(k).classList.toggle("on",key===k);$("grid").style.display=key==="by"?"grid":"none";$("all").hidden=key==="by"}
function table(parent,rows,cols,jump=false,kept=null){
 const t=el(el(parent,"div","","scroll"),"table"),head=el(el(t,"thead"),"tr"),body=el(t,"tbody");
 cols.forEach(k=>el(head,"th",lab(k)));
 for(const r of rows){const line=el(body,"tr","",""+(jump?"pick":kept!=null&&r.step===kept?"kept":""));
 for(const k of cols)el(line,"td",fmt(r[k]));
 if(jump){line.tabIndex=0;line.onclick=()=>{focus=fits.findIndex(f=>f.summary===r);$("search").value="";$("graph").value=r.stage;tab("by");refresh();window.scrollTo(0,0)};line.onkeydown=e=>{if(e.key==="Enter")line.click()}}}
}
function graph(parent,rows,key,label,color,keep,unit){
 const pts=rows.filter(r=>isNum(r[key]));if(pts.length<2)return;
 const f=el(parent,"article"),cap=el(f,"div","","cap");el(cap,"h3",label);let out=el(cap,"b",fmt(pts.at(-1)[key]));out.style.color=color;
 const fig=el(f,"figure"),svg=document.createElementNS("http://www.w3.org/2000/svg","svg");fig.append(svg);svg.setAttribute("viewBox","0 0 410 172");
 const node=(tag,attrs,txt="")=>{const n=document.createElementNS(svg.namespaceURI,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);n.textContent=txt;svg.append(n);return n};
 let yy=pts.map(r=>r[key]),a=Math.min(...yy),b=Math.max(...yy),pad=(b-a)*.1||Math.abs(b)*.015||.02;a-=pad;b+=pad;
 const x=t=>79+317*(t-pts[0].step)/Math.max(1,pts.at(-1).step-pts[0].step),y=v=>139-118*(v-a)/(b-a);
 for(let j=0;j<3;j++){const v=a+j*(b-a)/2;node("line",{x1:79,y1:y(v),x2:396,y2:y(v),stroke:"#dce6ec"});node("text",{x:71,y:y(v)+4,"text-anchor":"end"},Number(v.toPrecision(5)).toString())}
 const ticks=new Set([0,Math.floor((pts.length-1)*.33),Math.floor((pts.length-1)*.67),pts.length-1]);
 for(const j of ticks)node("text",{x:x(pts[j].step),y:159,"text-anchor":"middle"},pts[j].step);
 if(pts.some(r=>r.step===keep))node("line",{x1:x(keep),x2:x(keep),y1:12,y2:142,stroke:"#b37a22","stroke-dasharray":"4 4"});
 node("polyline",{points:pts.map(r=>x(r.step)+","+y(r[key])).join(" "),stroke:color,"stroke-width":2.2,fill:"none","stroke-linejoin":"round"});
 for(const r of pts){const p=node("circle",{cx:x(r.step),cy:y(r[key]),r:r.step===keep?5:pts.length>36?1.5:3.1,fill:r.step===keep?"#b37a22":color,stroke:"white","stroke-width":.7});let title=document.createElementNS(svg.namespaceURI,"title");title.textContent=unit+" "+r.step+" · "+fmt(r[key]);p.append(title)}
 let hint=el(fig,"figcaption",unit+" "+pts[0].step+" – "+pts.at(-1).step+" · "+pts.length+" observations");
 svg.onpointermove=e=>{const box=svg.getBoundingClientRect(),u=(e.clientX-box.left)/box.width*410;
 const r=pts.reduce((v,w)=>Math.abs(x(v.step)-u)<Math.abs(x(w.step)-u)?v:w);
 out.textContent=fmt(r[key]);hint.textContent=unit+" "+r.step+" · "+label+"  "+fmt(r[key])};
 svg.onpointerleave=()=>{out.textContent=fmt(pts.at(-1)[key]);hint.textContent=unit+" "+pts[0].step+" – "+pts.at(-1).step+" · "+pts.length+" observations"};
}
function show(i){
 const main=$("main");main.replaceChildren();if(i<0||!fits[i]){el(main,"article","No matching observations. Try another stage or clear the search.");return}
 const f=fits[i],s=f.summary,rows=f.rows,box=el(main,"div","","box"),title=el(box,"div","","hero");
 el(title,"h2",s.model);el(title,"span",s.status,s.flags?"badge warn":"badge");
 el(box,"p",[s.stage,s.family,s.mode,s.origin,s.seed!=null?"seed "+s.seed:""].filter(Boolean).join("  ·  "),"muted");
 el(box,"p",f.note,"note");
 const unit=s.family==="Ranker"||s.model==="denoise"||s.model==="catalog"?"Epoch":s.model==="als"||s.model==="slim"?"Sweep":"Step";
 let note=s.validation_points>0?"Evaluation on "+s.validation_scope+" · "+s.validation_points+" observations. ":"No held-out trajectory was recorded for this fit. ";
 if(s.family==="Ranker"){
 note+="The gold marker indicates the retained epoch. ";
 if(["V018","V017","V016"].includes(db.version))note+="Loss uses warm lists with a positive. NDCG includes zero-hit rows. ";
 if(s.mode==="locked refit")note+="Epoch count was fixed in development. No independent validation labels in the final refit.";
}
 else if(s.family!=="Analytic"&&s.validation_points>0)note+="Ranking observed at "+s.validation_points+" of "+s.recorded_steps+" recorded steps. Peak is descriptive only.";
if(s.validation_points&&s.family!=="Ranker")note+=" Sample size "+(rows.find(r=>r.probe_users)?.probe_users??"—")+" warm users.";
if(s.origin.includes("V014")||s.origin.includes("V015")||s.origin.includes("V017")||s.origin.includes("V016")||s.origin.includes("original")||s.origin.includes("restored")||s.origin.includes("checkpoint"))note+=" Imported or resumed fit. Only available measurements are displayed.";
 el(box,"p",note,"note");
 if(s.flags)el(box,"div",s.flags.split(" | ").join("  •  "),"notice");
 const strip=el(main,"div","","stats"),last=rows.at(-1)||{};
 let chips=s.family==="Analytic"?Object.entries(last).filter(([k])=>k!=="step"&&!k.startsWith("probe_")).slice(0,4).map(([k,v])=>[lab(k),v]):
 [["Observations",s.recorded_steps],s.kept_step!=null?["Retained epoch",s.kept_step]:["Last "+unit.toLowerCase(),s.last_step],
 s.peak_ndcg20!=null?["Peak NDCG@20 · "+unit.toLowerCase()+" "+s.peak_step,s.peak_ndcg20]:["Last objective",s.last_loss??last.objective],
 s.outer_ndcg20!=null?["Outer NDCG@20",s.outer_ndcg20]:s.last_ndcg20!=null?["Last measured NDCG@20",s.last_ndcg20]:isNum(s.last_gradient)?["Last gradient",s.last_gradient]:isNum(last.max_update)?["Largest final update",last.max_update]:["First recorded loss",s.first_loss]];
 if(s.family==="Analytic"&&s.last_ndcg20!=null)chips=[["Probe NDCG@20",s.last_ndcg20],...chips.slice(0,3)];
 for(const [label,value] of chips){const d=el(strip,"div");el(d,"small",label);el(d,"strong",fmt(value))}
 const group=el(main,"div","","charts");
 const charts=[["train_loss","Training loss"],["ce_loss","Decoupled softmax"],["pair_loss","Pairwise Lambda loss"],["rival_grad","Rival gradient"],["rival_change","Rival weight change"],["inner_gain5","Inner NDCG contribution · ranks 1–5"],["inner_gain6_20","Inner NDCG contribution · ranks 6–20"],["soft_ndcg20","Training smooth NDCG@20"],["witness_change","Peer weight change"],["witness_grad","Peer gradient after clipping"],["validation_objective","Inner validation loss"],["inner_ndcg20","Inner NDCG@20"],["raw_inner_ndcg20","Raw checkpoint · inner NDCG@20"],["averaging_gain","Averaged minus raw · same epoch"],["inner_recall20","Inner Recall@20"],["probe_ndcg20","Held-out probe NDCG@20"],["probe_recall20","Held-out probe Recall@20"],["train_probe_loss","Train probe loss"],["train_probe_ndcg20","Train probe NDCG@20"],["grad_mean","Gradient norm"],["clip_rate","Clipped fraction"],["relative_weight_change","Relative weight change"],["lr","Learning rate"],["val_spread","Validation score spread"],["val_margin","Validation margin"],["alignment","Alignment"],["user_uniformity","User uniformity"],["item_uniformity","Item uniformity"],["prior_nll","Prior NLL"],["observed_rmse","Observed RMSE"],["effective_topics","Effective topics"],["objective","Penalized objective"],["objective_ratio","Relative objective"],["max_update","Largest update"],["max_kkt_violation","Max KKT violation"]];
 for(const [key,label] of charts)graph(group,rows,key,label,/ndcg|recall|inner_gain/.test(key)?"#00786b":/grad|clip|weight/.test(key)?"#925712":"#385fa3",s.kept_step,unit);
 const keys=[...new Set(rows.flatMap(r=>Object.keys(r)))],details=el(main,"details");details.open=true;
 el(details,"summary","Recorded values · "+rows.length+" rows");if(rows.length)table(details,rows,keys,false,s.kept_step);
 const byHistory=keys.filter(k=>k.startsWith("inner_ndcg_")||k.startsWith("probe_ndcg_"));
 if(byHistory.length&&rows.filter(r=>isNum(r[byHistory[0]])).length>=2){let d=el(main,"details");el(d,"summary","NDCG@20 by visible history");let sc=el(d,"div","","charts");for(const k of byHistory)graph(sc,rows,k,lab(k),"#00786b",s.kept_step,unit)}
}
function refresh(){
 const list=$("list"),q=$("search").value.trim().toLowerCase();list.replaceChildren();
 stage=$("graph").value;
 const ix=fits.map((f,i)=>i).filter(i=>q?fits[i].summary.model.toLowerCase().includes(q):fits[i].summary.stage===stage);
 $("count").textContent=ix.length+(q?" across all stages":" fits");
 if(!ix.includes(focus))focus=ix.length?ix[0]:-1;
 for(const i of ix){const s=fits[i].summary,b=el(list,"button","",i===focus?"on":"");const n=el(b,"div",s.model);if(q)el(n,"div",s.stage,"muted");
 el(b,"small",s.flags?"Review":s.family==="Analytic"?"Solve":s.recorded_steps+" pts",s.flags?"warn":"");
 b.onclick=()=>{focus=i;for(const z of list.children)z.classList.toggle("on",z===b);$("graph").value=s.stage;show(i)}}
 show(focus);
}
$("graph").onchange=()=>{$("search").value="";refresh()};$("search").oninput=refresh;$("by").onclick=()=>tab("by");
$("compare").onclick=()=>{tab("compare");const area=$("all");area.replaceChildren();const p=el(area,"article");el(p,"h2","Compare fits");
 el(p,"p","Choose a row to open it. Compare losses only within the same objective and stage.","note");
 const select=el(p,"select");opt(select,"Every stage","");stages.forEach(t=>opt(select,t,t));select.value=$("graph").value;
 const filter=el(p,"select");opt(filter,"All fits","");opt(filter,"Review flags","warn");opt(filter,"Rankers","Ranker");
 const result=el(p,"div");function update(){result.replaceChildren();const rows=fits.map(f=>f.summary).filter(r=>(!select.value||r.stage===select.value)&&(!filter.value||(filter.value==="warn"?r.flags:r.family===filter.value)));
 if(!rows.length){el(result,"p","No matches.");return}table(result,rows,["model","stage","status","kept_step","kept_ndcg20","kept_averaged_epochs","peak_step","peak_ndcg20","last_ndcg20","outer_ndcg20","first_loss","last_loss","last_gradient","last_clip_rate","origin"],true)}
 select.onchange=update;filter.onchange=update;update()};
$("decisions").onclick=()=>{tab("decisions");const area=$("all");area.replaceChildren();const p=el(area,"article");el(p,"h2","Blend selection");
 const is18=db.version==="V018";
 if(is18)el(p,"p","Fusion (full_mean) is the reference. The screen uses inner blend users. Verification checks the screened challenger on separate users. Blank cells mean no measurement.","note");
 el(p,"p","Only the primary choice fixes the submission weights. Confirmation can select a different blend.","note");
 const weights=Object.entries(db.locked_weights||{}).filter(([k,v])=>isNum(v)&&v>0);
 if(weights.length){el(p,"h3","Locked submission weights","note");el(p,"p",weights.map(([k,v])=>k+"  "+fmt(v)).join("   ·   "),"note")}
 const trials=db.decisions||[];
 for(const split of ["validation","confirmation"]){const rows=trials.filter(r=>r.split===split);if(!rows.length)continue;
 const winner=rows.find(r=>r.selected);el(p,"h3",lab(split)+" · "+(winner?.trial||"No selection yet"),"note");
 const cols=["trial","selected","screen_winner","ndcg20","mean_delta","se","adjusted","top5","check_users","check_delta","check_se","check_top5","reasons"];
 table(p,rows,cols.filter(k=>rows.some(r=>r[k]!=null)))}
 if(!trials.length)el(p,"div","No selection trials recorded yet.","notice")};
$("outcome").onclick=()=>{tab("outcome");const area=$("all");area.replaceChildren();const p=el(area,"article");el(p,"h2","Outer scores");
 el(p,"p","Raw scorers rank the entire eligible catalog. Rankers and blends reorder the same shortlist. See Individual fit for each ranker’s training history.","note");
 if(db.version==="V018")el(p,"p","Delta uses Fusion (full_mean) on this split. Selected is the split winner. Deployed applies the locked primary weights to this split’s fitted rankers.","note");
 for(const split of ["validation","confirmation"]){const rows=db.sources.filter(r=>r.split===split);if(!rows.length)continue;
 el(p,"h3",split,"note");table(p,rows,["model","type","ndcg20",...(db.version==="V018"?["delta_full_mean"]:[]),"recall20","hits","hits5","zero_hit_users","users"])}
 if(!db.sources.length)el(p,"div","No completed outer assessment yet.","notice")};
refresh();
</script></html>
"""


# Report-only code. Also shipped as an optional reader for existing metrics.
FIT_HELP = {
    "als": "Implicit weighted squared loss, including the ridge penalty, divided by the number of visible edges. A sweep updates both factor matrices.",
    "topics": "Observed-edge negative log likelihood after EM updates. Smoothing can cause small increases. Earlier pre-update observations use the completed-update count.",
    "denoise": "Dropped-item NLL per profile. Prior NLL uses the same sampled targets. Each epoch has fresh masks. Ranking uses uncorrupted visible histories.",
    "direct_au": "LightGCN alignment plus log uniformity. Negative values are expected. Loss uses the pre-update factors. Probe scores use the post-update factors at step 1 and every 10 steps. Early and final factors serve different features.",
    "catalog": "Weighted sampled binary cross-entropy on a nested graph. Ranking measures the full unseen catalog using the parent graph. Sampling and weighting affect the loss scale.",
    "slim": "Coordinate descent on screened predictors. The objective precedes pruning. Inspect maximum coefficient change and KKT violation within the screened set. Step 0 denotes stored coefficients without a sweep trace.",
    "ease": "Closed-form ridge regression. The objective ratio compares the penalized fit to all-zero coefficients. Smaller values indicate a better fit to the visible graph.",
    "adaptive_ridge": "Closed-form regression with activity weights and degree-specific penalties. The probe evaluates the item normalization. The final source table also reports the peer normalization.",
    "projection": "A spectral projection of the enhanced graph. The energy ratio measures the share of normalized graph energy in resolved directions.",
    "history_ridge": "Local history regression. The normal-equation residual checks stored nonzero coordinates on up to 32 nonempty profiles.",
    "audience_ridge": "Local audience regression. The normal-equation residual checks stored nonzero coordinates on up to 32 nonempty item audiences.",
}
ONESHOT = {"ease", "adaptive_ridge", "projection", "history_ridge", "audience_ridge"}


def _fit_note_v018(model):
    name = model[:-2] if model.endswith(("_b", "_c")) else model
    if name not in {"smooth", "lambda", "rival", "rival_ce"}:
        return ""
    loss = (
        "Decoupled softmax plus 0.35 × Lambda logistic loss on up to 48 top-ranked unlabeled alternatives, using full hidden IDCG. "
        if name in {"lambda", "rival"}
        else "Decoupled softmax only. "
    )
    return (
        loss + "Ranking uses the mean of up to three recent parameter snapshots. "
        "The retained epoch ends that window. In development, selection starts at epoch 5 "
        "and training continues through at least epoch 7, subject to the epoch cap. "
        "An earlier peak can be ineligible. Averaging gain measures the difference from the unaveraged model at that epoch. Only the averaged model enters selection."
    )


def _fit_decisions(report):
    """Local dashboard only. The portable dashboard rebuilds from filtered trial data."""
    decisions = []
    for split, stage in (("validation", "primary_models"), ("confirmation", "confirm_models")):
        choice = report.get("stages", {}).get(stage, {}).get("selection", {})
        for name, trial in choice.get("trials", {}).items():
            row = {
                k: trial[k]
                for k in (
                    "ndcg20",
                    "mean_delta",
                    "se",
                    "adjusted",
                    "top5",
                    "screen_winner",
                    "check_delta",
                    "check_users",
                    "check_se",
                    "check_top5",
                )
                if k in trial
            }
            row.update(
                split=split,
                trial=name,
                selected=name == choice.get("winner"),
                reasons=" | ".join(trial.get("reject", [])),
            )
            decisions.append(row)
    return decisions


def fit_payload(report):
    """Build from actual observations, including partial runs and old archives."""
    traces = copy.deepcopy(report.get("fit_traces", {}))
    stages = report.get("stages", {})
    curves = {}
    for key, stage in stages.items():
        if stage.get("fits"):
            curves[key] = dict(stage["fits"])

        # Old logs may have only a terminal trace or a few pre-update values.
        def fallback(tag, model, records, field=None, tag_traces=traces):
            if not records or tag_traces.get(tag, {}).get(model):
                return
            values = {}
            for j, raw in enumerate(records, 1):
                row = dict(raw) if isinstance(raw, dict) else dict(train_loss=raw)
                step = int(row.pop("epoch", row.pop("step", j)))
                if field and field in row and "train_loss" not in row:
                    if model == "topics":
                        step -= 1
                    row["train_loss"] = row[field]
                values[str(step)] = row
            tag_traces.setdefault(tag, {})[model] = values

        nested = key + "/catalog_fit"
        router = stage.get("catalog_fit") or {}
        fallback(key, "catalog", router.get("sampled_loss"))
        fallback(key, "topics", stage.get("topics"), "observed_nll")
        fallback(key, "als", stage.get("als"))
        fallback(nested, "topics", router.get("mixture"), "observed_nll")
        fallback(nested, "als", router.get("als"))
        experts = stage.get("experts", {})
        fallback(key, "denoise", experts.get("denoise"), "dropped_nll")
        if experts.get("ridge") and not traces.get(key, {}).get("adaptive_ridge"):
            diag = {}
            for field, summary in experts["ridge"].items():
                if isinstance(summary, dict) and "mean" in summary:
                    diag[field + "_mean"] = summary["mean"]
                    values = summary.get("quantiles_0_10_25_50_75_90_99_100", [])
                    if values:
                        diag[field + "_min"] = values[0]
            if diag:
                fallback(key, "adaptive_ridge", [diag])
        fallback(key, "direct_au", experts.get("direct", {}).get("curve"), "loss")
    for stage, heads in report.get("fit_log", {}).items():
        for head, fit in heads.items():
            curves.setdefault(stage, {}).setdefault(head, fit)
    progress = report.get("progress", {})
    if progress.get("head"):
        curves.setdefault(progress["stage"], {}).setdefault(
            progress["head"],
            dict(curve=progress["curve"], epoch=progress.get("best_epoch"), origin="incomplete"),
        )
    result = []

    def add(tag, model, items, kind, meta=None):
        meta = meta or {}
        ranker = kind == "Ranker"
        full = tag == "refit_models"
        stats = stages.get(tag, {})
        health = stats.get("health", {}).get(model, {})
        origin = meta.get("origin")
        warnings = list(health.get("review_flags", []))
        issues = list(health.get("integrity_flags", []))
        rows = []
        for t, row in sorted(items, key=lambda p: p[0]):
            z = {"step": int(t)}
            for name, value in row.items():
                if name in ("epoch", "step", "restored"):
                    continue
                if name == "inner_by_history":
                    for group, metric in (value or {}).items():
                        z["inner_ndcg_" + group] = metric
                elif isinstance(value, (float, int)) and math.isfinite(value):
                    z[name] = value
            if "grad_norm" in z and "grad_mean" not in z:
                z["grad_mean"] = z.pop("grad_norm")
            rows.append(z)
        scores = "inner_ndcg20" if ranker else "probe_ndcg20"
        values = [r for r in rows if scores in r]
        losses = [r for r in rows if "train_loss" in r]
        peak = max(values, key=lambda r: r[scores], default={})
        last = values[-1] if values else {}
        chosen = meta.get("epoch")
        if not origin:
            if items and all(r.get("restored") for _, r in items):
                origin = "checkpoint"
            elif any(r.get("restored") for _, r in items):
                origin = "resumed"
            else:
                origin = "logged"
        if stats.get("restored") or stages.get(tag.split("/")[0], {}).get("restored"):
            origin = "restored / " + origin
        if meta.get("origin") == "incomplete":
            warnings.append("Training is incomplete. The checkpoint is provisional.")
        if (
            len(values) >= 3
            and peak["step"] < last["step"]
            and peak[scores] - last[scores] >= 0.001
            and not any("Loss improved as stopping" in flag for flag in warnings)
        ):
            if last.get("train_loss", math.inf) < peak.get("train_loss", -math.inf):
                warnings.append(
                    "Training loss fell as held-out NDCG fell from its peak. Check for overfitting and sampling noise."
                )
        if any(r.get("relative_weight_change", 1.0) < 1e-9 for r in rows):
            warnings.append("A logged epoch ended with negligible parameter change.")
        if ranker and any(r.get("witness_grad", 1.0) < 1e-9 for r in rows):
            warnings.append("A peer encoder epoch had a negligible gradient. Check peer coverage.")
        if ranker and any(r.get("witness_change", 1.0) < 1e-9 for r in rows):
            warnings.append("A peer encoder epoch had negligible parameter change.")
        if ranker and model.startswith("rival"):
            if any(r.get("rival_grad", 1.0) < 1e-9 for r in rows):
                warnings.append(
                    "A rival encoder epoch had a negligible gradient. Inspect graph coverage."
                )
            if any(r.get("rival_change", 1.0) < 1e-9 for r in rows):
                warnings.append("A rival encoder epoch had negligible parameter change.")
        if not ranker and len(rows) > 1 and all(r.get("grad_mean", math.inf) < 1e-7 for r in rows[-2:]):
            warnings.append("The last two recorded gradient norms were near zero.")
        if not ranker and sum(r.get("clip_rate", 0) >= 0.5 for r in rows) >= 2:
            warnings.append("At least half the updates were clipped in multiple epochs.")
        if (
            ranker
            and len(values) >= 4
            and max(r[scores] for r in values) - min(r[scores] for r in values) < 1.0e-6
        ):
            warnings.append(
                "Ranking stayed flat. Inspect the update size and gradients before inferring underfitting."
            )
        if (
            model == "denoise"
            and losses
            and losses[-1]["train_loss"] >= losses[-1].get("prior_nll", math.inf)
        ):
            warnings.append("The last corruption loss did not beat its popularity prior.")
        if model == "slim" and rows and rows[-1].get("max_update", 0) >= 1.0e-5:
            warnings.append("Some screened columns reached the sweep budget before the update tolerance.")
        if model in ("als", "slim"):
            seq = [r.get("train_loss", r.get("objective")) for r in rows]
            if any(
                x is not None and y is not None and y > x + max(1e-6, abs(x) * 1e-5)
                for x, y in zip(seq[:-1], seq[1:], strict=True)
            ):
                warnings.append("A recorded solver objective increased. Inspect numerical convergence.")
        if not rows:
            issues.append("No trajectory was stored for this fit.")
        method = "locked refit" if ranker and full else "stopping users" if ranker else "fixed budget"
        if kind == "Analytic":
            method = "one solve"
        if kind == "Solver":
            method = "coordinate descent"
        if model == "slim" and len(rows) == 1 and rows[0]["step"] == 0:
            method = "terminal solution / sweeps unavailable"
        if not ranker and tag.endswith("/catalog_fit"):
            method += " / nested"
        if ranker:
            note = (
                "Ranking loss uses all unlabeled shortlist alternatives and full hidden IDCG. "
                "Train probe and inner validation have different users. "
                "Relative weight change compares the start and end of this epoch."
            )
            if report.get("version") == "V017" and model in (
                "trust",
                "trust_b",
                "trust_c",
                "sparse",
                "sparse_b",
                "sparse_c",
                "blind",
                "trust_ce",
                "trust_ce_b",
                "trust_ce_c",
            ):
                note = (
                    (
                        "Decoupled softmax only. "
                        if model.startswith("trust_ce")
                        else "Loss is decoupled softmax plus 2 × (1 − smooth NDCG). "
                    )
                    + ("The three corroboration fields are muted. " if model == "blind" else "")
                    + (
                        "This model uses the lower-rate training view. "
                        if model.startswith("sparse")
                        else ""
                    )
                    + (
                        "The peer gradient is measured after clipping. Peer change is relative to the start "
                        "of each epoch. The held-out NDCG curve uses exact ranks."
                    )
                )
            if report.get("version") == "V018":
                note = _fit_note_v018(model) or note
            if report.get("version") not in ("V016", "V017", "V018"):
                note = "Historical training log. Loss definitions can vary by ranker. Training and validation use different users."
        else:
            note = FIT_HELP.get(model, "Recorded training statistics.")
        mask = "none"
        if values:
            mask = (
                "inner stopping"
                if ranker
                else ("fixed stopping sample" if tag.endswith("_inner") else "fixed out-of-fold sample")
            )
        final = rows[-1] if rows else {}
        split = {"primary_models": "validation", "confirm_models": "confirmation"}.get(tag)
        test = (report.get(split) or {}).get("rankers", {}).get(model, {}) if split else {}
        selected_row = next((r for r in rows if r["step"] == chosen), {})
        weight = (
            (stats.get("recipe", {}).get("weights") or {}).get(model, 0)
            if ranker and stats.get("recipe")
            else None
        )
        state = (
            "Check log"
            if issues
            else "Review"
            if warnings
            else "One solve"
            if kind == "Analytic"
            else ("Limited history" if len(rows) < 2 else "Train only" if not values else "Recorded")
        )
        main = dict(
            stage=tag,
            model=model,
            family=kind,
            mode=method,
            origin=origin,
            seed=meta.get("seed"),
            status=state,
            recorded_steps=len(rows),
            first_step=rows[0]["step"] if rows else None,
            last_step=final.get("step"),
            kept_step=chosen,
            selection_weight=weight,
            first_loss=losses[0]["train_loss"] if losses else None,
            first_objective=rows[0].get("objective") if rows else None,
            last_objective=final.get("objective"),
            probe_users=last.get("probe_users", last.get("validation_users")),
            final_solve_rmse=final.get("normal_equation_rmse"),
            final_objective_ratio=final.get("objective_ratio"),
            validation_loss_at_kept=selected_row.get("validation_objective"),
            train_probe_loss_at_kept=selected_row.get("train_probe_loss"),
            last_loss=losses[-1]["train_loss"] if losses else None,
            validation_scope=mask,
            validation_points=len(values),
            peak_step=peak.get("step"),
            peak_ndcg20=peak.get(scores),
            kept_averaged_epochs=selected_row.get("averaged_epochs"),
            kept_averaging_gain=selected_row.get("averaging_gain"),
            kept_gain5=selected_row.get("inner_gain5"),
            kept_gain6_20=selected_row.get("inner_gain6_20"),
            kept_ce_loss=selected_row.get("ce_loss"),
            kept_pair_loss=selected_row.get("pair_loss"),
            kept_ndcg20=selected_row.get(scores),
            last_ndcg20=last.get(scores),
            peak_to_last=peak[scores] - last[scores] if values else None,
            outer_ndcg20=test.get("ndcg20"),
            outer_recall20=test.get("recall20"),
            last_gradient=final.get("grad_mean"),
            last_clip_rate=final.get("clip_rate"),
            last_weight_change=final.get("relative_weight_change"),
            flags=" | ".join(dict.fromkeys(issues + warnings)),
        )
        result.append(dict(summary=main, rows=rows, note=note))

    for tag, heads in curves.items():
        for model, meta in heads.items():
            add(tag, model, [(int(r["epoch"]), r) for r in meta.get("curve", [])], "Ranker", meta)
    for tag, models in traces.items():
        for model, points in models.items():
            kind = "Analytic" if model in ONESHOT else "Solver" if model == "slim" else "Iterative"
            add(tag, model, [(int(t), r) for t, r in points.items()], kind)
    indexed = {
        "primary_models": 0,
        "primary_inner": 1,
        "primary_check": 2,
        "confirm_models": 3,
        "confirm_inner": 4,
        "confirm_check": 5,
        "refit_models": 6,
    }
    result.sort(key=lambda f: (indexed.get(f["summary"]["stage"], 7), f["summary"]["stage"]))
    outcomes = []
    for split in ("validation", "confirmation"):
        section = report.get(split) or {}
        head_stage = {"validation": "primary_models", "confirmation": "confirm_models"}[split]
        heads = curves.get(head_stage, {})
        trials = stages.get(head_stage, {}).get("selection", {}).get("trials", {})
        reference = section.get("rankers", {}).get("full_mean", {}).get("ndcg20")
        for label, metrics in section.get("rankers", {}).items():
            name = label
            source = name.startswith("raw_")
            if source:
                name = name[4:]
            elif (
                name not in heads
                and name not in (report.get("protocol", {}).get("comparisons", {}) or {})
                and name not in trials
                and name
                not in (
                    "selected",
                    "deployed",
                    "bag",
                    "full_mean",
                    "smooth_mean",
                    "lambda_mean",
                    "rival_mean",
                    "rival_ce_mean",
                    "smoothed",
                    "top_weighted",
                    "contextual",
                    "balanced",
                )
            ):
                continue
            outcomes.append(
                dict(
                    split=split,
                    type="Raw catalog" if source else "Ranker" if name in heads else "Blend",
                    delta_full_mean=(
                        metrics["ndcg20"] - reference
                        if reference is not None and metrics.get("ndcg20") is not None
                        else None
                    ),
                    model=name,
                    **{
                        k: metrics.get(k)
                        for k in ("ndcg20", "recall20", "hits", "hits5", "zero_hit_users", "users")
                    },
                )
            )
    return dict(
        version=report.get("version"),
        status=report.get("status"),
        fits=result,
        decisions=_fit_decisions(report),
        locked_weights=(report.get("locked_for_submission") or {}).get("weights", {}),
        sources=outcomes,
        warnings=report.get("fit_report_warnings", []),
    )


def write_fit_reports(report, dest):
    payload = fit_payload(report)
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    paths = []

    def table(name, rows, fields):
        keys = dict.fromkeys(fields)
        for row in rows:
            keys.update(dict.fromkeys(row))
        tmp = dest / (name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(keys))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, dest / name)
        paths.append(name)

    table(
        "fit_summary.csv", [f["summary"] for f in payload["fits"]], ["stage", "model", "family", "status"]
    )
    history = [
        dict(stage=f["summary"]["stage"], model=f["summary"]["model"], **row)
        for f in payload["fits"]
        for row in f["rows"]
    ]
    table(
        "fit_history.csv",
        history,
        ["stage", "model", "step", "train_loss", "validation_objective", "inner_ndcg20", "probe_ndcg20"],
    )
    table("fit_sources.csv", payload["sources"], ["split", "type", "model", "ndcg20", "recall20"])
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    tmp = dest / "fit_dashboard.tmp"
    tmp.write_text(FIT_HTML.replace("__FIT_DATA__", raw), encoding="utf-8")
    os.replace(tmp, dest / "fit_dashboard.html")
    paths.append("fit_dashboard.html")
    return paths


def update_fit_reports(a):
    try:
        a.fit_outputs = write_fit_reports(a.report, a.output)
    except Exception as exc:
        fit_warning(a, "report", "export unavailable " + type(exc).__name__)


def export_feedback(report, dest):
    """Write a fresh, shareable ZIP from allowlisted aggregate values only."""
    import csv
    import io
    import json
    import math
    import os
    import re
    import tempfile
    import zipfile
    from numbers import Integral, Real
    from pathlib import Path

    def mapping(x):
        return x if isinstance(x, dict) else {}

    def seq(x):
        return x if isinstance(x, (list, tuple)) else ()

    def num(x):
        if isinstance(x, Integral):
            return int(x) if not isinstance(x, bool) and abs(int(x)) < 10**16 else None
        if isinstance(x, Real) and math.isfinite(x):
            return float(x)
        return None

    def fields(row, names):
        row = mapping(row)
        return {k: num(row[k]) for k in names.split() if num(row.get(k)) is not None}

    def enum(x, choices, default=""):
        return x if isinstance(x, str) and x in choices else default

    def stage(x):
        if isinstance(x, str) and re.fullmatch(
            r"(?:(?:primary|confirm|refit)_(?:inner|models|check|single|pass[1-3]_fold[12])|"
            r"validation_outer|confirmation_outer|submission_graph)(?:/catalog_fit)?",
            x,
        ):
            return x
        return ""

    # Support the separate reader as well as the training script. Additional
    # model labels come from code constants, never an arbitrary metadata key.
    labels = set(
        (
            "smooth smooth_b smooth_c lambda lambda_b lambda_c rival rival_b rival_c "
            "rival_ce rival_ce_b rival_ce_c smooth_mean lambda_mean rival_mean rival_ce_mean "
            "smoothed top_weighted contextual balanced deployed "
            "stable stable_b stable_c fusion fusion_b fusion_c sparse sparse_b sparse_c "
            "trust trust_b trust_c trust_ce trust_ce_b trust_ce_c ce_mean trust_mean blind trust_bag plus_trust fusion_mean "
            "no_ridge no_dae no_au no_pairs selected bag full_mean sparse_mean combined hedged "
            "plus_full plus_sparse residual direct shared witness linear balanced interaction "
            "interaction_b gain slate slate_b v014 mixed context pair_mean slate_mean fixed_diverse "
            "control diverse witness_on_local residual_on_catalog ease als rare walk sharp wide "
            "bridge5 diffuse7 topic topics lift signed_item signed_user cascade same_interest "
            "interest_bridge slim history_ridge audience_ridge cosine peer_lift user_ease catalog "
            "local union adaptive_item adaptive_user adaptive_ridge denoise direct_au early_au csls projection"
        ).split()
    )
    for constant in ("HEADS", "NEW_RECIPES", "SOURCE_NAMES", "FIT_HELP"):
        labels.update(globals().get(constant, ()))
    blocks = {
        "pairs",
        "signed_influence",
        "ridge",
        "dae",
        "au",
        "witness",
        "corroboration",
        "links",
        "signed",
        "neighbors",
    }
    blocks.update(globals().get("BLOCKS", ()))

    def known(x):
        return isinstance(x, str) and (
            x in labels
            or bool(re.fullmatch(r"(?:selected|retrieved)_(?:joint|catalog|local)_[0-9]{2,3}", x))
        )

    def fmt(x):
        return "unavailable" if num(x) is None else f"{x:.6f}"

    report = mapping(report)
    versions = ("V014", "V015", "V016", "V017", "V018")
    version = enum(report.get("version"), versions, "V018")
    status = enum(
        report.get("status"), ("running", "paused", "interrupted", "failed", "complete"), "unknown"
    )
    last = report.get("last_completed")
    last = stage(last) or enum(last, ("setup", "validation", "confirmation", "submission"), "unknown")
    config = mapping(report.get("config"))
    env = mapping(report.get("environment"))
    active = mapping(report.get("active"))
    dataset = mapping(report.get("dataset"))
    target = mapping(dataset.get("target"))
    info = dict(
        version=version,
        status=status,
        last_completed=last,
        elapsed_seconds=num(report.get("elapsed_seconds")),
        device=enum(env.get("device"), ("cpu", "cuda"), "unknown"),
        mode=enum(config.get("mode"), ("both", "validate", "submit")),
        settings=fields(
            config,
            "seed validation_seed confirmation_seed passes threads epochs patience infer_batch "
            "als_steps als_rank topics em_steps spectral_rank router_epochs pool_size",
        ),
        resources=fields(
            report.get("resources"),
            "peak_process_rss_mib session_peak_cuda_allocated_mib disk_free_gib checkpoint_gib",
        ),
        dataset=dict(
            **fields(dataset.get("observed"), "users items edges targets cold_targets"),
            **fields(dataset, "original_rows duplicate_edges"),
            **fields(target, "density isolated_users"),
            target_history=fields(target.get("query_history"), "count zero mean"),
        ),
        reuse={},
        evaluations={},
        selection={},
        trace_warnings=len(seq(report.get("fit_report_warnings"))),
    )
    if len(seq(target.get("cohort_counts"))) == 3:
        info["dataset"]["target_history_counts"] = dict(
            zip(("0-5", "6-20", "21+"), map(num, target["cohort_counts"]), strict=True)
        )
    if active:
        info["active"] = dict(stage=stage(active.get("stage")), **fields(active, "epoch update"))
        if known(active.get("head")):
            info["active"]["model"] = active["head"]
    if status == "paused":
        pause = mapping(report.get("pause"))
        info["pause"] = dict(
            after=enum(pause.get("after"), ("reuse", "primary", "validation")),
            stage=stage(pause.get("stage")),
        )
    error = mapping(report.get("error"))
    if error:
        kind = error.get("type")
        if not isinstance(kind, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9]{0,58}(?:Error|Exception|Interrupt|Exit)", kind
        ):
            kind = "Exception"
        lines = [p[-1] for p in seq(error.get("locations")) if seq(p) and type(p[-1]) is int]
        info["error"] = dict(type=kind, line=lines[-1] if lines else None, call_lines=lines[-12:])
    for event0 in seq(report.get("reuse")):
        event = mapping(event0)
        source = enum(str(event.get("version", "")).upper(), versions, "other")
        counts = info["reuse"].setdefault(source, dict(accepted=0, other_events=0, verified_files=0))
        result = event.get("result")
        if result == "accepted":
            counts["accepted"] += 1
        elif event.get("component") == "verified files" and re.fullmatch(r"[0-9]{1,7}", str(result)):
            counts["verified_files"] += int(result)
        else:
            counts["other_events"] += 1

    stages = mapping(report.get("stages"))
    locked = {
        name: num(weight)
        for name, weight in mapping(mapping(report.get("locked_for_submission")).get("weights")).items()
        if known(name) and num(weight) is not None
    }
    info["locked_for_submission"] = dict(weights=locked)
    for key in ("name", "alternative"):
        recorded = mapping(report.get("locked_for_submission")).get(key)
        if known(recorded):
            info["locked_for_submission"][key] = recorded
    alternate = mapping(report.get("challenger_submission"))
    if alternate:
        info["alternate_comparison"] = fields(alternate, "changed_sets changed_orders")
    info["rival_coverage"] = {}
    info["witness_coverage"] = {}
    info["fit_counts_by_stage"] = {}
    for tag, entry in stages.items():
        if stage(tag) and "fits" in mapping(entry):
            info["fit_counts_by_stage"][tag] = len(mapping(mapping(entry).get("fits")))
    info["submission_available"] = bool(report.get("submission"))
    info["challenger_available"] = bool(report.get("challenger_submission"))
    info["run_source_sha256"] = None
    sha = mapping(report.get("identity")).get("source")
    if isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha):
        info["run_source_sha256"] = sha
    info["versions"] = {}
    for key in ("python", "torch", "numpy", "scipy", "numba", "cuda"):
        value = env.get(key)
        if isinstance(value, str) and re.fullmatch(r"\d+(?:\.\d+){0,3}(?:\+cu\d+|\+cpu)?", value):
            info["versions"][key] = value
    for tag, value in stages.items():
        link_stats = fields(
            mapping(value).get("rival_coverage"),
            "slots links linked_share negative_share mean_abs_correlation",
        )
        if link_stats:
            link_stats.update(
                fields(
                    mapping(value).get("consistency"),
                    "rival_refit_error signed_max_error pair_max_error decomposition_max_error",
                )
            )
        if stage(tag) and link_stats:
            info["rival_coverage"][tag] = link_stats
        coverage = fields(
            mapping(value).get("witness_coverage"), "has_peer avg_peers zero_peer tokens slots"
        )
        if stage(tag) and coverage:
            info["witness_coverage"][tag] = coverage
    cohorts = ("all", "0-5", "6-20", "21+")
    scores = "users ndcg20 recall20 hits hits5 hits6_20 zero_hit_users ndcg_from_1_5 ndcg_from_6_20"
    pair_fields = (
        "users delta improved worse unchanged replacement reordering changed_items added_hits "
        "displaced_hits rescued lost delta_hits5 delta_hits6_20 delta_ndcg_1_5 delta_ndcg_6_20"
    )
    rejection = (
        "paired margin",
        "block instability",
        "history safeguard",
        "lower adjusted gain",
        "top-five safeguard",
        "verification failed",
        "diagnostic only",
    )
    matched = (
        "lambda_mean_vs_smooth_mean",
        "smooth_mean_vs_full_mean",
        "rival_mean_vs_lambda_mean",
        "rival_mean_vs_rival_ce_mean",
        "rival_ce_mean_vs_smooth_mean",
    )
    trials, paired, ablations, sources, pools = [], [], [], [], []
    summary = [f"{version} feedback", f"Run status    {status}", f"Last completed    {last}"]
    if version == "V017":
        summary.extend(
            [
                "",
                "Validation uses the historical global 20% mask.",
                "Confirmation uses a 12% target-only draw with retained context. Compare models within each split.",
                "Trust vs blind tests corroboration. Trust_mean vs ce_mean tests the top-20 loss across three seeds.",
                "Trust_mean vs sparse_mean changes the training views and row counts.",
                "The public result is not available to this script. Send the score and CSV filename separately if submitted.",
            ]
        )
    if version == "V018":
        summary.extend(
            [
                "",
                "Fusion (full_mean) is the reference. Only primary selection fixes the submission blend.",
                "Verification uses separate users after screening. The outer masks do not select weights.",
                "Confirmation repeats selection independently. Deployed applies the primary blend weights "
                "to the heads fitted for that split. It can differ from the split winner.",
                "Compare NDCG@20 within each mask. Send the public score and CSV filename separately if submitted.",
            ]
        )
    if locked:
        summary.append(
            "Locked submission weights    " + "    ".join(f"{k} {v:.7g}" for k, v in locked.items())
        )
    if error:
        summary.append(f"Failure    {kind} at line {info['error']['line'] or 'unknown'}")
    if status != "complete":
        summary.append("This snapshot is partial. Missing scores have not been measured.")
    for split, tag in (("validation", "primary_models"), ("confirmation", "confirm_models")):
        section = mapping(report.get(split))
        stage_data = mapping(stages.get(tag))
        choice = mapping(stage_data.get("selection"))
        winner = choice.get("winner") if known(choice.get("winner")) else None
        info["selection"][split] = dict(winner=winner, users=num(choice.get("users")))
        if known(choice.get("screen_winner")):
            info["selection"][split]["screen_winner"] = choice["screen_winner"]
        verification = enum(
            choice.get("verification"),
            (
                "reference retained by screening",
                "too few eligible users",
                "passed",
                "failed, fallback to Fusion",
            ),
        )
        if verification:
            info["selection"][split]["verification_result"] = verification
        for name, trial0 in mapping(choice.get("trials")).items():
            if not known(name):
                continue
            trial = mapping(trial0)
            row = dict(
                split=split,
                trial=name,
                selected=name == winner,
                users=num(choice.get("users")),
                **fields(trial, "ndcg20 recall20 mean_delta se adjusted top5"),
            )
            if isinstance(trial.get("screen_winner"), bool):
                row["screen_winner"] = trial["screen_winner"]
            if trial.get("screen_winner") is True and name != "full_mean":
                row.update(fields(trial, "check_delta check_users check_se check_top5"))
                for label, v in zip(cohorts[1:], seq(trial.get("check_cohort_deltas")), strict=False):
                    row["check_delta_" + label] = num(v)
                info["selection"][split]["screen_winner"] = name
                evidence = {k: v for k, v in row.items() if k.startswith("check_")}
                evidence.update(fields(choice.get("check"), "reference challenger released"))
                if evidence:
                    info["selection"][split]["verification"] = evidence
            for head, weight in mapping(trial.get("weights")).items():
                if known(head) and num(weight) is not None:
                    row["blend_" + head] = weight
            row["reasons"] = " | ".join(
                reason if reason in rejection else "other check" for reason in seq(trial.get("reject"))
            )
            for label, v in zip(cohorts[1:], seq(trial.get("cohort_deltas")), strict=False):
                row["delta_" + label] = num(v)
            for i, v in enumerate(seq(trial.get("block_deltas"))[:5], 1):
                row[f"delta_block_{i}"] = num(v)
            trials.append(row)
        selected = fields(section.get("selected"), scores)
        retrieval = mapping(section.get("retrieval"))
        support = mapping(section.get("support"))
        data = dict(
            selected=selected,
            mask_seed=num(section.get("mask_seed")),
            retrieval=fields(
                retrieval.get("production"),
                "candidate_recall macro_candidate_recall zero_hit_users positives",
            ),
            by_history={},
            by_item_degree={},
            controls={},
            outside_pool={},
        )
        if split == "validation" and isinstance(section.get("historical_alignment"), bool):
            data["historical_alignment"] = section["historical_alignment"]
            if data["historical_alignment"]:
                data["historical_deltas"] = fields(
                    section.get("historical_aggregate_deltas"),
                    "V011 V013 V013_Cross V014 V014_Stable V015 V016 V017",
                )
        info["evaluations"][split] = data
        for ref in ("full_mean", "deployed", "bag", "fusion", "fusion_mean", "trust_mean"):
            control = fields(mapping(section.get("rankers")).get(ref), scores)
            if control:
                data["controls"][ref] = control
        for model, row in mapping(retrieval.get("outside_pool")).items():
            if known(model):
                data["outside_pool"][model] = fields(row, "slots hits new_covered_users")
        for depth, groups in mapping(section.get("source_conversion")).items():
            if not re.fullmatch(r"[0-9]{2,3}", str(depth)):
                continue
            for pool in ("joint", "catalog", "local"):
                row = mapping(mapping(groups).get(pool))
                if row:
                    pools.append(
                        dict(
                            split=split,
                            pool=pool,
                            width=int(depth),
                            **fields(
                                row,
                                "positives no_hits retrieved_but_missed micro_recall macro_recall "
                                "promotions promoted_hits",
                            ),
                            **fields(row.get("selected"), scores),
                        )
                    )
        for group in cohorts:
            segment = mapping(mapping(support.get("by_history")).get(group))
            for key in ("held", "retrieved", "hits20"):
                values = seq(segment.get(key))
                if len(values) == 4:
                    data["by_history"].setdefault(group, {})[key] = dict(
                        zip(
                            ("no_audience", "no_shared_peer", "one_peer", "multiple_peers"),
                            map(num, values),
                            strict=True,
                        )
                    )
        for degree, row in mapping(support.get("by_visible_item_degree")).items():
            if re.fullmatch(r"(?:0-0|1-2|3-5|6-20|21-100|101-[0-9]{3,7})", str(degree)):
                data["by_item_degree"][degree] = fields(row, "held retrieved hits5 hits20")
        baseline = data["controls"].get("full_mean", {}).get("ndcg20")
        for name, row in mapping(section.get("rankers")).items():
            if not isinstance(name, str) or not known(name.removeprefix("raw_")):
                continue
            family = (
                "Raw catalog"
                if name.startswith("raw_")
                else "Ranker"
                if name in mapping(stage_data.get("fits"))
                else "Blend"
                if name in mapping(choice.get("trials")) or name == "selected"
                else "Comparison"
            )
            outcome = fields(row, scores)
            if baseline is not None and "ndcg20" in outcome:
                outcome["delta_full_mean"] = outcome["ndcg20"] - baseline
            sources.append(dict(split=split, type=family, model=name.removeprefix("raw_"), **outcome))
        for contrast, groups in mapping(section.get("paired")).items():
            left, sep, right = str(contrast).partition("_vs_")
            if not sep or not known(left) or not known(right):
                continue
            for group in cohorts:
                row = mapping(mapping(groups).get(group))
                if not row:
                    continue
                metrics = fields(row, pair_fields)
                ci = seq(row.get("descriptive_95pct"))
                if len(ci) == 2:
                    metrics.update(low_95=num(ci[0]), high_95=num(ci[1]))
                paired.append(dict(split=split, model=left, reference=right, history=group, **metrics))
                if left == "selected" and right in (
                    "bag",
                    "fusion",
                    "full_mean",
                    "fusion_mean",
                    "trust_mean",
                ):
                    data.setdefault(contrast, {})[group] = metrics
                if contrast == "deployed_vs_full_mean" or contrast in matched:
                    data.setdefault(contrast, {})[group] = metrics
                if (
                    contrast in matched
                    or (left == "fusion" and right.startswith("no_"))
                    or (
                        {left, right}
                        in (
                            {"trust", "blind"},
                            {"trust", "trust_ce"},
                            {"trust_b", "trust_ce_b"},
                            {"trust_c", "trust_ce_c"},
                            {"trust_mean", "ce_mean"},
                            {"fusion", "blind"},
                        )
                    )
                ):
                    ablations.append(
                        dict(
                            split=split,
                            method="retrained",
                            model=left,
                            reference=right,
                            history=group,
                            **metrics,
                        )
                    )
        for name, groups in mapping(section.get("sensitivity")).items():
            block = next(
                (b for b in blocks if str(name).endswith("_" + b) and known(str(name)[: -len(b) - 1])),
                None,
            )
            if not block:
                continue
            for group in cohorts:
                row = mapping(mapping(groups).get(group))
                if row:
                    ablations.append(
                        dict(
                            split=split,
                            method="masked",
                            model=name[: -len(block) - 1],
                            reference=block,
                            history=group,
                            delta=num(row.get("full_minus_masked")),
                            **fields(row, "users wins losses se"),
                        )
                    )
        summary.extend(["", split.capitalize() + "    " + (winner or "No selection recorded")])
        decision = info["selection"][split]
        if decision.get("screen_winner"):
            summary.append(
                f"Screen winner    {decision['screen_winner']}    "
                f"Verification    {decision.get('verification_result', 'unavailable')}"
            )
        checks = decision.get("verification", {})
        if "check_delta" in checks:
            summary.append(
                f"Verification change vs Fusion    {checks['check_delta']:+.7f}"
                f"    Paired SE    {fmt(checks.get('check_se'))}"
                f"    Users    {checks.get('check_users', 'unknown')}"
            )
        if not selected:
            summary.append("No outer result recorded.")
            continue
        summary.append(
            f"NDCG@20    {fmt(selected.get('ndcg20'))}    Recall@20    {fmt(selected.get('recall20'))}"
            f"    Users    {selected.get('users', 'unknown')}"
        )
        summary.append(
            f"Shortlist recall    {fmt(data['retrieval'].get('candidate_recall'))}"
            f"    Top 20 hits    {selected.get('hits', 'unknown')}"
            f"    Users with no top 20 hit    {selected.get('zero_hit_users', 'unknown')}"
        )
        if version == "V018":
            fusion = data["controls"].get("full_mean", {})
            deployed = data["controls"].get("deployed", {})
            if fusion:
                summary.append(f"Fusion reference NDCG@20    {fmt(fusion.get('ndcg20'))}")
            if deployed:
                summary.append(f"Deployed blend NDCG@20    {fmt(deployed.get('ndcg20'))}")
            for key in ("deployed_vs_full_mean", *matched):
                row = data.get(key, {}).get("all", {})
                if "delta" in row:
                    interval = (
                        f"    [{row['low_95']:+.6f}, {row['high_95']:+.6f}]"
                        if row.get("low_95") is not None and row.get("high_95") is not None
                        else ""
                    )
                    summary.append(f"{key.replace('_vs_', ' vs ')}    {row['delta']:+.6f}{interval}")
        if data.get("historical_deltas"):
            for label, value in data["historical_deltas"].items():
                if label in {"V014", "V015", "V016", "V017"}:
                    summary.append(
                        f"Local NDCG@20 change vs {label} on the matched historical split    {value:+.7f}"
                    )
        for ref in ("full_mean", "deployed", "bag", "fusion", "fusion_mean", "trust_mean"):
            for group, row in data.get("selected_vs_" + ref, {}).items():
                if "delta" not in row or (
                    group != "all" and ref != ("full_mean" if version == "V018" else "bag")
                ):
                    continue
                interval = (
                    f"    [{row['low_95']:+.6f}, {row['high_95']:+.6f}]"
                    if row.get("low_95") is not None and row.get("high_95") is not None
                    else ""
                )
                summary.append(f"Change vs {ref}    {group:<5}    {row['delta']:+.6f}{interval}")
                if group == "all" and "replacement" in row and "reordering" in row:
                    summary.append(
                        f"  Item replacement    {row['replacement']:+.6f}"
                        f"    Reordering    {row['reordering']:+.6f}"
                    )

    # Rebuild the dashboard from this invocation. No paths, IDs, learned tensors,
    # arbitrary trace fields, warning text or old dashboard files are copied.
    fits, history = [], []
    try:
        payload = fit_payload(report)
    except Exception:
        payload = {}
        info["fit_export_limited"] = True
    step_fields = (
        "step train_loss validation_objective inner_ndcg20 inner_recall20 updates total_updates "
        "pair_loss rival_change rival_grad inner_gain5 inner_gain6_20 averaged_epochs eligible_for_stop raw_inner_ndcg20 averaging_gain "
        "ce_loss soft_ndcg20 witness_change witness_grad "
        "update_target queries mean_batch_queries grad_mean grad_max clip_rate train_margin val_margin "
        "val_spread lr seconds relative_weight_change parameter_delta_norm train_probe_rows train_probe_loss "
        "train_probe_ndcg20 train_probe_recall20 validation_users probe_users probe_ndcg20 probe_recall20 "
        "probe_hit_rate inner_ndcg_0-5 inner_ndcg_6-20 inner_ndcg_21+ probe_ndcg_1_5 probe_ndcg_6_20 "
        "probe_ndcg_21_plus probe_users_1_5 probe_users_6_20 probe_users_21_plus alignment user_uniformity "
        "item_uniformity prior_nll dropped_nll dropped observed_nll mean_user_entropy effective_topics "
        "observed_rmse observed_loss unobserved_loss regularization_loss factor_norm objective objective_ratio "
        "effective_dimension denominator_min diagonal_min projection_energy_ratio resolved_directions "
        "requested_directions nonzero_weights nonzero_fraction coefficient_norm normal_equation_rmse "
        "checked_weights negative_fraction active_targets converged_targets max_update max_kkt_violation"
    )
    for fit0 in seq(mapping(payload).get("fits")):
        fit = mapping(fit0)
        r = mapping(fit.get("summary"))
        tag, model = stage(r.get("stage")), r.get("model")
        if not tag or not known(model):
            continue
        details = fields(
            r,
            "kept_averaged_epochs kept_averaging_gain kept_gain5 kept_gain6_20 kept_ce_loss kept_pair_loss selection_weight "
            "seed recorded_steps first_step last_step kept_step first_loss last_loss "
            "first_objective last_objective probe_users final_solve_rmse final_objective_ratio "
            "validation_loss_at_kept train_probe_loss_at_kept validation_points peak_step "
            "peak_ndcg20 kept_ndcg20 last_ndcg20 peak_to_last outer_ndcg20 outer_recall20 "
            "last_gradient last_clip_rate last_weight_change",
        )
        origin = str(r.get("origin", ""))
        if not re.fullmatch(
            r"(?:restored / )?(?:V01[4-8](?: original)? via ){0,3}"
            r"(?:V01[4-8]|incomplete|logged|trained|original|checkpoint|resumed)",
            origin,
        ):
            origin = "unknown"
        flags = str(r.get("flags", "")).lower()
        reasons = [
            label
            for term, label in (
                ("gradient", "Check gradients"),
                ("clip", "Inspect clipping"),
                ("overshoot", "Early peak"),
                ("overfit", "Possible overfitting"),
                ("incomplete", "Provisional fit"),
                ("sampling", "Check sampling noise"),
                ("flat", "Flat ranking"),
                ("parameter", "Check parameter updates"),
                ("tolerance", "Check convergence"),
                ("prior", "Check prior comparison"),
            )
            if term in flags
        ]
        details.update(
            stage=tag,
            model=model,
            origin=origin,
            family=enum(r.get("family"), ("Analytic", "Solver", "Ranker", "Iterative")),
            mode=enum(
                r.get("mode"),
                (
                    "locked refit",
                    "stopping users",
                    "coordinate descent",
                    "one solve",
                    "fixed budget",
                    "one solve / nested",
                    "fixed budget / nested",
                    "terminal solution / sweeps unavailable",
                ),
            ),
            status=enum(
                r.get("status"),
                ("Check log", "Review", "One solve", "Limited history", "Train only", "Recorded"),
            ),
            validation_scope=enum(
                r.get("validation_scope"),
                ("inner stopping", "fixed stopping sample", "fixed out-of-fold sample", "none"),
                "none",
            ),
            flags=" | ".join(reasons) or ("Review the private run log" if flags else ""),
        )
        rows = [
            fields(x, step_fields)
            for x in seq(fit.get("rows"))
            if num(mapping(x).get("step")) is not None
        ]
        if rows:
            for k, v in fields(
                rows[-1],
                "ce_loss soft_ndcg20 witness_change witness_grad pair_loss rival_change rival_grad "
                "inner_gain5 inner_gain6_20 averaged_epochs eligible_for_stop raw_inner_ndcg20 averaging_gain",
            ).items():
                details["last_" + k] = v
        note = globals().get("FIT_HELP", {}).get(model, "Compare losses within a single model and stage.")
        if version == "V017" and model in (
            "trust",
            "trust_b",
            "trust_c",
            "sparse",
            "sparse_b",
            "sparse_c",
            "blind",
            "trust_ce",
            "trust_ce_b",
            "trust_ce_c",
        ):
            note = (
                "Decoupled softmax only."
                if model.startswith("trust_ce")
                else "Decoupled softmax plus 2 × (1 − smooth NDCG)."
            ) + " The peer gradient is measured after clipping."
            if model == "blind":
                note += " Cross-peer corroboration is disabled."
            if model.startswith("sparse"):
                note += " Lower-rate training view."
        if version == "V018" and details["family"] == "Ranker":
            note = _fit_note_v018(model) or note
        fits.append(dict(summary=details, rows=rows, note=note))
        history.extend(dict(stage=tag, model=model, **row) for row in rows)

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / (version + "_FEEDBACK.zip")
    members = {}

    def table(name, rows, names):
        columns = dict.fromkeys(names.split())
        for row in rows:
            columns.update(dict.fromkeys(row))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        members[name] = stream.getvalue()

    table("fit_summary.csv", [f["summary"] for f in fits], "stage model family status origin")
    table(
        "fit_history.csv",
        history,
        "stage model step train_loss validation_objective inner_ndcg20 probe_ndcg20",
    )
    table("fit_sources.csv", sources, "split type model users ndcg20 recall20")
    table("shortlist.csv", pools, "split pool width users positives hits micro_recall macro_recall")
    table("paired.csv", paired, "split model reference history users delta low_95 high_95")
    table("ablations.csv", ablations, "split method model reference history users delta")
    table(
        "selection.csv",
        trials,
        "split trial selected users ndcg20 recall20 mean_delta se adjusted reasons",
    )
    info.update(
        fits=len(fits),
        observations=len(history),
        flagged_fits=sum(bool(f["summary"]["flags"]) for f in fits),
    )
    template = globals().get("FIT_HTML", "")
    if fits and isinstance(template, str) and "__FIT_DATA__" in template:
        clean = dict(
            version=version,
            status=status,
            fits=fits,
            sources=sources,
            warnings=[],
            decisions=trials,
            locked_weights=locked,
        )
        data = json.dumps(clean, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
        members["fit_dashboard.html"] = template.replace("__FIT_DATA__", data)
    summary.extend(
        [
            "",
            f"Recorded fits    {len(fits)}    Review flags on {info['flagged_fits']} fits",
            "Read selection.csv for the inner trials. Paired changes use model minus reference in NDCG@20.",
            "Brackets show descriptive 95% intervals across paired users. The two masks can overlap.",
            "History groups count visible interactions. See diagnostics.json for item and peer support.",
            "In shortlist.csv, positives are retrieved held-out items and hits are those in the top 20.",
            "Ablations distinguish retraining from masking features at inference. Masked deltas use full minus masked.",
            "Training loss scales vary by objective. A review flag is a prompt for inspection.",
            "Blank fields indicate unavailable observations. Earlier fits may have only final readings.",
        ]
    )
    # Each member derives from this report. A paused run cannot inherit files
    # from a completed run in the same directory.
    with tempfile.NamedTemporaryFile(dir=dest, suffix=".part", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        for omit in (None, "fit_dashboard.html", "fit_history.csv"):
            if omit:
                members.pop(omit, None)
            info["dashboard_included"] = "fit_dashboard.html" in members
            info["step_table_included"] = "fit_history.csv" in members
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
                archive.writestr("README.txt", "\n".join(summary) + "\n")
                archive.writestr("diagnostics.json", json.dumps(info, allow_nan=False, indent=2))
                for name, content in members.items():
                    archive.writestr(name, content)
            if tmp.stat().st_size < 5_000_000:
                break
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return output


def package(a):
    """Strict output allowlist. Private checkpoints stay outside the review."""
    make_inventory(a)
    load_completed_traces(a)
    update_fit_reports(a)
    flush_report(a)
    export_feedback(read_json(a.output / "v018_metrics.json"), a.output)
    write_json(
        a.output / "training_health.json",
        training_feedback(a),
    )
    rows = feedback_rows(a)
    if rows:
        pd.DataFrame(rows).to_csv(a.output / "model_feedback.csv", index=False, float_format="%.10g")
    note = f"""V018 review. Status {a.report["status"]}. Last completed {a.report.get("last_completed")}.
Open outputs/fit_dashboard.html locally. Choose the exact graph and model.
fit_summary.csv has one row per fit. fit_history.csv contains the recorded steps.
fit_sources.csv covers the frozen raw scorers and recipe evaluations.
Start with outputs/model_feedback.csv, v018_metrics.json and training_health.json.
Compare deployed_vs_full_mean on primary and confirmation for the locked blend against Fusion.
Selected is the independent choice on each mask. Bag is the three-seed V015 reference.
Inspect selection for the screen winner, verification gain and rejection reasons.
Smooth averages recent weights. Lambda adds a truncated swap loss.
Rival adds history-conditioned messages. Rival_ce uses messages with no swap loss.
Compare lambda with smooth, rival with lambda, rival with rival_ce, and rival_ce with smooth.
Sensitivity disables inputs at inference. It cannot replace the matched training comparisons.
Inspect stages.*.experts for denoising likelihood and DirectAU alignment/uniformity.
Inner stopping curves are specific to a stage and model. Probe rows come from training.
The MINI archive omits per-user tables and candidate arrays. The FULL archive includes both.
Review packages exclude private weights, raw interaction data, submission and original IDs.
Keep your private checkpoint directory separately for recovery in a new Kaggle session.
"""
    images = []
    try:
        images = stage_plots(a)
    except Exception as exc:
        log("Optional plots unavailable", type(exc).__name__)
    trace_rows = []
    for tag, stage in a.report["stages"].items():
        experts = stage.get("experts", {})
        for learner, curve in (
            ("denoise", experts.get("denoise", [])),
            ("direct_au", experts.get("direct", {}).get("curve", [])),
        ):
            trace_rows.extend(dict(stage=tag, learner=learner, **row) for row in curve)
    health_rows = expert_health(a.report["stages"])
    if health_rows:
        pd.DataFrame(health_rows).to_csv(
            a.output / "expert_health.csv", index=False, float_format="%.10g"
        )
    if trace_rows:
        pd.DataFrame(trace_rows).to_csv(
            a.output / "expert_learning.csv", index=False, float_format="%.10g"
        )
    tmp = a.output / "V018_FULL_REVIEW.part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.write(ROOT, "source/version_018.py")
        archive.writestr("REVIEW.txt", note)
        for file in getattr(a, "fit_outputs", []):
            archive.write(a.output / file, "outputs/" + file)
        for path in images:
            archive.write(path, "outputs/" + path.relative_to(a.output).as_posix())
        if health_rows:
            archive.write(a.output / "expert_health.csv", "outputs/expert_health.csv")
        if trace_rows:
            archive.write(a.output / "expert_learning.csv", "outputs/expert_learning.csv")
        for file in (
            "v018_metrics.json",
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
    full = a.output / "V018_FULL_REVIEW.zip"
    os.replace(tmp, full)
    small = a.output / "V018_MINI_REVIEW.part"
    with (
        zipfile.ZipFile(full, "r") as src,
        zipfile.ZipFile(small, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as dst,
    ):
        for item in src.namelist():
            if not item.endswith((".npz", "validation_users.csv")):
                dst.writestr(item, src.read(item))
    os.replace(small, a.output / "V018_MINI_REVIEW.zip")


def evaluate(a, name, visible, y, users, models, train_info, seed, split_seed):
    """Reporting only. No fitted weights or decisions come back from here."""
    started = time.monotonic()
    names = dict(visible=fingerprint(visible), hidden=fingerprint(y), users=user_hash(users))
    recipe = train_info["recipe"]
    state_key = digest({name: fit["sha256"] for name, fit in train_info["fits"].items()})
    folder = checkpoint_path(
        a,
        name + "_assessment",
        dict(
            run=a.key,
            signatures=names,
            recipe=recipe,
            seed=seed,
            mask=split_seed,
            weights=state_key,
            deployed=a.report["locked_for_submission"]["weights"],
        ),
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
            reuse_log(a, "V018", stage, "evaluation")
        except (KeyError, TypeError, ValueError, OSError):
            reuse_log(a, "V018", stage, "assessment", "recomputing")
    if not restored:
        q = view(a, stage, visible, users, y, seed, audit=True)
        a.report["active"] = dict(phase="evaluation", stage=stage)
        pred = all_scores(a, q, models, recipe, train_info["selection"])
        summary = assess_outer(folder, q, pred, recipe, a.full_archive)
        summary["sensitivity"] = perturbation_report(a, q, models, pred)
        summary["distribution_audit"] = feature_audit(
            q, (models["fusion"].mu.cpu(), models["fusion"].scale.cpu())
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
            deployed_recipe=a.report["locked_for_submission"]["name"],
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
        inner="Mask 20% for a random block of targets excluded from ranking supervision. Stratify by "
        "visible history. Use 36% for stopping. Split the remainder 60/40 into screening and verification. "
        "Release 40% of verification labels as context only after screening. Rebuild all graph features.",
        training=f"Use {a.passes} disjoint 20% edge bin(s) with two folds each. Rebuild graph learners without "
        "the corresponding targets. Probe up to 160 training queries per view. "
        "New heads use the last three parameter states, eligible from epoch five for standard runs.",
        evidence="Graph and neural sources, adaptive ridge, history features, and signed partial "
        "associations to four of the first sixteen catalog candidates.",
        base_width=D,
        stored_width=STORED,
        rival_fields=list(RIVAL_FIELDS),
        rival_slots=4,
        loss={
            "decoupled_only": list(CLASSIC + FUSION + SMOOTH + RIVAL_CE),
            "decoupled_plus_0_35_top_weighted_swaps": list(PAIR_HEADS),
        },
        ablations={
            "smooth": "three-state average and later eligibility",
            "lambda": "add swap loss",
            "rival_ce": "add messages to smooth",
            "rival": "add both to smooth",
        },
        proposal="Best source rank followed by second rank on the deduplicated union. Local votes "
        "from screened SLIM, two regressions, item cosine and overlap lift. No final quotas.",
        widths=[min(a.pool_size, 320), a.pool_size],
        sources=list(SOURCE_NAMES),
        schema=FEATURES,
        comparisons=NEW_RECIPES,
        selection=RULE,
        monitor="One current fit at a time. Mean training loss over up to 40 updates within an epoch. "
        "Validation on inner stopping users. Training probe in logs only.",
        confirmation="Robustness only. Refit selection with a target-only Bernoulli 12% draw, keeping "
        "at least one visible edge. Compare within this mask. The official mechanism is unknown. "
        "Never feeds submission. No reuse of other-mask weights or labels.",
        submission="Lock primary before outer evaluation. Save one comparison CSV for contextual "
        "if Fusion wins, otherwise Fusion. Retain epochs and approximate update counts on extended refits.",
        archive="All audit positions"
        if a.full_archive
        else "Joint top 20 union plus selected top 40, quantized heads",
    )


def submission_stage(a, x, names, items, target, locked):
    """Fit only the locked families, then validate each private output.
    The alternative is frozen at the same time. Neither output is uploaded.
    """
    full, info = fit_stage(a, x, target, "refit", a.seed + 20000, locked)
    if info["recipe"] != locked:
        raise ValueError("Locked recipe changed")
    recipes = {"selected": locked["weights"]}
    if "challenger" in locked:
        recipes["challenger"] = locked["challenger"]
    # A receipt is valid only for this source, row order, lock and all
    # participating weights. Verify both outputs again after a resume.
    receipt = a.root / "checked_top20.npz"
    meta = a.root / "submission_graph" / "committed.json"
    key = digest([a.key, locked, {h: v["sha256"] for h, v in info["fits"].items()}])
    lists = {}
    ready = False
    if receipt.is_file() and meta.is_file():
        try:
            saved = load_arrays(receipt)
            commit = read_json(meta)
            if (
                saved["key"].item() != key
                or not np.array_equal(saved["users"], target)
                or commit["identity"]["x"] != fingerprint(x)
                or commit["identity"]["run"] != a.key
                or commit["identity"]["users"] != user_hash(target)
            ):
                raise ValueError("Stale receipt")
            for name in recipes:
                ids = saved[name]
                if (
                    ids.shape != (len(target), 20)
                    or ids.dtype.kind not in "iu"
                    or ids.min() < 0
                    or ids.max() >= x.shape[1]
                    or saved[name + "_sha"].item() != hashlib.sha256(ids.tobytes()).hexdigest()
                ):
                    raise ValueError("Invalid recommendation receipt")
                check_queries(x, target, ids, None)
                lists[name] = ids
            a.report["submission_shift"] = json.loads(saved["shift"].item())
            record_stage(a, "submission_graph", dict(commit, restored=True))
            reuse_log(a, VERSION, "submission_graph", "checked recommendations")
            ready = True
        except (KeyError, ValueError, OSError, IndexError, TypeError, EOFError, zipfile.BadZipFile):
            reuse_log(a, VERSION, "submission_graph", "receipt", "recomputing")
            lists.clear()
    if not ready:
        q = view(a, "submission_graph", x, target, None, a.seed + 20900)
        scores = all_scores(a, q, full, locked)
        shifts = {}
        for family, heads in (
            ("bag", CLASSIC),
            ("fusion", FUSION),
            ("smooth", SMOOTH),
            ("lambda", LAMBDA),
            ("rival", RIVAL),
            ("rival_ce", RIVAL_CE),
        ):
            chosen = next((full[h] for h in heads if h in full), None)
            if chosen is not None:
                shifts[family] = feature_audit(q, (chosen.mu.cpu(), chosen.scale.cpu()))
                shifts[family]["normalizers_from"] = chosen.name
        a.report["submission_shift"] = shifts
        for name, weights in recipes.items():
            if name == "selected":
                z = scores[name]
            else:
                z = blend(scores, weights, a.pool_size)
                cold = q["history"] == 0
                z[cold] = q["f"][cold, :, 1]
            if not np.isfinite(z).all():
                raise ArithmeticError("Invalid submission scores")
            order = np.argsort(-z, axis=1, kind="stable")[:, :20]
            lists[name] = np.take_along_axis(q["ids"], order, axis=1)
            check_queries(x, target, lists[name], None)
            del z
        del q, scores
    a.report["active"] = dict(phase="submission checks")
    # Top 20 are already sorted by model score and retrieval tie-breaker.
    order = np.broadcast_to(-np.arange(20, dtype=np.float32), (len(target), 20))
    for name, ids in lists.items():
        role = "submission" if name == "selected" else "challenger_submission"
        data = {"ids": ids, "users": target}
        a.report[role] = write_submission(a, x, data, order, names, items, target, name)
        log("Submission validated", a.report[role])
    if "challenger" in lists:
        first = lists["selected"]
        second = lists["challenger"]
        a.report["challenger_submission"].update(
            recipe=locked["alternative"],
            experimental=locked["alternative"] != "full_mean",
            changed_orders=int((first != second).any(1).sum()),
            changed_sets=int((np.sort(first, axis=1) != np.sort(second, axis=1)).any(1).sum()),
        )
    if not ready and not any(
        a.report[r]["filled_rows"] for r in ("submission", "challenger_submission") if r in a.report
    ):
        hashes = {
            j + "_sha": np.asarray(hashlib.sha256(ids.tobytes()).hexdigest()) for j, ids in lists.items()
        }
        save_arrays(
            receipt,
            users=target,
            key=np.asarray(key),
            shift=np.asarray(json.dumps(a.report["submission_shift"], default=serial, allow_nan=False)),
            **lists,
            **hashes,
        )
    a.report["last_completed"] = "submission"
    del full
    clear(a)
    retire(a, ["submission_graph"])
    package(a)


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
    a.original = {}
    if not a.no_resume:
        restore_portable(a, identity)
        if not a.no_previous:
            find_original(a, identity)
            for old_version in ("v015", "v014"):
                base = a.previous_dir or a.checkpoint_dir.parent / old_version
                matches = discover(a, identity, old_version, base)
                a.previous.extend((path, key, old_version.upper()) for path, key in matches)
    a.report.update(dataset=data, identity=identity, checkpoint_root=str(a.root), protocol=protocol(a))
    log("Checkpoints", a.root)
    free = shutil.disk_usage(a.root).free / GIB
    log("Available checkpoint space GiB", round(free, 2))
    if free < 15 and a.passes >= 2:
        log(
            "Disk space may be tight. A fresh workspace with trusted earlier checkpoints mounted read-only can help."
        )
    flush_report(a)
    preview_feedback(a)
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
        submission_stage(a, x, names, items, target, locked)
    if a.mode != "submit" and not a.skip_confirmation:
        visible, truth = stress_split(x, target, a.confirmation_seed)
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
        requested = a.device
        a.report["requested_device"] = requested
        a.device = "cpu"
        if requested != "cpu":
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable")
                probe = torch.ones((2, 2), device="cuda", dtype=torch.float32)
                check = torch.sparse.mm(probe.to_sparse(), probe)
                if float((probe @ check)[0, 0]) != 4.0:
                    raise ArithmeticError("CUDA arithmetic failed")
                del probe, check
                a.device = "cuda"
                a.gpu_ready = True
            except Exception as exc:
                if requested == "cuda":
                    raise RuntimeError("CUDA was explicitly required but failed initialization") from exc
                a.report["cuda_probe"] = "CPU fallback after " + type(exc).__name__
                log("CUDA not ready, using CPU", type(exc).__name__)
        config["device"] = a.device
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
        a.monitor = scoped_monitor(LiveMonitor, a)(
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
        if a.mode != "validate" and not (a.output / "submission_v018.csv").is_file():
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
        try:
            package(a)
        except Exception:
            # A failure in the private inventory or report must not prevent a
            # small diagnostic export, and never hide the original exception.
            with contextlib.suppress(Exception):
                export_feedback(a.report, a.output)
        raise


if __name__ == "__main__":
    main()
