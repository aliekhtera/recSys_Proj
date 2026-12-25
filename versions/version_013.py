"""V013 | Masked graph retrieval, conditional peer evidence and top-20 ranking.

This file trains every component from the competition CSVs. No pretrained
weights, earlier scores, notebooks or scripts are needed. Recommended run:
--mode both --device cuda --threads 4 --seed 42

The original 448 candidates are kept as a prefix. Two graph embedding
heads retrieve additional items outside this prefix. They also contribute
scores for the original candidates. A query-specific ridge fit estimates
how much support survives removal of a history item or a crucial peer.
A pair of control networks and the binary tree use the original feature set
and training width. Three challenger networks and a residual LambdaRank
reranker compete on a wider list. Inner users determine all training lengths
and the ensemble. Outer labels are reserved for the final diagnostics.
The full refit uses the same recipe with newly generated masked examples.

The fixed runner can launch this script by itself. No earlier run is imported.
Only the three competition CSVs are read. There is no upload or network access.

Training has three levels. The outer holdout is used for reporting only. Remove
the inner evaluation edges before training either stage. To construct a ranker
example, first hide its labels. From the REMAINING graph draw a separate mask
to teach a compact model to score unseen items everywhere in the catalog.
The graph statistics for that model are rebuilt without its teaching edges.
Restore just those teaching edges, freeze the model, and score every visible,
unseen item. At no point are ranker labels inserted into a candidate list.
Do the same inside the final refit, with the previously locked training lengths.

Model assumptions
* No interpretation of IDs, row order, time, metadata or geography.
* An unseen pair is a comparison example, never a recorded dislike.
* A peer can draw from multiple overlapping interests. Compare the posterior
  allocations of BOTH edges through the peer. Score longer bridges separately.
* Signed two-sided filters, degree-weighted paths and plain positive diffusion
  have distinct roles. Evaluate their individual lists at identical depth.
* The context and cutoff models match the previous feature set. The new
  challengers add structural evidence, message passing or feature crosses.
* Compare retrieval at a fixed 320 and separately at the actual pool size.
  Zero-hit queries count. No claims about leaderboard performance are inferred.

Implemented here from the methods and equations. References for the ideas
  Hofmann & Puzicha, latent classes https://ijcai.org/proceedings/1999/98
  Hofmann, probabilistic latent semantic analysis https://arxiv.org/abs/1301.6705
  Cooper et al., walks https://archives.iw3c2.org/www2014/proceedings/companion/p811.pdf
  Personalized graph filtering https://arxiv.org/abs/2302.02113
  FaGSP parallel filters (order 2) and a regularized alternative to
  its cascaded filter using EASE residuals https://arxiv.org/abs/2402.08426
  ClusterGCF, motivation for interest-specific graph propagation
      https://arxiv.org/abs/2404.10321
  SL@K, motivation for an auxiliary loss https://arxiv.org/abs/2508.05673
  False negative weighting, motivation https://arxiv.org/abs/2601.04291
  These are adaptations. No external recommender or pretrained model is used.
  Steck, EASE https://arxiv.org/abs/1905.03375
  Hu, Koren & Volinsky, implicit ALS https://doi.org/10.1109/ICDM.2008.22
  Local graph evidence https://arxiv.org/abs/2203.15789
  Zaheer et al., Deep Sets https://arxiv.org/abs/1703.06114
  Ning & Karypis, SLIM https://doi.org/10.1109/ICDM.2011.134
  Velickovic et al., graph attention https://arxiv.org/abs/1710.10903
  Candidate graph and aggregation rules below are task-specific adaptations.
  He et al., LightGCN https://arxiv.org/abs/2002.02126
  Wang et al., DCN V2 https://arxiv.org/abs/2008.13535
  Qin et al., A General Approximation Framework for Direct Optimization of
      Information Retrieval Measures (Information Retrieval, 2010).
  Burges et al., Learning to Rank with Nonsmooth Cost Functions (2006).
  Ke et al., LightGBM (NeurIPS 2017), supervised reranking only.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.linalg.lapack import spotrf, spotri
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from numba import njit

VERSION = "V013"
PATCH = "masked_graph_1"
ROOT = Path(__file__).resolve()
CHANNELS = ("ease", "als", "rare", "walk", "sharp", "wide", "bridge5",
            "diffuse7", "topic", "lift", "signed_item", "signed_user",
            "cascade", "same_interest", "interest_bridge")
WEIGHTS = (1.4, 1., 1., 1.1, .65, .9, .75, .45, .5, .5, 1., 1., 1., 1., .65)
CLASSIC = 10  # Fixed reference contains only the original ten channels.
DISC = 1. / np.log2(np.arange(2., 22.))
IDCG = np.r_[0., DISC.cumsum()]
SLOTS = 3
TOKEN = 7
PATH_COLS = ("paths", "distinct_history", "distinct_consumers", "two_hist_one_peer",
             "two_peers_one_hist", "redundant_paths", "max_joint", "mass_joint",
             "strong_peer_mass", "max_peer_cos", "max_item_cos", "rare_path_mass",
             "peer_fraction", "history_fraction", "peer_concentration",
             "item_concentration", "matched_peer_degree", "matched_item_degree",
             "peer_best_fraction", "item_best_fraction")
SIGNALS = list(CHANNELS) + [
    "log_hist", "log_pop", "prior", "user_entropy", "item_entropy",
    "profile_mean", "profile_sd", "audience_mean", "audience_sd",
    "pop_gap", "activity_gap", "als_user", "als_item", "topic_affinity",
    "within_user_mass", "within_item_mass", "indirect_fraction", "direct",
    "walk_diff", "topic_surprise", "user_density", "item_density",
    "retained_path_mass", "signed_agreement", "item_filter_survival",
    "user_filter_survival", "indirect_interest_only", "interest_concentration"]
BASE_COLS = (["catalog_logit", "catalog_z", "catalog_rank", "catalog_margin",
              "vote20", "vote100", "rrf", "rank_std"]
             + SIGNALS + [f"{s}_{k}" for s in CHANNELS for k in ("rank", "near_best")])
CONTEXT = ["topic_max", "topic_avg", "topic_top3", "topic_dispersion",
           "als_max", "als_avg", "als_top3", "als_dispersion",
           "topic_close", "topic_gap", "topic_and_als", "topic_rare",
           "focus_concentration", "focus_match", "peak_interest", "interest_agreement"]
BASE_COLS += CONTEXT
FEATURES = BASE_COLS + list(PATH_COLS) + [
    f"{side}{s+1}_{field}" for side in ("peer", "history") for s in range(SLOTS)
    for field in ("support", "degree", "cosine", "conditional", "strength", "joint", "latent")]
CONTROL_D = len(FEATURES)
P = len(BASE_COLS)
T = P + len(PATH_COLS)
MOTIF_COLS = [
    "motif_multi_peers", "motif_deep_peers", "motif_multi_rate",
    "motif_multi_log_odds", "motif_peak_surprise", "motif_sum_surprise",
    "motif_overlap_residual", "motif_joint_rarity", "motif_peak_rarity",
    "motif_single_coherence", "motif_retained_pairs", "motif_unique_pairs",
    "motif_repeated_pairs", "motif_rectangles", "motif_best_pair_rate",
    "motif_mean_pair_rate", "motif_corroborated_share"
]
MOTIF_DIM = len(MOTIF_COLS)



SLIM_COLS = ["local_elastic","local_relative","local_rank","local_cutoff_gap","local_active"]
ANCHOR_COLS = ("anchor_peak","anchor_fresh_peak","anchor_shared_peak",
               "anchor_mean","anchor_fresh_mean","anchor_rarity",
               "anchor_links","anchor_fresh_links","anchor_known_viewers",
               "anchor_new_viewers","anchor_coverage","anchor_outside_share")
ANCHOR_DIM = len(ANCHOR_COLS)
NEIGHBORS, EDGE_WIDTH = 3, 6
NET_NAMES = ("context","cutoff","evidence","slate","cross")
LEGACY_MODELS = ("catalog","context","cutoff","tree")
LATENT_HEADS = ("latent_cf","latent_hist")
LATENT_COLS = [f"{h}_{f}" for h in LATENT_HEADS for f in
               ("raw","z","log_rank","margin20","near_best")]
LATENT_COLS += ["latent_min_z","latent_disagreement","latent_vs_catalog","outside_prefix"]
LOCAL13_COLS = [
    "conditional_score", "conditional_excess_z", "conditional_explained",
    "conditional_beta_peak", "conditional_negative_mass", "conditional_anchor_loss",
    "conditional_after_anchor", "conditional_anchor_concentration",
    "conditional_peer_loss", "conditional_after_peer", "conditional_peer_concentration",
    "conditional_peer_gain",
]
LOCAL13_DIM = len(LOCAL13_COLS)
FEATURES += MOTIF_COLS + SLIM_COLS + list(ANCHOR_COLS)
STRUCT_D = len(FEATURES)
FEATURES += LOCAL13_COLS + LATENT_COLS
POINT_D = len(FEATURES)
FEATURES += [f"link_{j}_{field}" for j in range(NEIGHBORS) for field in
             ("position","mass","cosine","outside","rarity","conditional")]
D = len(FEATURES)
if CONTROL_D != 159 or T+2*SLOTS*TOKEN != CONTROL_D or D != POINT_D+NEIGHBORS*EDGE_WIDTH:
    raise ValueError("Inconsistent feature layout")


def log(*args):
    print("[V013]", *args, flush=True)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False,
                              default=lambda v: v.item() if isinstance(v, np.generic) else str(v)),
                   encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path, obj):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_state(path, device="cpu"):
    # Only our own tensors, numeric values and basic dictionaries are deserialized.
    return torch.load(path, map_location=device, weights_only=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def choose_args():
    p = argparse.ArgumentParser(description="V013 full-catalog retrieval")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-seed", type=int, default=106139)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoint-dir", type=Path,
                   default=Path("/kaggle/working/recsys_checkpoints/v013"))
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--passes", type=int, default=2, choices=[1,2,3])
    p.add_argument("--keep-features", action="store_true",
                   help="Keep large matrices even after committing fitted models and final outputs.")
    p.add_argument("--pool-size", type=int, default=448)
    p.add_argument("--discovery", type=int, default=32,
                   help="Extra items from the two graph heads, outside the base shortlist")
    p.add_argument("--latent-epochs", type=int, default=30)
    p.add_argument("--tune-users", type=int, default=4000)
    p.add_argument("--topics", type=int, default=160)
    p.add_argument("--spectral-rank", type=int, default=256)
    p.add_argument("--em-steps", type=int, default=22)
    p.add_argument("--als-steps", type=int, default=12)
    p.add_argument("--router-epochs", type=int, default=9)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--infer-batch", type=int, default=64)
    p.add_argument("--no-tree", action="store_true")
    p.add_argument("--stream-features", action="store_true",
                   help="Always stream ranker batches from the memory map, even with spare GPU memory")
    p.add_argument("--quick", action="store_true", help="Reduced diagnostic run. Full EASE memory still needed.")
    a = p.parse_args()
    if min(a.threads, a.epochs, a.patience, a.infer_batch, a.als_steps, a.tune_users,
           a.router_epochs, a.em_steps, a.spectral_rank) < 1 or a.topics < 4 or a.pool_size < 20:
        p.error("Need positive counts, >=4 topics and >=20 candidates")
    if a.latent_epochs < 1 or a.discovery < 0:
        p.error("Use a positive latent epoch count and nonnegative discovery size")
    if a.pool_size + a.discovery > 2048:
        p.error("Use a pool of at most 2048 for exact float16 neighbor positions")
    if a.quick:
        a.passes, a.pool_size, a.epochs, a.als_steps = 1, min(a.pool_size, 96), 3, 2
        a.topics, a.em_steps, a.router_epochs = 32, 4, 2
        a.spectral_rank = min(48,a.spectral_rank)
        a.tune_users = min(300, a.tune_users)
        a.discovery = min(a.discovery,12)
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("Enable a Kaggle GPU or set --device cpu")
    a.output.mkdir(parents=True, exist_ok=True)
    return a


def read_data(folder):
    f = pd.read_csv(folder / "data_train.csv", usecols=["UserID", "ItemID"], dtype=str)
    t = pd.read_csv(folder / "data_target_users_test.csv", dtype=str).UserID
    s = pd.read_csv(folder / "alg_sample_submission.csv", dtype=str)
    if list(s.columns) != ["UserID", "item_list"] or not s.UserID.is_unique or not t.is_unique:
        raise ValueError("Expected a unique target list and UserID,item_list in sample")
    if f.isna().any().any() or t.isna().any() or set(t) != set(s.UserID):
        raise ValueError("Missing IDs or disagreement between sample and target users")
    # Numeric sort only reproduces the historical CSR edge ordering for the mask.
    # All identifiers remain strings for output.
    user = sorted(set(f.UserID).union(t), key=lambda z: (int(z), z))
    item = sorted(set(f.ItemID), key=lambda z: (int(z), z))
    u = {v: i for i, v in enumerate(user)}
    j = {v: i for i, v in enumerate(item)}
    x = sp.csr_matrix((np.ones(len(f), np.float32),
                       (f.UserID.map(u).to_numpy(), f.ItemID.map(j).to_numpy())),
                      shape=(len(user), len(item)))
    x.sum_duplicates()
    x.data.fill(1.)
    x.sort_indices()
    return x, s.UserID.to_numpy(), np.asarray(item), s.UserID.map(u).to_numpy(np.int64)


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
    m[np.random.default_rng(seed).permutation(x.nnz)[:round(.2*x.nnz)]] = True
    return partition(x, m)


def selection_mask(x, group, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros(x.nnz, bool)
    for u in group:
        lo, hi = x.indptr[u:u+2]
        mask[lo:hi] = rng.random(hi-lo) < .2
    return partition(x, mask)


class LocalMonitor:
    """Subprocess fallback. The notebook supplies the real LiveMonitor."""
    def __init__(self, output_dir, version, **kwargs):
        self.out, self.history = output_dir, []
        self.best_value, self.best_step, self.should_stop = -1., 0, False

    def log_batch(self, step, **kw):
        self.history.append(dict(event="batch", step=step, **kw))

    def log_validation(self, step, ndcg_at_20, recall_at_20, candidate_recall, **kw):
        ok = ndcg_at_20 > self.best_value
        if ok:
            self.best_value, self.best_step = ndcg_at_20, step
        r = dict(event="validation", step=step, val_ndcg_at_20=ndcg_at_20,
                 val_recall_at_20=recall_at_20, candidate_recall=candidate_recall,
                 is_best=ok, **kw)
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
    return torch.sparse_coo_tensor(ix, torch.from_numpy(c.data), x.shape,
                                   device=device).coalesce()


@torch.no_grad()
def als(x, d, steps, path, seed):
    """CPU implicit least squares. Confidence is 1+32 for positives."""
    device = torch.device("cpu")
    best = path / "als.pt"
    if best.exists():
        r = load_state(best, device)
        return r["u"], r["v"]
    seed_all(seed)
    v = torch.randn(x.shape[1], d, device=device, dtype=torch.float32) * .04
    eye = torch.eye(d, device=device, dtype=torch.float32)

    def buckets(z):
        deg = np.diff(z.indptr)
        for power in range(int(deg.max()).bit_length()):
            ids = np.flatnonzero((deg >= 2**power) & (deg < 2**(power+1)))
            width = min(int(deg.max()), 2**(power+1)-1)
            batch = min(2048, max(1, 200000//width))
            for start in range(0, len(ids), batch):
                users = ids[start:start+batch]
                off = np.arange(int(deg[users].max()))[None, :]
                ok = off < deg[users, None]
                idx = np.where(ok, z.indptr[users, None]+off, 0)
                yield (torch.as_tensor(users, device=device),
                       torch.as_tensor(z.indices[idx], dtype=torch.long, device=device),
                       torch.as_tensor(ok, device=device))

    def solve(y, packs, n):
        base = y.T @ y + 12.*eye
        r = y.new_zeros(n, d)
        for users, idx, valid in packs:
            a = y[idx] * valid.unsqueeze(2)
            lhs = base + 32.*a.transpose(1, 2).bmm(a)
            rhs = 33.*a.sum(1, keepdim=True).transpose(1, 2)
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
    for step in range(start+1, steps+1):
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
    den = np.ones(len(ptr)-1, np.float32)
    weight = np.ones(len(idx), np.float32)
    for i in range(len(den)):
        first, end = ptr[i], ptr[i+1]
        total, x1, x2 = 0., 0., 0.
        for a in range(first, end):
            u = idx[a]
            hx = 0.
            for b in range(first, end):
                hx += inv[u, idx[b]]
            total += hx
            r = hx / max(1.e-10,inv[u,u])
            x1 += r
            x2 += r*r
            weight[a] = r
        den[i] -= total
        n = end-first
        if n:
            mu = x1/n
            # Gentle width floor and shrinkage protect rare or uniform items.
            sd = math.sqrt(max(0.,x2/n-mu*mu)+.05**2)
            amp = .45*n/(n+6.)
            for a in range(first,end):
                extra = max(0., (weight[a]-mu)/sd)
                weight[a] = 1. + amp*math.tanh(extra)
    return den, weight


def residual_projection(xt, weights, a, folder, seed):
    """Smooth the enhanced graph in a learned low-dimensional subspace.

    Inspired by FaGSP's cascaded branch. Replace a bottom singular-vector
    decomposition with regularized residuals on *visible* edges only.
    Use a seeded randomized range finder, with small dense solves on CPU.
    """
    file = folder/"projection.npz"
    if file.is_file():
        z = load_arrays(file)
        return z["left"], z["right"]
    r = sp.csr_matrix((weights, xt.indices, xt.indptr),shape=xt.shape).T.tocsr()
    n,m = r.shape
    rank = min(a.spectral_rank, min(n,m))
    width = min(rank+24,min(n,m))
    du = np.asarray(r.sum(1)).ravel()+3.
    di = np.asarray(r.sum(0)).ravel()+3.
    source = r.multiply((1./np.sqrt(di))[None,:]).tocsr()
    b = source.multiply((1./np.sqrt(du))[:,None]).tocsr()
    bt = b.T.tocsr()
    def orth(x):
        return np.ascontiguousarray(scipy.linalg.qr(x,mode="economic",
                                                   check_finite=False)[0],dtype=np.float32)
    omega = np.random.default_rng(seed).standard_normal((m,width),dtype=np.float32)
    q = orth(b @ omega)
    for _ in range(1 if a.quick else 3):
        q = orth(b @ (bt @ q))
    z = bt @ q
    gram = (z.T @ z).astype(np.float64)
    eig, vec = np.linalg.eigh(gram)
    # Only keep resolved singular directions. Degenerate components
    # receive zero weight and never produce unbounded scores.
    eig = eig[-rank:]
    change = (vec[:,-rank:]/np.sqrt(eig.clip(1.e-8))).astype(np.float32)
    change[:,eig<1.e-8] = 0.
    v = z @ change
    left = np.ascontiguousarray(source @ v, dtype=np.float32)
    right = np.ascontiguousarray(v*np.sqrt(di)[:,None], dtype=np.float32)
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
        block = (z[start:start+512] @ zt).toarray()
        gram[start:start+len(block)] = block
    gram[np.diag_indices(n)] += 65.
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
        j = min(n, i+512)
        inverse[:i, i:j] = inverse[i:j, :i].T
        tile = inverse[i:j, i:j]
        r, c = np.triu_indices(j-i, 1)
        tile[r, c] = tile[c, r]
    return torch.from_numpy(inverse.T)


@njit
def insert_token(buf, ids, offset, key, ident, support, degree, cosine, cond, strength, joint):
    # Slots are ranked by normalized overlap, but the network pools them as a set.
    pos = SLOTS
    while pos > 0 and key > buf[(offset+pos-1)*TOKEN+6]:
        pos -= 1
    if pos == SLOTS:
        return
    pos += offset
    for j in range(offset+SLOTS-1, pos, -1):
        ids[j] = ids[j-1]
        for k in range(TOKEN):
            buf[j*TOKEN+k] = buf[(j-1)*TOKEN+k]
    ids[pos] = ident
    k = pos*TOKEN
    buf[k], buf[k+1] = math.log1p(support), math.log1p(degree)
    buf[k+2], buf[k+3] = cosine, cond
    buf[k+4], buf[k+5], buf[k+6] = math.log1p(strength), math.log1p(joint), key


@njit
def paths(up, ui, ip, iu, users, candidates):
    """Enumerate the induced graph between H(u) and consumers(i).
    Linked lists store intersections once per query. No degree truncation in
    the counts. The final summaries and strongest tokens have bounded size.
    """
    batch, width = candidates.shape
    features = np.zeros((batch, width, 20 + 2*SLOTS*TOKEN), np.float32)
    token_ids = np.full((batch, width, 2*SLOTS), -1, np.int32)
    degree = np.diff(up)
    pop = np.diff(ip)
    head = np.full(len(degree), -1, np.int32)
    count = np.zeros(len(degree), np.int32)
    sim = np.zeros(len(degree), np.float32)
    for b in range(batch):
        u = users[b]
        h = ui[up[u]:up[u+1]]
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
            for p in range(ip[j], ip[j+1]):
                v = iu[p]
                count[v] += 1
                sim[v] += 1./math.sqrt(2.+pop[j])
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
            pair_h = pair_v = cross = max_joint = mass = 0.
            strong = best_peer = best_hist = rare = 0.
            sum_dv = sum_dh = max_v = max_h = 0.
            for p in range(ip[i], ip[i+1]):
                v = iu[p]
                k = count[v]
                if k == 0:
                    continue
                peers += 1
                total += k
                pair_h += k*(k-1)*.5
                dv = degree[v]
                vc = k / math.sqrt((nh+2.)*(dv+2.))
                sum_dv += math.log1p(dv)
                max_v = max(max_v, k)
                best_peer = max(best_peer, vc)
                strong += vc*vc
                q = head[v]
                while q != -1:
                    a = hid[q]
                    co[a] += 1
                    power[a] += 1./math.sqrt(dv+2.)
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
                pair_v += k*(k-1)*.5
                dh = pop[j]
                hc = k / math.sqrt((ni+2.)*(dh+2.))
                hs = power[a] / math.sqrt(dh+3.)
                sum_dh += math.log1p(dh)
                max_h = max(max_h, k)
                best_hist = max(best_hist, hc)
                rare += hs
                mass += hc*joint[a]
                insert_token(buf, ids, SLOTS, hc + .2*hs, j, k, dh, hc,
                             k/(dh+1.), hs, joint[a])
            for p in range(ip[i], ip[i+1]):
                v = iu[p]
                k = count[v]
                if not k:
                    continue
                dv = degree[v]
                vc = k / math.sqrt((nh+2.)*(dv+2.))
                vs = sim[v] / math.sqrt(dv+3.)
                q = head[v]
                js = 0.
                while q != -1:
                    a = hid[q]
                    hc = co[a]/math.sqrt((ni+2.)*(pop[h[a]]+2.))
                    max_joint = max(max_joint, hc*vc)
                    cross += (k-1.)*(co[a]-1.)
                    js += hc
                    q = nxt[q]
                insert_token(buf, ids, 0, vc+.2*vs, v, k, dv, vc,
                             k/(dv+1.), vs, js)
            f[0], f[1], f[2] = math.log1p(total), math.log1p(hist), math.log1p(peers)
            f[3], f[4], f[5] = math.log1p(pair_h), math.log1p(pair_v), math.log1p(cross)
            f[6], f[7], f[8] = max_joint, math.log1p(mass), math.log1p(strong)
            f[9], f[10], f[11] = best_peer, best_hist, math.log1p(rare)
            f[12], f[13] = peers/ni, hist/nh
            f[14], f[15] = (2*pair_h+total)/(total*total), (2*pair_v+total)/(total*total)
            f[16], f[17] = sum_dv/peers, sum_dh/hist
            f[18], f[19] = max_v/total, max_h/total
    return features, token_ids


def audience(z, values):
    den = np.maximum(np.diff(z.indptr), 1)
    y = np.log1p(values.astype(np.float32))
    mu = (z @ y) / den
    sd = np.sqrt(np.maximum((z @ (y*y)) / den - mu*mu, 0.))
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


def clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
    final = path/"mixture.pt"
    if final.is_file():
        r = load_state(final, a.device)
        return r["theta"], r["phi"], r["item"], r["trace"]
    seed_all(seed)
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
        h = torch.sparse.mm(sx, seedvec)/(du[:, None]+2.)
        seedvec = torch.sparse.mm(tx, h)/(di[:, None]+2.)
        seedvec -= (seedvec*base).sum(0, keepdim=True)
        seedvec = F.normalize(seedvec, dim=1)
    item = torch.softmax(seedvec*(math.sqrt(k)*2.4), 1)
    counts = item*di[:, None]
    phi = F.normalize(counts+8.*base, p=1, dim=0)
    theta = normalize_rows(torch.sparse.mm(sx, item)+.5/k)
    trace = []
    for step in range(1, a.em_steps+1):
        denom = torch.empty(x.nnz, device=dev)
        for b in range(0, x.nnz, 65536):
            sl = slice(b, b+65536)
            denom[sl] = (theta[u[sl]] * phi[i[sl]]).sum(1)
        denom.clamp_min_(1e-15)
        if step in {1, a.em_steps//2, a.em_steps}:
            trace.append(dict(step=step, observed_nll=float(-denom.log().mean())))
        w = torch.sparse_coo_tensor(sx.indices(), denom.reciprocal(), (n, m),
                                    device=dev, is_coalesced=True)
        users = theta*torch.sparse.mm(w, phi)
        counts = phi*torch.sparse.mm(w.transpose(0,1).coalesce(), theta)
        mass = counts.sum(0, keepdim=True)/x.nnz
        theta = normalize_rows(users + .45*mass + .05/k)
        phi = F.normalize(counts + 6.*base, p=1, dim=0)
    item = normalize_rows(counts+.3*mass+.02/k)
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
    scale = (torch.as_tensor(du, dtype=torch.float32, device=device) + 2.).pow(-.25)
    row = torch.empty((x.nnz, keep), dtype=torch.long, device=device)
    val = torch.empty((x.nnz, keep), dtype=torch.float32, device=device)
    mass = torch.empty(x.nnz, dtype=torch.float32, device=device)
    step = max(1, min(32768, (1 << 23) // k))
    for lo in range(0, x.nnz, step):
        sl = slice(lo, lo+step)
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
    info = dict(topics=k, retained_topics=keep, active_rows=nr, edges=int(x.nnz),
                mean_retained_mass=float(observed.mean()),
                p10_retained_mass=float(np.quantile(observed, .1)),
                tail_edges=int(tail.sum()),
                mean_retained_mass_item_degree_le5=float(observed[tail].mean()) if tail.any() else None)
    return z, zt, info


@torch.no_grad()
def interest_paths(z, zt, history_weighted):
    """Compute (history_weighted @ z.T) @ z, leaving seen-item masking to the caller."""
    # Cap the dense intermediate at 64 MiB for normal graph sizes.
    chunk = max(1, (1 << 24) // max(1, z.shape[0]))
    out = torch.empty_like(history_weighted)
    for lo in range(0, len(history_weighted), chunk):
        sl = slice(lo, lo+chunk)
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
        u, v = als(x, 48 if a.quick else 112, a.als_steps, folder, seed)
        self.au, self.ai = u.to(a.device), v.to(a.device)
        self.un, self.inorm = self.au.norm(dim=1), self.ai.norm(dim=1)
        log(folder.parent.name, folder.name, "mixture model")
        theta, phi, item, self.trace = communities(x, a, folder, seed+1)
        self.theta, self.phi = theta, phi
        self.z, self.zt, self.interest_info = interest_incidence(x, theta, phi, a.device)
        log(folder.name, "topic graph rows", self.interest_info["active_rows"],
            "retained mass", round(self.interest_info["mean_retained_mass"], 4))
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
        self.h = inv.index_select(0, torch.as_tensor(users, dtype=torch.long, device="cpu")).to(a.device)
        del inv
        log(folder.name, "residual projection, rank", a.spectral_rank)
        left, right = residual_projection(self.xt, weights, a, folder, seed+17)
        self.left, self.right = self.ft(left[users]), self.ft(right)
        self.sx, self.tx = sparse(x, a.device), sparse(self.xt, a.device)
        du, di = np.diff(x.indptr), np.diff(self.xt.indptr)
        self.pop, self.degree = self.ft(di), self.ft(du)
        self.active = di > 0
        self.hp, self.hs = map(self.ft, audience(x, di))
        self.ap, self.asp = map(self.ft, audience(self.xt, du))
        self.lp, self.ld = self.pop.log1p(), self.degree.log1p()
        self.raw_i = 1./(self.pop+3.).sqrt()
        self.raw_u = 1./(self.degree+2.).sqrt()
        self.pu, self.pi = 1./(self.degree+3.), 1./(self.pop+3.)
        self.return_diag = self.votes(self.pu[None, :])
        self.du = self.degree.clamp_min(1.).rsqrt()
        self.di = self.pop.clamp_min(1.).rsqrt()
        self.rrw = self.ft(WEIGHTS)
        self.n_visible = int(self.active.sum())
        self.history = du
        self.limits = self.n_visible-du[users]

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
            return self.votes(self.peers(y*self.di)*self.du.square())*self.di
        rg = item_step(seen)
        item = 2.*rg - item_step(rg)
        h = self.peers(seen*self.di.square())*self.du*self.du[u,None]
        hh = self.peers(self.votes(h*self.du)*self.di.square())*self.du
        hr = self.votes(h)
        user = 2.*hr - self.votes(hh)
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
        mat[rows,u] = 0
        ease = -self.votes(mat)*65./self.den
        als_score = self.au[u] @ self.ai.T
        cascade = self.left[start:stop] @ self.right.T
        # The unpenalized three-edge mass previously available only AFTER
        # shortlisting. All direct paths through less active middle nodes count.
        evidence = self.peers(seen*self.raw_i)
        evidence[rows,u] = 0
        rare = self.votes(evidence*self.raw_u)
        sharp = self.votes((evidence*self.raw_u).pow(2.6))/(self.pop+2.).pow(.18)
        wide = self.votes((evidence*self.raw_u).pow(1.35))/(self.pop+2.).pow(.31)
        walk = self.votes(self.peers(seen*self.pi.pow(.60))*self.pu.pow(.65))
        walk = walk/(self.pop+3.).pow(.25)

        # u-h-v-j-w-i. Require j outside history, v != w and j != i.
        # Subtract the v=w contribution, subtract j=i, then add back their
        # intersection. On unseen endpoints this is exact for these weights.
        peer = self.peers(seen*self.pi)*self.pu
        peer[rows,u] = 0
        three = self.votes(peer).masked_fill(mask, 0.)
        middle = three*self.pi
        no_repeat = self.peers(middle)-peer*self.peers((~mask).float()*self.pi)
        five = (self.votes(no_repeat*self.pu) - middle*self.return_diag
                + self.votes(peer*self.pu)*self.pi)
        five.masked_fill_(mask, 0.).clamp_min_(0.)
        # One more item diffusion with the diagonal removed. This last
        # transition need not avoid every previously visited node.
        t = five*self.pi
        seven = (self.votes(self.peers(t)*self.pu)-t*self.return_diag).clamp_min_(0.)
        # Condition the path u-j-v-i on how strongly v's allocations for
        # j and i agree. This can suppress a path across unrelated interests.
        shared = interest_paths(self.z, self.zt, seen*self.raw_i).masked_fill_(mask, 0.)
        frac = (shared/rare.clamp_min(1e-10)).clamp_(0.,1.)
        # A distinct positive branch for items without a short path.
        # Here the bridge must be unseen. Remove j=i in the second walk.
        # For an endpoint lacking a direct path, v=w is already impossible.
        middle = shared*self.pi
        long_interest = (self.votes(self.peers(middle)*self.pu)
                         - middle*self.return_diag).clamp_min_(0.)
        long_interest = long_interest/(self.pop+3.).pow(.42)
        si, su, short_i, short_u = self.filters(seen, u)
        topic = self.theta[u] @ self.phi.T
        lift = topic/(self.pop+4.).pow(.55)
        affinity = self.ut[u] @ self.it.T
        channels = [ease, als_score, rare, walk, sharp, wide,
                    five/(self.pop+3.).pow(.28), seven/(self.pop+3.).pow(.42), topic, lift,
                    si, su, cascade, shared, long_interest]
        # Only visible, unseen items enter the normalizers or ranks.
        def norm(s):
            t0 = s.masked_fill(mask, 0.)
            return t0/t0.abs().amax(1, keepdim=True).clamp_min(1e-10)
        base = [torch.asinh(15.*norm(s)) for s in channels]
        def rep(s):
            return s[u, None]
        lp, ld = self.lp[None, :], rep(self.ld)
        prior = lp+ld-math.log(4.*self.x.nnz)
        base.extend([ld, lp, prior, rep(self.ue), self.ie[None,:], rep(self.hp), rep(self.hs),
                     self.ap[None,:], self.asp[None,:], lp-rep(self.hp), ld-self.ap[None,:],
                     rep(self.un), self.inorm[None,:], affinity, rep(self.um), self.im[None,:],
                     five/(five+three+1e-9), (rare>0).float(),
                     torch.log1p(1e4*five)-torch.log1p(1e4*three),
                     torch.log1p(topic*self.x.nnz/(self.pop+1.)),
                     torch.log1p(rare.sum(1, keepdim=True)/(self.degree[u,None]+1.)),
                     self.pop.log1p()[None,:]-self.ap[None,:],
                     frac, norm(si)*norm(su),
                     (si/short_i.clamp_min(1e-9)).clamp(-3.,2.),
                     (su/short_u.clamp_min(1e-9)).clamp(-3.,2.),
                     ((long_interest>0)&(rare==0)).float(),
                     torch.log1p(shared*1e3)-torch.log1p(rare*1e3)])
        return us, u, mask, channels, base

    def baseline(self, channels, mask, depth, audit=False):
        # A label-blind reference used for hard sampling and for measuring
        # what the learned retriever adds at an identical candidate budget.
        pooled = torch.zeros_like(channels[0])
        weights = 25./(25.+torch.arange(depth, device=self.dev))
        heads = []
        for j, s in enumerate(channels):
            top = (s+self.lp*1e-10).masked_fill(mask, -torch.inf).topk(depth,1).indices
            pooled.scatter_add_(1, top, self.rrw[j]*weights.expand(len(s),-1))
            heads.append(top)
            if audit and j+1 == CLASSIC:
                classic = pooled.clone()
            if audit and j+1 == CLASSIC+3:
                with_filters = pooled.clone()
        pooled.masked_fill_(mask,-torch.inf)
        if audit:
            # Ablations change only the votes. No labels enter the lists.
            with_interest = classic + (pooled.masked_fill(mask,0.)-with_filters)
            return pooled, heads, [z.masked_fill_(mask,-torch.inf)
                                   for z in (classic,with_filters,with_interest)]
        return pooled, heads


def gather_features(base, r, c):
    """Gather arbitrary pairs without expanding singleton feature axes."""
    return torch.stack([v.expand_as(base[0])[r,c] for v in base], -1)


class CatalogNet(nn.Module):
    """Direct log odds for a random hidden interaction from observable signals."""
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = nn.Sequential(nn.Linear(len(SIGNALS), 48), nn.SiLU(), nn.Linear(48, 24),
                                 nn.SiLU(), nn.Linear(24, 1))
        self.prior = SIGNALS.index("prior")

    def forward(self, f):
        h = ((f-self.mu)/self.sd).clamp(-8., 8.)
        return f[...,self.prior] + self.net(h).squeeze(-1)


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
        hi = min(len(bank.users), lo+a.infer_batch)
        us, _, mask, channels, base = bank.batch(lo, hi)
        minimum = int(bank.limits[lo:hi].min())
        hard_n = min(160, minimum//2)
        random_n = min(192, minimum-hard_n)
        if random_n < 1:
            raise ValueError("Empty comparison stratum")
        pool, _ = bank.baseline(channels, mask, min(360, minimum))
        hard = torch.zeros_like(mask)
        hard.scatter_(1, pool.topk(hard_n,1).indices, True)
        y = bank.ft(truth[us].toarray())
        pos = (y>0) & ~mask
        chosen = hard | pos
        noise = torch.rand_like(y).masked_fill_(mask | hard, -1.)
        chosen.scatter_(1, noise.topk(random_n,1).indices, True)
        r, c = torch.where(chosen)
        f = gather_features(base, r, c)
        q = random_n/(~(mask | hard)).float().sum(1)
        offset = torch.where(hard[r,c], 0., -q[r].log())
        denom = bank.ft(IDCG[np.minimum(20, np.diff(truth.indptr)[us])])
        w = denom[r].reciprocal()
        hit_tail += int((pos & ~hard).sum())
        hit_total += int(pos.sum())
        data.append(torch.cat((f, y[r,c,None], offset[:,None], w[:,None]), 1).cpu())
        del channels, base, pool, y, noise, f, hard, chosen, pos, mask, _
    return torch.cat(data), dict(rows=sum(len(t) for t in data),
        positive_pairs=hit_total, positives_outside_hard_set=hit_tail)


def train_router(x, a, folder, seed):
    """Train from scratch inside each visible graph. Never load an older version."""
    path = folder/"catalog.pt"
    net = CatalogNet(torch.zeros(len(SIGNALS)), torch.ones(len(SIGNALS))).to(a.device)
    if path.is_file():
        ck = load_state(path, a.device)
        net.load_state_dict(ck["state"])
        return net.eval(), ck["info"]
    seed_all(seed)
    # Use a single independent nested mask. No target of the outer or ranker
    # task is passed to this function. The held edges here all originate in x.
    # Mask 20% of the edges of half the users. Hold out about 10% of
    # the graph, preserving complete neighbors outside the query block.
    # No use of an outer label or ranker label, even when users overlap.
    group = np.random.default_rng(seed+13).permutation(x.shape[0])[:max(1,x.shape[0]//2)]
    sub, labels = selection_mask(x, group, seed)
    users = np.flatnonzero((np.diff(labels.indptr)>0) & (np.diff(sub.indptr)>0))
    if a.quick:
        users = np.random.default_rng(seed+11).permutation(users)[:900]
    if not len(users):
        raise ValueError("No catalog training queries")
    bank = CatalogBank(sub, users, a, folder/"catalog_fit", seed+12)
    log(folder.name, "sampling full-catalog comparisons for", len(users), "queries")
    seed_all(seed+16)
    rows, info = router_examples(bank, labels, a)
    info.update(queries=len(users), graph=fingerprint(sub), labels=fingerprint(labels),
                mixture=bank.trace, interest_graph=bank.interest_info, sampled_loss=[],
                before_edges=int(x.nnz), after_edges=int(sub.nnz),
                fraction_visible=float(sub.nnz/x.nnz))
    del bank
    clear()
    # The complete examples fit on a single T4 at this dataset size.
    rows = rows.to(a.device)
    stats = rows[::8,:len(SIGNALS)]
    mu = stats.mean(0)
    sd = stats.std(0, unbiased=False).clamp_min(.04)
    seed_all(seed+20)
    net = CatalogNet(mu, sd).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.001)
    mid = folder/"catalog_latest.pt"
    first = 0
    if mid.is_file():
        ck = load_state(mid)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        first = ck["step"]
        info["sampled_loss"] = ck["loss"]
        log(folder.name, "resuming catalog model after epoch", first)
    for ep in range(first, a.router_epochs):
        seed_all(seed+2000+ep)
        order = torch.randperm(len(rows), device=a.device)
        total = torch.zeros((), device=a.device)
        for ix in order.split(8192):
            block = rows.index_select(0, ix)
            logits = net(block[:,:-3]) + block[:,-2]
            loss = F.binary_cross_entropy_with_logits(logits, block[:,-3],
                                                       weight=block[:,-1], reduction="sum")/len(ix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(ix)
        info["sampled_loss"].append(float(total)/len(rows))
        if ep+1 < a.router_epochs:
            save_state(mid,dict(state=net.state_dict(),optimizer=opt.state_dict(),
                                step=ep+1,loss=info["sampled_loss"]))
        if ep == 0 or ep+1 == a.router_epochs:
            log(folder.name, "catalog epoch", ep+1, "weighted sampled BCE", round(info["sampled_loss"][-1],6))
    save_state(path, {"state":net.state_dict(), "info":info})
    mid.unlink(missing_ok=True)
    return net.eval(), info


@torch.no_grad()
def score_every_item(net, base, mask):
    # Tile the catalog to avoid a [users, all items, all features] allocation.
    b, m = mask.shape
    out = torch.empty((b,m), device=mask.device)
    for l in range(0, m, 2048):
        h = min(l+2048, m)
        tiles = [v[:,l:h] if v.shape[1]>1 else v for v in base]
        f = torch.stack([t.expand(b, h-l) for t in tiles], dim=2)
        out[:,l:h] = net(f)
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
        seq = bank.x.indices[bank.x.indptr[user]:bank.x.indptr[user+1]]
        if len(seq)>width:
            # Choose across the popularity range, with no ID features.
            order = np.argsort(bank.xt.indptr[seq+1]-bank.xt.indptr[seq],kind="stable")
            seq = seq[order[np.linspace(0,len(seq)-1,width,dtype=int)]]
        h[j,:len(seq)] = seq
        nz[j,:len(seq)] = True
    h = torch.as_tensor(h, device=bank.dev)
    valid = torch.as_tensor(nz, device=bank.dev)[:,None,:]
    count = valid.sum(2).clamp_min(1)
    parts = []
    sims = []
    for mat in (bank.it, bank.il):
        sim = torch.bmm(mat[c],mat[h].transpose(1,2))
        vals = sim*valid
        mean = vals.sum(2)/count
        top = sim.masked_fill(~valid, -2.).topk(min(width,3), 2).values
        top.masked_fill_(top < -1.5, 0.)
        sd = ((vals.square().sum(2)/count-mean.square()).clamp_min(0.)).sqrt()
        parts.extend([top[...,0], mean, top.sum(2)/count.clamp_max(3), sd])
        sims.append(vals)
    topic, cosine = sims
    parts += [(topic>.50).float().sum(2)/count, parts[0]-parts[1],
              (topic*cosine).sum(2)/count, (topic*bank.raw_i[h][:,None,:]).sum(2)/count]
    # Only compatible topics contribute. The squared shares quantify how
    # concentrated the match is, even if the user's total profile is diverse.
    match = bank.theta[u,None,:]*bank.phi[c]
    share = match/match.sum(2,keepdim=True).clamp_min(1e-12)
    parts += [share.square().sum(2), (share*bank.theta[u,None,:]).sum(2),
              share.amax(2), ((bank.ut[u,None,:]*bank.it[c])**2).sum(2)]
    return parts


def retrieval_summary(y, us, labels, ref, learned, hist, contrasts):
    """The reference and the learned list have the same size and truth."""
    total = np.diff(y.indptr)[us]
    k = min(320, labels.shape[1])
    fixed = edge_labels(y, us, ref[:,:k]).sum(1).astype(int)
    direct = edge_labels(y, us, learned[:,:k]).sum(1).astype(int)
    mixed = labels[:,:k].sum(1).astype(int)
    counts = {name: edge_labels(y, us, contrasts[:,j,:k]).sum(1).astype(int)
              for j,name in enumerate(("original_votes","plus_filters","plus_interests"))}
    counts.update(fixed=fixed, catalog=direct, mixed=mixed)
    out = {}
    for name, g in (("all",total>0), ("0-5",hist<=5), ("6-20",(hist>5)&(hist<=20)), ("21+",hist>20)):
        if not g.any():
            continue
        r = dict(users=int(g.sum()), k=k)
        for key, h in counts.items():
            r[key] = dict(recall=float(h[g].sum()/total[g].sum()),
                          macro_recall=float(np.mean(h[g]/total[g])),
                          rescued_vs_original=int(((counts["original_votes"][g]==0)&(h[g]>0)).sum()),
                          lost_vs_original=int(((counts["original_votes"][g]>0)&(h[g]==0)).sum()),
                          no_hits=int((h[g]==0).sum()),
                          oracle=float(np.mean(IDCG[np.minimum(h[g],20)]/IDCG[np.minimum(total[g],20)])))
        r["rescued_by_catalog"] = int(((fixed[g]==0)&(direct[g]>0)).sum())
        r["lost_by_catalog"] = int(((fixed[g]>0)&(direct[g]==0)).sum())
        out[name] = r
    return out


class Latent13:
    """Two full-catalog heads. The caller applies the common eligibility mask."""
    def __init__(self, data, device):
        self.info = data["info"]
        self.cf, self.hist, self.item, self.prior = (
            data[k].to(device) for k in ("cf", "hist", "item", "prior"))

    @torch.no_grad()
    def score(self, users):
        ids = torch.as_tensor(users, device=self.item.device, dtype=torch.long)
        return tuple(torch.addmm(self.prior, head.index_select(0, ids),
                                 self.item.T, alpha=22.) for head in (self.cf, self.hist))


def fit_latent13(x, a, folder, seed):
    """Denoising collaborative filtering on this graph alone, including its own masks.

    Inspired by He et al., LightGCN (SIGIR 2020), and Wu et al., On the
    Effectiveness of Sampled Softmax Loss for Item Recommendation.
    Here every unobserved item competes with each masked positive. The graph
    has asymmetric propagation and the cutoff weighting is a training heuristic.
    """
    dev = a.device
    epochs = min(2, a.latent_epochs) if a.quick else a.latent_epochs
    if epochs < 1:
        raise ValueError("--latent-epochs must be positive")
    n, m = x.shape
    dim = 48 if a.quick else 96
    batch = 1024 if dev == "cuda" else 512
    key = (fingerprint(x), int(seed), epochs, dim, batch, bool(a.quick))
    path, partial = folder/"latent13.pt", folder/"latent13_progress.pt"
    if path.exists():
        saved = load_state(path)
        if saved["key"] == key:
            return Latent13(saved, dev)
        del saved
    seed_all(seed)
    u = nn.Parameter(torch.randn(n, dim, device=dev)*.04)
    v = nn.Parameter(torch.randn(m, dim, device=dev)*.04)
    opt = torch.optim.AdamW([u, v], lr=.003, weight_decay=.04)
    start, trace = 0, []
    if partial.exists():
        state = load_state(partial)
        if state["key"] == key:
            with torch.no_grad():
                u.copy_(state["u"])
                v.copy_(state["v"])
            opt.load_state_dict(state["optimizer"])
            start, trace = state["epoch"], state["trace"]
            log(folder.name, "resuming latent model after epoch", start)
        del state

    def graph(z):
        # Degree normalization and popularity are recomputed after dropping edges.
        du = np.diff(z.indptr).astype(np.float32)
        di = np.bincount(z.indices, minlength=m).astype(np.float32)
        b = z.astype(np.float32, copy=True)
        b.data[:] = np.repeat((1.+du)**-.5, du.astype(np.int64)) * (2.+di[b.indices])**-.5
        prior = torch.as_tensor(.35*np.log1p(di), dtype=torch.float32, device=dev)
        return sparse(b, dev), sparse(b.T.tocsr(), dev), prior

    def encode(b, bt):
        # IDs and neighborhood vectors have separate normalizations. The second
        # head bypasses the query's ID and two-hop user path, useful on short rows.
        uid, iid = F.normalize(u, dim=1), F.normalize(v, dim=1)
        audience = F.normalize(torch.sparse.mm(bt, uid), dim=1)
        item = F.normalize(iid + .65*audience, dim=1)
        hist = F.normalize(torch.sparse.mm(b, iid), dim=1)
        peers = F.normalize(torch.sparse.mm(b, audience), dim=1)
        cf = F.normalize(hist + .80*uid + .45*peers, dim=1)
        return cf, hist, item

    def edges(z, ids):
        t = z[ids].tocoo()
        return tuple(torch.as_tensor(j, dtype=torch.long, device=dev) for j in (t.row, t.col))

    for epoch in range(start, epochs):
        stamp = time.monotonic()
        rng = np.random.default_rng(seed+1019*(epoch+1))
        # No masked edge remains in either direction of the propagation graph.
        visible, labels = partition(x, rng.random(x.nnz) < (0.28, 0.40, 0.34)[epoch%3])
        order = rng.permutation(np.flatnonzero((np.diff(labels.indptr)>0) &
                                               (np.diff(visible.indptr)>0)))
        if a.quick:
            order = order[:2*batch]
        b, bt, prior = graph(visible)
        lr = .00045 + .00255*(.5+.5*math.cos(math.pi*epoch/epochs))
        opt.param_groups[0]["lr"] = lr
        total = torch.zeros((), device=dev)
        for offset in range(0, len(order), batch):
            ids = order[offset:offset+batch]
            j = torch.as_tensor(ids, device=dev, dtype=torch.long)
            row, col = edges(labels, ids)
            known = edges(x, ids)
            opt.zero_grad(set_to_none=True)
            cf, hist, item = encode(b, bt)
            # Train both heads without materializing a second large logit matrix.
            pure = torch.as_tensor(rng.random(len(ids)) < .30, device=dev)
            query = torch.where(pure[:,None], hist[j], cf[j])
            pos = 22.*(query[row]*item[col]).sum(1) + prior[col]
            neg = torch.addmm(prior, query, item.T, alpha=22.)
            neg[known] = -1.e4  # all visible and masked positives excluded
            per_pos = F.softplus(neg.logsumexp(1)[row] - pos)
            with torch.no_grad():
                # Give recoverable positives near/above the top-20 boundary
                # extra weight after warmup, retaining a floor for hard hits.
                if epoch >= 3:
                    cut = neg.detach().topk(min(20,m), dim=1).values[:, -1]
                    w = .4 + .6*torch.sigmoid((pos.detach()-cut[row])/1.5)
                else:
                    w = torch.ones_like(pos)
                mass = w.new_zeros(len(ids)).scatter_add_(0, row, w)
                w = w/mass[row].clamp_min(1.e-6)
            loss = (w*per_pos).sum()/len(ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([u, v], 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(ids)
            del neg, per_pos, loss, cf, hist, item, query, pos
        value = float(total)/max(len(order), 1)
        if not math.isfinite(value):
            raise ArithmeticError("Nonfinite latent training loss")
        trace.append(dict(epoch=epoch+1, train_loss=value, lr=lr, users=len(order),
                          hidden=int(labels.nnz), seconds=round(time.monotonic()-stamp, 2)))
        if (epoch+1)%4 == 0 or epoch+1 == epochs or epoch == 0:
            log(folder.name, "latent", epoch+1, "/", epochs, "loss", round(value, 5))
            save_state(partial, dict(key=key, epoch=epoch+1, trace=trace,
                                     u=u.detach(), v=v.detach(), optimizer=opt.state_dict()))
    with torch.no_grad():
        b, bt, prior = graph(x)
        cf, hist, item = encode(b, bt)
        # Empty histories have no personalized evidence.
        cf[torch.as_tensor(np.diff(x.indptr)==0, device=dev)] = 0.
        if not all(torch.isfinite(t).all().item() for t in (cf, hist, item, prior)):
            raise ArithmeticError("Nonfinite latent factors")
        info = dict(dim=dim, seed=int(seed), epochs=epochs, batch=batch, trace=trace,
                    heads=["latent_cf", "latent_hist"], graph=key[0])
        state = dict(key=key, info=info, cf=cf.cpu(), hist=hist.cpu(),
                     item=item.cpu(), prior=prior.cpu())
        save_state(path, state)
        partial.unlink(missing_ok=True)
        return Latent13(state, dev)


@njit
def _inverse13(g):
    """Small SPD inverse by Cholesky. Only the lower triangle of g is supplied."""
    h = g.shape[0]
    for i in range(h):
        for j in range(i+1):
            z = g[i,j]
            for k in range(j):
                z -= g[i,k]*g[j,k]
            if i == j:
                g[i,i] = math.sqrt(max(1e-12, z))
            else:
                g[i,j] = z/g[j,j]
    # Solve L Q = I, then reuse g for Q.T @ Q.
    q = np.zeros((h,h), np.float64)
    for i in range(h):
        q[i,i] = 1./g[i,i]
        for j in range(i):
            z = 0.
            for k in range(j,i):
                z += g[i,k]*q[k,j]
            q[i,j] = -z*q[i,i]
    for i in range(h):
        for j in range(i+1):
            z = 0.
            for k in range(i,h):
                z += q[k,i]*q[k,j]
            g[i,j] = z
            g[j,i] = z
    return g


@njit(nogil=True)
def _conditional13(up, ui, ip, iu, users, candidates):
    """Fit all candidate responses against the same query-specific design.

    X[v,j] indicates a peer v who consumed history item j. The query user
    never enters X. For a candidate's binary audience y, the prediction is
    1' beta, where beta = (X'WX + D)^-1 X'Wy. The two deletion diagnostics
    hold the selected history, weights and penalty fixed. No refits needed.
    """
    batch, width = candidates.shape
    out = np.zeros((batch,width,LOCAL13_DIM), np.float32)
    n = len(up)-1
    head = np.full(n, -1, np.int32)
    peers = np.empty(n, np.int32)
    support = np.empty(n, np.int32)
    influence = np.empty(n, np.float64)
    weight = np.empty(n, np.float64)
    for v in range(n):
        weight[v] = math.sqrt(32./(12.+up[v+1]-up[v]))
    for row in range(batch):
        u = users[row]
        du = up[u+1]-up[u]
        if du == 0:
            continue
        usable = np.empty(du, np.int32)
        degree = np.empty(du, np.int32)
        m = 0
        for t in range(up[u],up[u+1]):
            j = ui[t]
            d = ip[j+1]-ip[j]-1
            if d > 0:
                usable[m] = j
                degree[m] = d
                m += 1
        if m == 0:
            continue
        # Keep both rare and popular evidence in very long histories.
        h = min(48,m)
        anchors = np.empty(h, np.int32)
        if m > h:
            order = np.argsort(degree[:m])
            for i in range(h):
                anchors[i] = usable[order[(2*i+1)*m//(2*h)]]
        else:
            for i in range(h):
                anchors[i] = usable[i]
        edges = 0
        for j in anchors:
            edges += ip[j+1]-ip[j]-1
        # A short linked list per touched peer stores the nonzero columns
        # of that peer's row of X. Build X'WX as each new column arrives.
        column = np.empty(edges, np.int32)
        link = np.empty(edges, np.int32)
        gram = np.zeros((h,h), np.float64)
        nptr, npeer = 0, 0
        for i in range(h):
            j = anchors[i]
            for t in range(ip[j],ip[j+1]):
                v = iu[t]
                if v == u:
                    continue
                w = weight[v]
                gram[i,i] += w
                p = head[v]
                if p < 0:
                    peers[npeer] = v
                    npeer += 1
                while p >= 0:
                    gram[i,column[p]] += w
                    p = link[p]
                column[nptr] = i
                link[nptr] = head[v]
                head[v] = nptr
                nptr += 1
            gram[i,i] += 3. + .08*gram[i,i]
        inv = _inverse13(gram)
        r = np.zeros(h, np.float64)
        for i in range(h):
            for j in range(h):
                r[i] += inv[i,j]
        # Prediction is also a sum of per-consumer contributions a_v.
        # Center it against independent draws of peers proportional to
        # their visible edge counts. This is a scale feature, not a p-value.
        mean, second = 0., 0.
        for t in range(npeer):
            v = peers[t]
            s, leverage = 0., 0.
            p = head[v]
            while p >= 0:
                i = column[p]
                s += r[i]
                leverage += inv[i,i]
                q = link[p]
                while q >= 0:
                    leverage += 2.*inv[i,column[q]]
                    q = link[q]
                p = link[p]
            av = weight[v]*s
            influence[v] = av/max(1e-10, 1.-weight[v]*leverage)
            mass = (up[v+1]-up[v])/(len(ui)-du)
            mean += mass*av
            second += mass*av*av
        var = max(0., second-mean*mean)
        rhs = np.empty(h, np.float64)
        beta = np.empty(h, np.float64)
        for k in range(width):
            c = candidates[row,k]
            rhs.fill(0.)
            ns = 0
            total = 0.
            for t in range(ip[c],ip[c+1]):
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
            dc = ip[c+1]-ip[c]  # candidates are unseen in the visible CSR
            baseline = dc*mean
            scale = math.sqrt(dc*var + 1e-6)
            if ns == 0:
                out[row,k,1] = max(-30., min(30., -baseline/scale))
                continue
            beta.fill(0.)
            for i in range(h):
                if rhs[i] > 0.:
                    for j in range(h):
                        beta[j] += rhs[i]*inv[i,j]
            score, energy, peak, neg = 0., 0., 0., 0.
            loss, mass_a, sumsq_a = 0., 0., 0.
            for i in range(h):
                b = beta[i]
                score += b
                energy += b*rhs[i]
                peak = max(peak,b)
                neg += max(0.,-b)
                # Block inverse identity for dropping history column i.
                diff = b*r[i]/inv[i,i]
                loss = max(loss,diff)
                mass_a += abs(diff)
                sumsq_a += diff*diff
            worst, gain, mass_v, sumsq_v = 0., 0., 0., 0.
            for t in range(ns):
                v = support[t]
                fitted = 0.
                p = head[v]
                while p >= 0:
                    fitted += beta[column[p]]
                    p = link[p]
                # Sherman-Morrison change after removing a supporting peer.
                diff = influence[v]*(1.-fitted)
                worst = max(worst,diff)
                gain = max(gain,-diff)
                mass_v += abs(diff)
                sumsq_v += diff*diff
            out[row,k,0] = score
            out[row,k,1] = max(-30., min(30., (score-baseline)/scale))
            out[row,k,2] = energy/(total+1e-10)
            out[row,k,3] = peak
            out[row,k,4] = neg
            out[row,k,5] = loss
            out[row,k,6] = score-loss
            out[row,k,7] = sumsq_a/(mass_a*mass_a+1e-12)
            out[row,k,8] = worst
            out[row,k,9] = score-worst
            out[row,k,10] = sumsq_v/(mass_v*mass_v+1e-12)
            out[row,k,11] = gain
        for t in range(npeer):
            head[peers[t]] = -1
    return out


def conditional13(x, xt, users, candidates):
    return _conditional13(x.indptr, x.indices, xt.indptr, xt.indices, users, candidates)


def retrieve(x, users, y, a, folder, seed, stage):
    # y is withheld from both levels of fitting and from shortlist generation.
    clear()
    model, report = train_router(x, a, folder, seed)
    clear()
    latent = fit_latent13(x, a, folder, seed+271)
    clear()
    bank = CatalogBank(x, users, a, folder/"visible", seed+77)
    data, ref, learned, contrasts = candidate_rows(bank, model, a, folder, stage, latent)
    report = dict(catalog=report, visible_mixture=bank.trace, interest_graph=bank.interest_info,
                  latent=latent.info, prefix=int(data["prefix"]), extra=data["ids"].shape[1]-int(data["prefix"]))
    check_queries(x, users, data["ids"], y)
    if y is not None:
        labels = edge_labels(y, users, data["ids"])
        data.update(labels=labels, truth=np.diff(y.indptr)[users],
                    visible_truth=np.asarray(y[users] @ bank.active.astype(np.int32)).ravel().astype(np.int32))
        prefix = int(data["prefix"])
        found, extra = labels[:,:prefix].sum(1), labels[:,prefix:].sum(1)
        report["discovery"] = dict(base=prefix, added=labels.shape[1]-prefix,
            base_positives=int(found.sum()), extra_positives=int(extra.sum()),
            rescued_pools=int(((found==0)&(extra>0)).sum()),
            extra_micro_recall=float(extra.sum()/max(1,data["truth"].sum())))
        report["same_budget"] = retrieval_summary(y, users, labels[:,:prefix], ref, learned,
                                                       data["history"], contrasts)
        if stage in ("outer", "tune"):
            audit_k = min(320, prefix)
            old = contrasts[:,0,:audit_k]
            data["control_ids"] = old.copy()
            data["control_hits"] = edge_labels(y, users, old).sum(1).astype(np.int32)
            data["mixed_hits"] = labels[:,:audit_k].sum(1).astype(np.int32)
        report["no_direct_hit_count"] = int(((data["features"][...,BASE_COLS.index("direct")]==0)
                                              & (labels>0)).sum())
    return data, report


@njit
def _local_columns(up, ui, ip, iu, w, tie, width, sweeps, l1, l2):
    """Screen each target column and solve its restricted positive elastic net."""
    n, m = len(up)-1, len(ip)-1
    # Compressed output is column-major, with at most width sources per target.
    ptr = np.zeros(m+1, np.int32)
    sources = np.empty(m*width, np.int32)
    values = np.empty(m*width, np.float32)
    nz = 0
    diagonal = np.full(m, l2, np.float64)
    for j in range(m):
        for p in range(ip[j],ip[j+1]):
            diagonal[j] += w[iu[p]]
    # Reuse all large work areas across targets. No item-by-item dense matrix.
    co = np.zeros(m, np.float64)
    ids = np.empty(m, np.int32)
    priority = np.empty(m, np.float64)
    cols = np.empty(width, np.int32)
    gram = np.empty((width,width), np.float64)
    beta = np.empty(width, np.float64)
    rhs = np.empty(width, np.float64)
    owners = np.empty((n,width), np.int16)
    count = np.zeros(n, np.int32)
    touched = np.empty(n, np.int32)
    for j in range(m):
        # Every source with nonzero overlap is considered, excluding j itself.
        size = 0
        for p in range(ip[j],ip[j+1]):
            u = iu[p]
            for t in range(up[u],up[u+1]):
                i = ui[t]
                if i != j:
                    if co[i] == 0.:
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
                gain = (co[i]-l1)**2 / diagonal[i]
                priority[active] = -gain * (1. + 1.e-12*tie[i])
                active += 1
            else:
                co[i] = 0.
        if active == 0:
            ptr[j+1] = nz
            continue
        k = min(active,width)
        order = np.argsort(priority[:active])
        for a in range(k):
            i = ids[order[a]]
            cols[a] = i
            beta[a] = 0.
            rhs[a] = co[i]-l1
        for t in range(active):
            co[ids[t]] = 0.
        # Exact weighted off-diagonal Gram among these sources. Include all
        # users who hold a source, even users without the target interaction.
        nt = 0
        for a in range(k):
            i = cols[a]
            for b in range(a+1):
                gram[a,b] = 0.
            for p in range(ip[i],ip[i+1]):
                u = iu[p]
                prev = count[u]
                if prev == 0:
                    touched[nt] = u
                    nt += 1
                for t in range(prev):
                    gram[a,owners[u,t]] += w[u]
                owners[u,prev] = a
                count[u] = prev+1
            for b in range(a):
                gram[b,a] = gram[a,b]
        for t in range(nt):
            count[touched[t]] = 0
        # Cyclic coordinate descent. rhs holds the current partial correlation
        # minus l1. The diagonal is applied once in the denominator.
        for step in range(sweeps):
            largest = 0.
            for a in range(k):
                update = max(0.,rhs[a]/diagonal[cols[a]])
                delta = update-beta[a]
                if delta != 0.:
                    beta[a] = update
                    largest = max(largest,abs(delta))
                    for b in range(k):
                        rhs[b] -= delta*gram[a,b]
            if largest < 1.e-5:
                break
        for a in range(k):
            if beta[a] > 1.e-6:
                sources[nz] = cols[a]
                values[nz] = beta[a]
                nz += 1
        ptr[j+1] = nz
    return ptr, sources[:nz], values[:nz]


def fit_local_items(x, folder, quick):
    """Weighted, screened SLIM for the visible binary CSR graph only.

    Adapted from Ning and Karypis, SLIM, ICDM 2011, doi:10.1109/ICDM.2011.134.
    For target j minimize .5 sum_u w_u (X_uj - (X b)_u)^2 +
    l1 sum_i b_i + .5 l2 ||b||^2 over selected sources with b>=0 and b_j=0.
    A mild activity correction caps the influence of very long histories.
    Returns CSR with W[source,target] so X[users] @ W gives item scores.
    """
    m = x.shape[1]
    width, sweeps = (32,6) if quick else (80,18)
    path = folder / f"local_items_{width}_{fingerprint(x)[:16]}.npz"
    if path.is_file():
        pack = load_arrays(path)
        model = sp.csr_matrix((pack["v"],pack["i"],pack["p"]),shape=(m,m))
    else:
        xt = x.T.tocsr()
        w = np.sqrt(44./(24.+np.diff(x.indptr))).clip(.25,1.35)
        # Seeded jitter only breaks equivalent screening scores.
        tie = np.random.default_rng(12141).random(m)
        log(folder.name, "screened SLIM, maximum sources per target", width)
        p,i,v = _local_columns(x.indptr,x.indices,xt.indptr,xt.indices,
                               w,tie,width,sweeps,.35,12.)
        model = sp.csc_matrix((v,i,p),shape=(m,m)).tocsr()
    if (not np.isfinite(model.data).all() or (model.data < 0.).any()
            or model.diagonal().any()):
        raise ArithmeticError("Invalid screened SLIM coefficients")
    if not path.is_file():
        save_arrays(path,p=model.indptr,i=model.indices,v=model.data)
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
    pair_total = np.empty(anchor_cap*anchor_cap, np.int32)
    pair_count = np.empty_like(pair_total)
    stamp = np.empty_like(pair_total)
    for b in range(batch):
        u = users[b]
        history = ui[up[u]:up[u+1]]
        nh = len(history)
        if nh == 0:
            continue
        overlap.fill(0)
        seen = 0
        stubs = 0.
        for a in range(nh):
            j = history[a]
            stubs += di[j]-1
            w = 1./math.sqrt(di[j]+3.)
            for p in range(ip[j], ip[j+1]):
                v = iu[p]
                if v == u:
                    continue
                if overlap[v] == 0:
                    present[seen] = v
                    seen += 1
                    sole[v] = a
                    rarity[v] = 0.
                    joint[v] = 0.
                    kept[v] = 0
                # Sum w_j*w_h over all unordered shared pairs in one pass.
                joint[v] += rarity[v]*w
                rarity[v] += w
                overlap[v] += 1

        # Approximate configuration-model baseline. The candidate consumes
        # one slot in v's profile. The other slots hit anchors at rate rho.
        # Poisson deviance is used as an effect size, not a p-value.
        rho = stubs / max(1, len(ui)-nh)
        single_pool = multi_pool = 0
        for t in range(seen):
            v = present[t]
            k = overlap[v]
            lam = max(1.e-10, (du[v]-1.)*rho)
            surprise[v] = k*math.log(k/lam)-k+lam if k > lam else 0.
            joint[v] /= math.sqrt(du[v]+2.)
            if du[v] > k:
                if k == 1:
                    single_pool += 1
                else:
                    multi_pool += 1
        prior = (multi_pool+1.)/(single_pool+multi_pool+2.)

        # Select productive, relatively uncommon anchors only for the
        # rectangle computation. The first ten features use every anchor.
        coherence = np.zeros(nh, np.float64)
        utility = np.zeros(nh, np.float64)
        for a in range(nh):
            j = history[a]
            count, mass = 0, 0.
            for p in range(ip[j], ip[j+1]):
                v = iu[p]
                if overlap[v] >= 2 and du[v] > overlap[v]:
                    count += 1
                    mass += 1./math.sqrt(du[v]+2.)
            coherence[a] = count/(di[j]+2.)
            utility[a] = mass/(di[j]+2.)**.75
        order = np.argsort(-utility)
        pair_total.fill(0)
        stamp.fill(-1)
        for h in range(min(anchor_cap,nh)):
            a = order[h]
            if utility[a] <= 0.:
                break
            j = history[a]
            for p in range(ip[j], ip[j+1]):
                v = iu[p]
                if overlap[v] < 2 or du[v] <= overlap[v]:
                    continue
                r = kept[v]
                if r >= peer_cap:
                    continue
                for c in range(r):
                    pair_total[slots[v,c]*anchor_cap+h] += 1
                slots[v,r] = h
                kept[v] = r+1

        for col in range(width):
            i = candidates[b,col]
            n1 = n2 = n3 = 0
            opportunities = paths_n = strength = peak = 0.
            rare_mass = rare_peak = single_coherence = 0.
            pair_mass = retained = distinct = repeated = 0.
            closed = corroborated = best_rate = rate_sum = 0.
            for p in range(ip[i],ip[i+1]):
                v = iu[p]
                opportunities += du[v]-1.
                k = overlap[v]
                if k == 0:
                    continue
                paths_n += k
                strength += surprise[v]
                peak = max(peak,surprise[v])
                if k == 1:
                    n1 += 1
                    single_coherence += coherence[sole[v]]
                    continue
                n2 += 1
                if k >= 3:
                    n3 += 1
                rare_mass += joint[v]
                rare_peak = max(rare_peak,joint[v])
                pair_mass += k*(k-1.)*.5
                for c in range(1,kept[v]):
                    h = slots[v,c]
                    for d in range(c):
                        key = slots[v,d]*anchor_cap+h
                        # Stamp avoids clearing the full pair table per item.
                        if stamp[key] != col:
                            stamp[key] = col
                            pair_count[key] = 0
                            distinct += 1.
                        prev = pair_count[key]
                        pair_count[key] = prev+1
                        retained += 1.
                        closed += prev
                        if prev == 1:
                            repeated += 1.
                            corroborated += 2.
                        elif prev > 1:
                            corroborated += 1.
                        inv = 1./(pair_total[key]+4.)
                        rate_sum += inv
                        best_rate = max(best_rate,(prev+1.)*inv)
            f = out[b,col]
            f[0] = math.log1p(n2)
            f[1] = math.log1p(n3)
            f[2] = math.log1p(100.*n2/(multi_pool+5.))
            f[3] = math.log((n2+4.*prior)*(1.-prior)/((n1+4.*(1.-prior))*prior))
            f[4] = math.log1p(peak)
            f[5] = math.log1p(strength)
            f[6] = math.log1p(paths_n)-math.log1p(rho*opportunities)
            f[7] = math.log1p(50.*rare_mass)
            f[8] = math.log1p(50.*rare_peak)
            f[9] = single_coherence/max(1,n1)
            f[10] = retained/max(1.,pair_mass)
            f[11] = math.log1p(distinct)
            f[12] = math.log1p(repeated)
            f[13] = math.log1p(closed)
            f[14] = best_rate
            f[15] = rate_sum/max(1.,distinct)
            f[16] = corroborated/max(1.,retained)
    return out



@njit
def anchor_geometry(up, ui, ip, iu, users, items, anchors, logits):
    """Candidate-to-candidate co-view graph, computed ONLY on visible edges.

    An anchor is a high catalog-scoring candidate. For each other candidate
    split supporting viewers according to whether they also intersect the
    user's history. Never let a candidate supply its own anchor vote.
    Store the strongest few directed links as shortlist positions for
    message passing. Positions never enter a regression as raw numbers.
    """
    n, k = items.shape
    width = anchors.shape[1]
    peers = np.zeros(len(up)-1,np.uint8)
    head = np.empty(len(up)-1,np.int32)
    du = np.diff(up)
    di = np.diff(ip)
    activity = 1./np.sqrt(du+3.)
    counts = np.empty(width,np.int32)
    fresh = np.empty(width,np.int32)
    mass = np.empty(width,np.float64)
    salience = np.empty(width,np.float64)
    degree = np.empty(width,np.int32)
    keep_score = np.empty(NEIGHBORS,np.float64)
    keep_idx = np.empty(NEIGHBORS,np.int32)
    summary = np.zeros((n,k,ANCHOR_DIM),np.float32)
    links = np.zeros((n,k,NEIGHBORS,EDGE_WIDTH),np.float32)
    for b in range(n):
        u = users[b]
        head.fill(-1)
        peers.fill(0)
        for p in range(up[u],up[u+1]):
            j = ui[p]
            for o in range(ip[j],ip[j+1]):
                peers[iu[o]] = 1
        length = 0
        den = 0.
        peak = logits[b,anchors[b,0]]
        for t in range(width):
            a = anchors[b,t]
            j = items[b,a]
            degree[t] = di[j]
            length += di[j]
            w = math.exp(max(-8., min(0.,.65*(logits[b,a]-peak))))
            salience[t] = w
            den += w
        nxt = np.empty(length,np.int32)
        tag = np.empty(length,np.int32)
        loc = 0
        for t in range(width):
            j = items[b,anchors[b,t]]
            for p in range(ip[j],ip[j+1]):
                v = iu[p]
                tag[loc] = t
                nxt[loc] = head[v]
                head[v] = loc
                loc += 1
        for l in range(k):
            i = items[b,l]
            counts.fill(0)
            fresh.fill(0)
            mass.fill(0.)
            keep_score.fill(-1.)
            keep_idx.fill(-1)
            seen_peers = outside = 0
            for p in range(ip[i],ip[i+1]):
                v = iu[p]
                r = head[v]
                found = False
                while r >= 0:
                    t = tag[r]
                    if anchors[b,t] != l:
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
            max_all = max_fresh = max_prior = 0.
            avg_all = avg_fresh = mean_mass = 0.
            shared = shared_fresh = 0
            for t in range(width):
                if anchors[b,t] == l:
                    z -= salience[t]
                    continue
                if counts[t] == 0:
                    continue
                norm = 1./math.sqrt((di[i]+4.)*(degree[t]+4.))
                pair = counts[t]*norm
                independent = fresh[t]*norm
                max_all = max(max_all,pair)
                max_fresh = max(max_fresh,independent)
                max_prior = max(max_prior,pair-independent)
                avg_all += salience[t]*pair
                avg_fresh += salience[t]*independent
                mean_mass += salience[t]*mass[t]*norm
                shared += 1
                if fresh[t] > 0:
                    shared_fresh += 1
                priority = (pair+.5*independent)*(.5+.5*salience[t])
                if priority > keep_score[NEIGHBORS-1]:
                    pos = NEIGHBORS-1
                    while pos > 0 and priority > keep_score[pos-1]:
                        keep_score[pos] = keep_score[pos-1]
                        keep_idx[pos] = keep_idx[pos-1]
                        pos -= 1
                    keep_idx[pos] = t
                    keep_score[pos] = priority
            z = max(z,1.e-8)
            g = summary[b,l]
            g[0], g[1], g[2] = max_all,max_fresh,max_prior
            g[3], g[4], g[5] = avg_all/z,avg_fresh/z,mean_mass/z
            g[6], g[7] = math.log1p(shared), math.log1p(shared_fresh)
            g[8], g[9] = math.log1p(seen_peers),math.log1p(outside)
            g[10] = (seen_peers+outside)/(di[i]+2.)
            g[11] = outside/(seen_peers+outside+2.)
            for s in range(NEIGHBORS):
                edge = links[b,l,s]
                t = keep_idx[s]
                if t < 0:
                    edge[0] = -1.
                    continue
                norm = 1./math.sqrt((di[i]+4.)*(degree[t]+4.))
                edge[0] = anchors[b,t]
                edge[1] = math.log1p(counts[t])
                edge[2] = counts[t]*norm
                edge[3] = fresh[t]/counts[t]
                edge[4] = mass[t]*norm
                edge[5] = counts[t]/(degree[t]+3.)
    return summary, links.reshape(n,k,NEIGHBORS*EDGE_WIDTH)


@torch.no_grad()
def sparse_item_features(bank, slim, us, mask, c):
    """Compare a candidate with the whole eligible catalog and the retrieval head."""
    raw = bank.ft((bank.x[us] @ slim).toarray()).masked_fill_(mask,0.)
    val = raw.gather(1,c)
    depth = min(512,raw.shape[1])
    top = raw.topk(depth,dim=1)
    positions = torch.full_like(raw,float(depth+1))
    positions.scatter_(1,top.indices,torch.arange(1.,depth+1.,device=bank.dev)[None,:].expand(len(us),-1))
    pos = positions.gather(1,c).masked_fill(val<=0,depth+1.)
    peak = top.values[:,:1].clamp_min(1.e-7)
    boundary = top.values[:,19:20]
    # Zero scores always receive the same censored rank.
    out = [torch.log1p(val*100.),val/peak,torch.log1p(pos),
           (val-boundary)/peak,(val>0).float()]
    return torch.stack(out,-1).cpu().numpy()


@torch.no_grad()
def explore13(latent, us, mask, original, extra, scores, catalog_scale, catalog_mean):
    """Append unseen items only. Compute full-catalog ranks before exclusion."""
    b, prefix = original.shape
    depth = min(max(2*prefix, 256), mask.shape[1])
    rank_values = torch.arange(1.,depth+1.,device=mask.device).expand(b,-1)
    payload = []
    boost = torch.zeros_like(scores)
    for raw in latent.score(us):
        raw.masked_fill_(mask,-torch.inf)
        val, ix = raw.topk(depth,dim=1)
        # There are at least prefix + extra eligible items on every row.
        head = val[:,:min(100,prefix)]
        if not torch.isfinite(head).all():
            raise ArithmeticError("Nonfinite latent head")
        boost.scatter_add_(1,ix,40./(39.+rank_values))
        payload.append((raw,head,ix))
    if extra:
        # When both models have low ranks for an item, use their continuous
        # scores as a tiebreaker. All known items and base picks are excluded.
        score0 = (scores-catalog_mean)/catalog_scale
        smooth = sum(torch.sigmoid((raw-head[:,19:20])/2.) for raw,head,_ in payload)
        boost.add_(.09*smooth + .06*torch.sigmoid(score0))
        boost.masked_fill_(mask,-torch.inf).scatter_(1,original,-torch.inf)
        add = boost.topk(extra,dim=1).indices
        c = torch.cat((original,add),dim=1)
    else:
        c = original
    cols, zs = [], []
    ranks = torch.full_like(scores,float(depth+1))
    for raw,head,ix in payload:
        ranks.fill_(depth+1.).scatter_(1,ix,rank_values)
        x = raw.gather(1,c)
        sd = head.std(1,keepdim=True).clamp_min(.08)
        z = (x-head.mean(1,keepdim=True))/sd
        cols += [x,z,torch.log1p(ranks.gather(1,c)),(x-head[:,19:20])/sd,(head[:,:1]-x)/sd]
        zs.append(z)
    outside = torch.zeros_like(zs[0])
    outside[:,prefix:] = 1.
    cols += [torch.minimum(*zs), (zs[0]-zs[1]).abs(),
             .5*(zs[0]+zs[1])-(scores.gather(1,c)-catalog_mean)/catalog_scale, outside]
    top = torch.stack([ix[:,:20] for _,_,ix in payload],1)
    return c, torch.stack(cols,-1).clamp(-50.,50.).cpu().numpy(), top.cpu().numpy()


@torch.no_grad()
def candidate_rows(bank, net, a, folder, stage, latent):
    users, dev, x, xt = bank.users, bank.dev, bank.x, bank.xt
    prefix = min(a.pool_size, int(bank.limits.min()))
    k = min(prefix+a.discovery, int(bank.limits.min()))
    if prefix < 20:
        raise ValueError("Fewer than 20 eligible items")
    n = len(users)
    slim = fit_local_items(x, folder, a.quick)
    # A single disk-backed tensor per graph, also used for partial resume.
    # Row markers are written only after the corresponding features are flushed.
    fpath = folder/"features.npy"
    had_features = fpath.is_file()
    if had_features:
        feats = np.load(fpath, mmap_mode="r+", allow_pickle=False)
        if feats.shape != (n,k,D) or feats.dtype != np.float16:
            raise ValueError(f"Incompatible cached features in {folder}")
    else:
        required = n*k*D*2
        free = shutil.disk_usage(folder).free
        if free < required + 256*2**20:
            raise OSError(f"Insufficient checkpoint space for {stage}: need {required/2**30:.2f} "
                          f"GiB for the matrix plus working space, {free/2**30:.2f} GiB free. "
                          "Keep this run's checkpoints and free space outside this run.")
        feats = np.lib.format.open_memmap(fpath, mode="w+", dtype=np.float16, shape=(n,k,D))
    ids = np.empty((n,k),np.int32)
    unrounded = np.empty((n,k),np.float32)
    ref = np.empty((n,prefix),np.int32)
    learned = np.empty_like(ref)
    contrasts = np.empty((n,3,min(prefix,320)),np.int32)
    heads_out = np.empty((n,len(CHANNELS)+len(LATENT_HEADS),20),np.int32)
    log(stage, "scoring all", x.shape[1], "items for", n, "queries; keeping", k)
    block_rows = max(1, 2048//a.infer_batch)*a.infer_batch
    for st in range(0, n, a.infer_batch):
        lo = st//block_rows*block_rows
        hi = min(lo+block_rows,n)
        block = slice(lo,hi)
        part = folder/f"rows_{lo}_{hi}.npz"
        if had_features and part.is_file():
            if st == lo:
                log(stage, "restoring candidate rows", lo, hi)
                with np.load(part, allow_pickle=False) as z:
                    unrounded[block], ids[block], heads_out[block] = z["s"],z["i"],z["h"]
                    ref[block], learned[block] = z["r"],z["l"]
                    contrasts[block] = z["ab"]
            continue
        en = min(st+a.infer_batch, n)
        b = en-st
        us,u,mask,channels,signals = bank.batch(st,en)
        scores = score_every_item(net, signals, mask)
        # A history-free query cannot supply individual intent.
        cold = bank.degree[u] == 0
        if cold.any():
            scores[cold] = bank.lp.masked_fill(~(bank.pop>0), -torch.inf)
        depth = min(prefix*2, int(bank.limits[st:en].min()))
        fixed, heads, alt = bank.baseline(channels, mask, depth, audit=True)
        for j, z in enumerate(alt):
            contrasts[st:en,j] = z.topk(min(prefix,320),1).indices.cpu().numpy()
        del alt, z
        v, order = scores.topk(depth,1)
        if not torch.isfinite(v).all():
            raise ArithmeticError("Nonfinite learned retrieval scores")
        heads_out[st:en,:len(CHANNELS)] = torch.stack([l[:,:20] for l in heads],1).cpu().numpy()
        ref[st:en] = fixed.topk(prefix,1).indices.cpu().numpy()
        learned[st:en] = order[:,:prefix].cpu().numpy()
        # No mandatory quotas for weak channels. Preserve the learned head,
        # then hedge with the independent retrieval scores. No target labels.
        rank = torch.full_like(scores, float(depth+1))
        rank_values = torch.arange(1.,depth+1.,device=dev).expand(b,-1)
        rank.scatter_(1,order,rank_values)
        priority = .71*40./(39.+rank) + .29*fixed/sum(WEIGHTS)
        priority.scatter_(1, order[:,:20], 20.-rank_values[:,:20]*.01)
        original = priority.topk(prefix,1).indices
        scale = v[:,:min(100,depth)].std(1,keepdim=True).clamp_min(.1)
        center0 = v[:,:min(100,depth)].mean(1,keepdim=True)
        c, factors, top13 = explore13(latent, us, mask, original, k-prefix, scores, scale, center0)
        heads_out[st:en,len(CHANNELS):] = top13
        ids[st:en] = c.cpu().numpy()
        logit = scores.gather(1,c)
        unrounded[st:en] = logit.cpu().numpy()
        zlog = (logit-v[:,:min(100,depth)].mean(1,keepdim=True))/scale
        cr = rank.gather(1,c)
        cols, ranks = [], []
        for s,head in zip(channels,heads):
            rank.fill_(float(depth+1))
            rank.scatter_(1,head,rank_values)
            rk = rank.gather(1,c)
            ranks.append(rk)
            peak = s.gather(1,head[:,:1])
            vals = s.gather(1,c)
            cols += [torch.log1p(rk), (peak-vals)/peak.abs().clamp_min(1e-7)]
        rs = torch.stack(ranks,-1)
        summary = [logit,zlog,torch.log1p(cr),(v[:,:1]-logit)/scale,
                   (rs<=20).float().sum(2),(rs<=100).float().sum(2),
                   fixed.gather(1,c),torch.log1p(rs).std(2)]
        signal_cols = [s.expand_as(scores).gather(1,c) for s in signals]
        context = interest_features(bank,us,u,c)
        base = torch.stack(summary+signal_cols+cols+context,-1).clamp(-50,50)
        if base.size(-1) != P:
            raise AssertionError("Feature schema mismatch")
        a0, tid = paths(x.indptr, x.indices, xt.indptr, xt.indices, us, ids[st:en])
        t = torch.as_tensor(tid, dtype=torch.long, device=dev)
        for start, emb, center in ((0,bank.ul,bank.ul[u,None,None,:]),
                                   (SLOTS,bank.il,bank.il[c][:,:,None,:])):
            arg = t[:,:,start:start+SLOTS]
            sim = (emb[arg.clamp_min(0)]*center).sum(-1).masked_fill(arg<0,0.)
            a0[:,:,20+(start+1)*TOKEN-1:20+(start+SLOTS)*TOKEN:TOKEN] = sim.cpu().numpy()
        feats[st:en,:,:P] = base.cpu().numpy()
        feats[st:en,:,P:CONTROL_D] = a0
        # All geometry uses visible histories, never the ranker teaching edges.
        view_args = (x.indptr,x.indices,xt.indptr,xt.indices,us,ids[st:en])
        motifs = motif_features(*view_args)
        sparse_scores = sparse_item_features(bank, slim, us, mask, c)
        anchors = logit.topk(min(k,32),dim=1).indices.cpu().numpy().astype(np.int32)
        neighborhood, graph = anchor_geometry(*view_args,anchors,unrounded[st:en])
        feats[st:en,:,CONTROL_D:STRUCT_D] = np.concatenate((motifs,sparse_scores,neighborhood),axis=-1)
        conditional = conditional13(x, xt, us, ids[st:en])
        feats[st:en,:,STRUCT_D:POINT_D] = np.concatenate((conditional,factors),axis=-1)
        feats[st:en,:,POINT_D:] = graph
        links = graph[:,:,0::EDGE_WIDTH]
        if ((links>=k)|(links < -1)|(links == np.arange(k)[None,:,None])).any():
            raise AssertionError("Invalid candidate graph edge")
        del graph, links, neighborhood, motifs, sparse_scores
        if not np.isfinite(feats[st:en]).all():
            raise ArithmeticError("Nonfinite ranker features")
        if en==hi:
            feats.flush()
            save_arrays(part,s=unrounded[block],i=ids[block],h=heads_out[block],
                        r=ref[block],l=learned[block],ab=contrasts[block])
        if st==0 or en==hi:
            log(stage,en,"/",n)
        del channels, signals, scores, fixed, rank, priority, cols, ranks, signal_cols
        del context, base, a0, tid, t, sim, rs, mask, heads, s
    return dict(features=feats,logits=unrounded,ids=ids,users=users,prefix=np.int32(prefix),history=bank.history[users],
                pop=np.diff(xt.indptr)[ids],heads=heads_out), ref, learned, contrasts


def view(a, x, users, y, stage, seed):
    """A completed graph view is a reusable checkpoint, including its OOF rows."""
    path = a.cache / stage
    path.mkdir(exist_ok=True)
    file = path / "view.npz"
    meta = path / "summary.json"
    signature = dict(graph=fingerprint(x), users=hashlib.sha256(users.tobytes()).hexdigest(),
                     labels=fingerprint(y) if y is not None else None, seed=seed)
    if (file.is_file() and meta.is_file() and (path/"features.npy").is_file()
            and read_json(meta)["key"] == signature):
        log(stage, "restoring completed view")
        data = load_arrays(file)
        data["features"] = np.load(path/"features.npy", mmap_mode="r", allow_pickle=False)
        info = read_json(meta)
    else:
        start = time.monotonic()
        clear()
        data, trace = retrieve(x, users, y, a, path, seed, stage)
        clear()
        info = dict(key=signature, rows=len(users), edges=x.nnz, width=data["ids"].shape[1],
                    seconds=round(time.monotonic()-start, 2), retrieval_report=trace)
        if y is not None:
            info.update(coverage(data))
        save_arrays(file, **{key:value for key,value in data.items() if key!="features"})
        write_json(meta, info)
        for partial in path.glob("rows_*.npz"):
            partial.unlink(missing_ok=True)
    write_json(a.output / (stage+"_summary.json"), info)
    return data


def coverage(q):
    total = q["truth"].sum()
    hits = q["labels"].sum(1).astype(np.int64)
    ideal = IDCG[np.minimum(q["truth"], 20)]
    return dict(candidate_recall=float(hits.sum()/max(1, total)),
                macro_candidate_recall=float(np.mean(hits/q["truth"])),
                oracle_ndcg20=float(np.mean(IDCG[np.minimum(hits, 20)]/ideal)),
                zero_hit_users=int((hits == 0).sum()), positives=int(total),
                unreachable_positives=int(total-q["visible_truth"].sum()))


def make_train(a, x, allowed, stage, seed):
    # Hold out a block of users at a time. For a given query, all users
    # outside its block retain their visible evidence. The assignment of
    # edges to passes is disjoint, even if user blocks are shuffled.
    rr = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
    rng = np.random.default_rng(seed)
    assignment = rng.random(x.nnz)
    permitted = np.flatnonzero(allowed & (np.diff(x.indptr)>0))
    out = []
    for rep in range(a.passes):
        groups = np.array_split(rng.permutation(permitted), 2)
        for fold, group in enumerate(groups):
            keep = np.zeros(x.shape[0],bool)
            keep[group] = True
            mask = keep[rr] & (assignment>=.2*rep) & (assignment<.2*(rep+1))
            tr, labels = partition(x, mask)
            ids = np.flatnonzero(np.diff(labels.indptr)>0)
            if a.quick:
                ids = rng.permutation(ids)[:750]
            if not len(ids):
                continue
            tag = f"{stage}_pass{rep+1}_fold{fold+1}"
            log(tag, len(ids), "queries, visible graph", round(tr.nnz/x.nnz,4))
            q = view(a,tr,ids,labels,tag,seed+1013+37*rep+fold)
            out.append({k:q[k] for k in ("features","labels","truth","prefix")})
            del q
            if a.quick:
                break
    if not out:
        raise ValueError("No masked training rows")
    return out


def take20(score):
    # Stable ties preserve the prior shortlist ordering in all diagnostics.
    return np.argsort(-score,axis=1,kind="stable")[:,:20].copy()


def metrics(q, score):
    order = take20(score)
    y = np.take_along_axis(q["labels"], order, axis=1)
    hits = y.sum(1)
    nd = y @ DISC / IDCG[np.minimum(q["truth"], 20)]
    return nd, hits, {"NDCG@20": float(nd.mean()), "Recall@20": float(np.mean(hits/q["truth"])),
                      "users": len(nd), "hits": int(hits.sum())}


def model_input(views):
    samples = []
    for v in views:
        # Only feature statistics from masked training views; no tuning features.
        a = v["features"]
        samples.append(a[::max(1, len(a)//90), ::4].reshape(-1, D).astype(np.float32))
    data = np.concatenate(samples)
    return torch.from_numpy(data.mean(0)), torch.from_numpy(data.std(0).clip(.015))


class CandidateMessages(nn.Module):
    """One round of attention over the local candidate graph.

    Each candidate receives up to three directed messages. The softmax
    includes a null neighbor with logit zero, so the model can reduce the
    strength of all incoming messages together. The sentinel -1
    never becomes a real edge. Model comparisons use the same shortlist.
    """
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,16))
        self.message = nn.Sequential(nn.Linear(16*3+6,32),nn.SiLU(),nn.Linear(32,17))
        self.update = nn.Sequential(nn.Linear(16*4,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.update[-1].bias)
        nn.init.normal_(self.update[-1].weight,std=.005)
        self.register_buffer("rescale",torch.tensor([.5,5.,1.,15.,3.]))
    def forward(self, f, inp):
        n,k = f.shape[:2]
        edges = f[...,POINT_D:].reshape(n,k,NEIGHBORS,EDGE_WIDTH)
        where = edges[...,0].long()
        valid = where>=0
        rows = torch.arange(n,device=f.device)[:,None,None]
        pos = where.clamp_min(0)
        h = self.embed(inp)
        other = h[rows,pos]
        me = h[:,:,None,:].expand_as(other)
        raw = f[...,0]
        gap = (raw[rows,pos]-raw[:,:,None]).clamp(-5.,5.)[...,None]
        rel = (edges[...,1:]*self.rescale).clamp(0.,8.)
        m = self.message(torch.cat((me,other,other-me,rel,gap),-1))
        strength = m[...,0].masked_fill(~valid,-1.e4)
        alpha = torch.cat((strength,torch.zeros_like(strength[...,:1])),2).softmax(2)
        local = (m[...,1:]*alpha[...,:NEIGHBORS,None]).sum(2)
        # Also compare to competing candidates. Exclude self exactly from
        # both summaries, even when the highest logit is very large.
        w = torch.sigmoid(raw).clamp_min(1.e-5)[...,None]
        weighted = (h*w).sum(1,keepdim=True)-h*w
        peers = weighted/(w.sum(1,keepdim=True)-w).clamp_min(1.e-6)
        return self.update(torch.cat((h,local,peers,h-peers),-1)).squeeze(-1)


class Cross13(nn.Module):
    """Low-rank multiplicative feature crosses, with a residual at each step.

    The latent scores can have a different interpretation when the evidence
    is concentrated in one peer or one interest. Learn those interactions
    explicitly instead of requiring multiple splits on the rare subgroups.
    """
    def __init__(self,width):
        super().__init__()
        self.project = nn.Linear(width,64)
        self.cross = nn.ModuleList([nn.Sequential(nn.Linear(64,24,bias=False),
                                    nn.Linear(24,64)) for _ in range(2)])
        self.final = nn.Sequential(nn.LayerNorm(64),nn.Dropout(.10),nn.Linear(64,1))
        nn.init.normal_(self.final[-1].weight,std=.004)
        nn.init.zeros_(self.final[-1].bias)

    def forward(self,x):
        z = initial = self.project(x).clamp(-4.,4.)
        for layer in self.cross:
            z = z + initial*layer(z).clamp(-4.,4.)
        return self.final(z).squeeze(-1)


class LinkRank(nn.Module):
    """Learn a correction to the catalog log odds, conditional on the profile.

    A gate lets two experts specialize according to history length, community
    entropy and other user statistics. Both learn from the same labels.
    """
    def __init__(self, mu, sd, name):
        super().__init__()
        self.enhanced = name in ("evidence","slate","cross")
        self.cols = POINT_D if self.enhanced else CONTROL_D
        self.register_buffer("mu", mu[:self.cols].clone())
        self.register_buffer("sd", sd[:self.cols].clone())
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(TOKEN,16),nn.SiLU(),nn.Linear(16,10),nn.SiLU())
            for _ in range(2)])
        self.profile = [FEATURES.index(k) for k in
                        ("log_hist","user_entropy","profile_mean","profile_sd","within_user_mass","als_user")]
        self.gate = nn.Sequential(nn.Linear(len(self.profile),16), nn.SiLU(),
                                  nn.Linear(16,2), nn.Softmax(dim=-1))
        self.experts = nn.ModuleList([])
        width = T+40+self.cols-CONTROL_D
        for _ in range(2):
            expert = nn.Sequential(nn.Linear(width,96), nn.SiLU(),nn.Dropout(.12),
                                   nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
            nn.init.zeros_(expert[-1].bias)
            nn.init.normal_(expert[-1].weight,std=.005)
            self.experts.append(expert)
        self.messages = CandidateMessages(width) if name=="slate" else None
        self.cross = Cross13(width) if name=="cross" else None

    def forward(self, f):
        x = ((f[...,:self.cols]-self.mu)/self.sd).clamp(-7,7)
        gate = self.gate(x[:,0,self.profile])
        parts = [x[...,:T]]
        tokens = x[...,T:CONTROL_D].reshape(*x.shape[:2],2,SLOTS,TOKEN)
        present = f[...,T:CONTROL_D].reshape(*f.shape[:2],2,SLOTS,TOKEN)[...,0]>0
        for j, encoder in enumerate(self.encoders):
            mask = present[:,:,j,:,None]
            e = encoder(tokens[:,:,j])*mask
            parts += [e.sum(-2)/mask.sum(-2).clamp_min(1),e.amax(-2)]
        if self.enhanced:
            parts.append(x[...,CONTROL_D:POINT_D])
        inp = torch.cat(parts,-1)
        delta = torch.cat([expert(inp) for expert in self.experts],2)
        s = f[:,:,0]+(gate[:,None,:]*delta).sum(-1)
        if self.messages is not None:
            s = s+self.messages(f,inp)
        if self.cross is not None:
            s = s+self.cross(inp)
        return s


def cutoff_loss(s, y, ideal):
    """SL@20-inspired auxiliary loss for complete, unpadded candidate lists.

    Each held-out item competes with all unlabeled candidates, excluding
    other known positives. Confidence weights are detached and bounded.
    See https://arxiv.org/abs/2508.05673 for the cutoff-weighting idea.
    """
    s = s.float()
    pos = y.bool()
    with torch.no_grad():
        cutoff = s.topk(min(20, s.size(1)), dim=1).values[:, -1:]
        above = torch.sigmoid((s - cutoff) / .50)
        # Retain at least 35% weight even for a positive far below rank 20.
        hit_weight = (.35 + .65 * above) * pos
        # A very strong unlabeled item could be another hidden interaction.
        # Discount its contribution to the denominator by at most 20%.
        log_weight = torch.log1p(-.20 * above)
    tau = .70
    logits = s / tau
    # A finite sentinel also handles the rare all-positive candidate list.
    negatives = (logits + log_weight).masked_fill(pos, torch.finfo(logits.dtype).min)
    log_mass = torch.logsumexp(negatives, dim=1, keepdim=True)
    per_item = tau * F.softplus(log_mass - logits)
    return ((per_item * hit_weight).sum(1) / ideal.clamp_min(1.)).mean()


def rank_loss(s, y, ideal):
    # Softmax mass per retrieved positive / FULL ideal DCG. Absolute scale
    # is kept stable across batches. Queries without hits are still evaluated.
    ce = -(F.log_softmax(s, dim=1) * y).sum(1)/ideal
    # Exact change in truncated DCG for a positive/negative swap, restricted
    # to the top 24 currently highest-scoring unobserved alternatives.
    with torch.no_grad():
        order = s.argsort(1, descending=True)
        rank = order.argsort(1)
        disc = torch.where(rank < 20, 1./torch.log2(2.+rank.float()), 0.)
        neg = s.masked_fill(y.bool(), -1.e9).topk(min(24, s.shape[1]), dim=1).indices
        r, c = y.nonzero(as_tuple=True)
        w = (disc[r, c, None]-disc.gather(1, neg)[r]).abs()
        w *= (1.-y.gather(1, neg)[r])/ideal[r, None]
    gap = s.gather(1, neg)[r] - s[r, c, None]
    pair = (w*F.softplus(gap)).sum()/w.sum().clamp_min(1.)
    # Include queries with zero retrieved hits in the calibration term.
    calibration = F.binary_cross_entropy_with_logits(s, y, reduction="none").sum(1)/ideal
    return ce.mean() + .30*pair + .16*calibration.mean()


def smooth_ndcg13(s, y, ideal, temperature):
    """Smooth rank of each retrieved positive among this user's candidates.

    Pairwise sigmoids approximate the count ahead. Remove the item's own
    one-half contribution, apply the log discount and smooth the cutoff
    at 20.5. Use full hidden IDCG even for a query with one retrieved hit.
    This term complements calibration. It cannot reward unretrieved items.
    """
    r, j = y.nonzero(as_tuple=True)
    if not len(r):
        return 0.*s.sum()
    # Only [positive count, list length] comparisons, no quadratic list tensor.
    relative = (s.index_select(0,r)-s[r,j,None])/temperature
    ranks = .5 + torch.sigmoid(relative).sum(1)
    gain = torch.sigmoid((20.5-ranks)/1.6) / torch.log2(1.+ranks)
    return -(gain/ideal[r]).sum()/len(s)


@torch.no_grad()
def predict_net(net, q, dev, drop=None):
    net.eval()
    parts = []
    ncols = D if net.messages is not None else net.cols
    for lo in range(0, len(q["features"]), 96):
        x = torch.from_numpy(np.array(q["features"][lo:lo+96,:,:ncols], copy=True)).to(dev, torch.float32)
        # Reporting-only sensitivity checks on a copy AFTER recipe selection.
        if drop:
            if drop in ("motifs","slim","anchors","conditional","latent"):
                group = {"motifs": MOTIF_COLS,"slim": SLIM_COLS,"anchors": ANCHOR_COLS,
                         "conditional": LOCAL13_COLS,"latent": LATENT_COLS}[drop]
                cols = [FEATURES.index(col) for col in group]
                x[:,:,cols] = net.mu[cols]
            if drop in ("edges","anchors"):
                x[:,:,POINT_D:] = 0.
                x[:,:,POINT_D::EDGE_WIDTH] = -1.
        parts.append(net(x).cpu().numpy())
    pred = np.concatenate(parts)
    if not np.isfinite(pred).all():
        raise ArithmeticError("Invalid neural ranker scores")
    return pred


def monitor_score(a, q, scores, name, epoch, checkpoint, loss=None, lr=None):
    _, _, result = metrics(q, scores)
    cand = float(q["labels"].sum()/max(1,q["truth"].sum()))
    step = len(a.history)+1
    a.history.append(dict(step=step, model=name, epoch=epoch, **result))
    record = a.monitor.log_validation(step, result["NDCG@20"], result["Recall@20"],
                                      cand, train_loss=loss, learning_rate=lr)
    if record["is_best"]:
        # The model weights themselves live under the fingerprinted directory.
        write_json(a.cache/"best_monitor.json", dict(checkpoint=checkpoint,
                                                      run_key=a.key, **a.history[-1]))
    log(name, "step", epoch, "inner NDCG@20", round(result["NDCG@20"], 6))
    return result["NDCG@20"], a.monitor.should_stop


def stage_features13(a,views):
    """Avoid many epochs of shuffled disk I/O when GPU memory permits it.

    The disk copies remain the only checkpoints. Keep at least 5 GiB free
    for training and prediction. CPU and small GPUs use ordinary batching.
    """
    if a.device!="cuda" or a.stream_features:
        return None
    clear()
    size = sum(q["features"].nbytes for q in views)
    try:
        free,_ = torch.cuda.mem_get_info()
        if size+5*2**30 > free:
            log("Streaming training rows from disk",round(size/2**30,2),"GiB")
            return None
        blocks = []
        for q in views:
            source = q["features"]
            dest = torch.empty(source.shape,dtype=torch.float16,device=a.device)
            for i in range(0,len(source),256):
                batch = np.array(source[i:i+256],copy=True,order="C")
                dest[i:i+len(batch)].copy_(torch.from_numpy(batch))
            blocks.append(dest)
        log("Training rows cached on GPU",round(size/2**30,2),"GiB")
        return blocks
    except torch.cuda.OutOfMemoryError:
        log("Cannot stage the full table. Streaming the saved batches.")
        return None


def fit_net(a, views, tune, stage, stats, seed, fixed=None, name="context", cache=None):
    # The control pair shares initialization, as do the common layers of
    # the two challengers. Hold minibatch ordering fixed across all heads.
    stem = stage+"_"+name
    last, best = a.cache/(stem+"_last.pt"), a.cache/(stem+"_best.pt")
    seed_all(seed)
    net = LinkRank(*stats, name).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0005)
    start, best_value, chosen, bad = 0, -1., 0, 0
    epochs = fixed if fixed is not None else a.epochs
    if last.exists() and best.exists():
        ck = load_state(last)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start, best_value, chosen, bad = (ck[k] for k in ("epoch", "value", "chosen", "bad"))
        del ck
        log("Restoring", stem, "after epoch", start)
    plan = [(i, j) for i, q in enumerate(views) for j in range(0, len(q["truth"]), 64)]
    tick = time.monotonic()
    for ep in range(start+1, epochs+1):
        if tune is not None and bad >= a.patience:
            break
        seed_all(seed+ep)
        rng = np.random.default_rng(seed+ep)
        idx = [rng.permutation(len(q["truth"])) for q in views]
        net.train()
        losses = []
        for b, block in enumerate(rng.permutation(len(plan))):
            fold, lo = plan[block]
            q = views[fold]
            ids = idx[fold][lo:lo+64]
            ncols = D if net.messages is not None else net.cols
            if cache is None:
                f = torch.from_numpy(q["features"][ids,:,:ncols]).to(a.device,torch.float32)
            else:
                index = torch.as_tensor(ids,device=a.device,dtype=torch.long)
                k = q["features"].shape[1]
                f = cache[fold][index,:k,:ncols].float()
            y = torch.from_numpy(q["labels"][ids]).to(a.device, torch.float32)
            ideal = torch.as_tensor(IDCG[np.minimum(20, q["truth"][ids])],
                                    dtype=torch.float32, device=a.device)
            opt.zero_grad(set_to_none=True)
            s = net(f)
            loss = rank_loss(s, y, ideal)
            if name == "cross" and ep > 1:
                loss = loss + min(2.0,.55*(ep-1))*smooth_ndcg13(s,y,ideal,max(.105,.24-.024*(ep-2)))
            elif name != "context" and ep > 1:
                loss = loss + min(.30,.15*(ep-1))*cutoff_loss(s, y, ideal)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            a.batches += 1
            if (b+1) % 50 == 0:
                now = time.monotonic()
                a.monitor.log_batch(a.batches, train_loss=float(torch.stack(losses[-50:]).mean()),
                                    learning_rate=.001, batches_per_second=50/max(now-tick, 1e-6),
                                    gpu_memory_mb=torch.cuda.memory_allocated()/2**20
                                    if a.device=="cuda" else None)
                tick = now
        avg = float(torch.stack(losses).mean())
        stop = False
        if tune is not None:
            scores = predict_net(net, tune, a.device)
            value, stop = monitor_score(a, tune, scores, name, ep, best.name, avg, .001)
            if value > best_value:
                best_value, chosen, bad = value, ep, 0
                save_state(best, dict(net=net.state_dict(), epoch=ep, run_key=a.key))
            else:
                bad += 1
        else:
            chosen = ep
            if ep == 1 or ep == epochs:
                log(stem, ep, "/", epochs, "training loss", round(avg, 5))
            save_state(best, dict(net=net.state_dict(), epoch=ep, run_key=a.key))
        save_state(last, dict(net=net.state_dict(), opt=opt.state_dict(), epoch=ep,
                              value=best_value, chosen=chosen, bad=bad, run_key=a.key))
        tick = time.monotonic()
        if stop:
            break
    ck = load_state(best)
    net.load_state_dict(ck["net"])
    chosen = ck["epoch"]
    if tune is not None and start and not any(r["model"] == name for r in a.history):
        monitor_score(a, tune, predict_net(net, tune, a.device), name, chosen, best.name)
    return net.eval(), chosen


def tree_predict(model, q, threads, rounds=None):
    a = q["features"]
    pred = []
    for lo in range(0, len(a), 512):
        x = a[lo:lo+512,:,:CONTROL_D].astype(np.float32).reshape(-1, CONTROL_D)
        pred.append(model.predict(x, raw_score=True, num_iteration=rounds, num_threads=threads))
    return np.concatenate(pred).astype(np.float32).reshape(a.shape[:2])


def fit_tree(a, views, tune, stage, seed, fixed=None):
    # Always include hard head comparisons. Weight sampled tail comparisons
    # by their inverse sampling probability to estimate the full risk.
    import lightgbm as lgb
    best = a.cache/(stage+"_tree.txt")
    info = a.cache/(stage+"_tree.json")
    if not (best.exists() and info.exists()):
        count = 0
        for q in views:
            width = q["labels"].shape[1]
            head = min(40,width)
            pos = q["labels"][:,head:].sum(1).astype(int)
            count += int(np.minimum(head+pos+44,width).sum())
        X = np.empty((count, CONTROL_D), np.float32)
        Y = np.empty(count, np.float32)
        W = np.empty(count, np.float32)
        rng, lo = np.random.default_rng(seed), 0
        for q in views:
            for j, label in enumerate(q["labels"]):
                head = min(40, len(label))
                kept = np.r_[np.arange(head),head+np.flatnonzero(label[head:])]
                neg = head+np.flatnonzero(label[head:] == 0)
                take = min(len(neg), 44)
                idx = np.r_[kept,rng.choice(neg,take,replace=False)]
                hi = lo + len(idx)
                X[lo:hi] = q["features"][j, idx, :CONTROL_D]
                Y[lo:hi] = label[idx]
                W[lo:hi] = 1./IDCG[min(20, q["truth"][j])]
                W[lo+len(kept):hi] *= len(neg)/max(1, take)
                lo = hi
        if lo != count:
            raise AssertionError("Tree row count mismatch")
        W /= W.mean()
        rounds = fixed or (24 if a.quick else 200)
        params = dict(objective="binary", learning_rate=.055, num_leaves=31, min_data_in_leaf=250,
                      feature_fraction=.80, bagging_fraction=.9, bagging_freq=1,
                      lambda_l2=4., max_bin=95, verbosity=-1, deterministic=True,
                      force_col_wise=True, num_threads=a.threads, seed=seed)
        data = lgb.Dataset(X, label=Y, weight=W, feature_name=FEATURES[:CONTROL_D], params=params)
        data.construct()
        del X, Y, W
        log("LightGBM reranker", count, "rows", rounds, "trees")
        model = lgb.train(params, data, num_boost_round=rounds)
        del data
        chosen, value = rounds, -1.
        if tune is not None:
            for r in sorted(set(min(rounds, n) for n in (50, 100, 150, 200))):
                scores = tree_predict(model, tune, a.threads, r)
                v, stop = monitor_score(a, tune, scores, "tree", r, best.name)
                if v > value:
                    value, chosen = v, r
                    model.save_model(str(best), num_iteration=chosen)
                if stop:
                    break
        else:
            model.save_model(str(best), num_iteration=chosen)
        write_json(info, dict(rounds=chosen, samples=count))
        del model
    model = lgb.Booster(model_file=str(best))
    gain = model.feature_importance(importance_type="gain")
    pd.DataFrame(dict(feature=FEATURES[:CONTROL_D], gain=gain)).sort_values(
        "gain", ascending=False).to_csv(a.output/(stage+"_tree_importance.csv"), index=False)
    return model, read_json(info)["rounds"]


def _lambda13_offset(x):
    # LightGBM stores only tree increments. Use exactly this same observable
    # first-stage score as init_score in fitting and as the offset in inference.
    return .8 * np.clip(x[:, FEATURES.index("catalog_logit")], -12., 7.)


def lambda13_predict(model, q, threads, rounds=None):
    feats = q["features"]
    out = np.empty(feats.shape[:2], np.float32)
    for lo in range(0, len(feats), 160):
        block = out[lo:lo+160]
        x = np.ascontiguousarray(feats[lo:lo+160, :, :POINT_D], dtype=np.float32)
        x = x.reshape(-1, POINT_D)
        delta = model.predict(x, raw_score=True, num_iteration=rounds, num_threads=threads)
        block[:] = (delta + _lambda13_offset(x)).reshape(block.shape)
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite LambdaRank scores")
    return out


def _lambda13_dataset(lgb, views, params, seed):
    # Sample WHOLE queries if the dense float32 table would exceed 2.4 GB.
    # Within each, include a hard head, independent expert picks and uniform
    # exploration. Never force in a tail item just because it is a positive.
    rng = np.random.default_rng(seed)
    names = FEATURES[:POINT_D]
    alt = [names.index(s) for s in ("local_elastic", "conditional_score", "latent_cf_raw", "latent_hist_raw")
           if s in names]
    plan = []
    n_hit = kept_hit = total_queries = 0
    for vi, q in enumerate(views):
        k = q["labels"].shape[1]
        size, head = min(k, 112), min(k, 80)
        for j, y in enumerate(q["labels"]):
            total_queries += 1
            if size == k:
                idx = np.arange(k, dtype=np.int32)
            else:
                keep = np.zeros(k, dtype=bool)
                keep[:head] = True
                for col in alt:
                    z = q["features"][j, head:, col]
                    if z.max() > z.min():
                        keep[head + np.argpartition(z, -4)[-4:]] = True
                fill = size - int(keep.sum())
                keep[rng.choice(np.flatnonzero(~keep), fill, replace=False)] = True
                idx = np.flatnonzero(keep).astype(np.int32)
            pos = int(y[idx].sum())
            n_hit += int(y.sum())
            kept_hit += pos
            if pos == 0 or pos == len(idx):
                continue  # No positive-negative pair, so no ranking gradient.
            # LambdaRank internally divides by the sampled group's IDCG@20.
            # Convert this to full hidden IDCG, including unretrieved items.
            truth = int(q["truth"][j])
            if truth < pos:
                raise ValueError("Candidate positives exceed hidden count")
            ratio = IDCG[min(pos, 20)] / IDCG[min(truth, 20)]
            plan.append((vi, j, idx, ratio))
    if not plan:
        raise ValueError("LambdaRank requires nonconstant training groups")
    cap = max(1, 2_400_000_000 // (4 * POINT_D * max(len(p[2]) for p in plan)))
    useful = len(plan)
    if useful > cap:
        plan = [plan[i] for i in np.sort(rng.choice(useful, cap, replace=False))]
    groups = np.array([len(p[2]) for p in plan], np.int32)
    count = int(groups.sum())
    x = np.empty((count, POINT_D), np.float32)
    y = np.empty(count, np.float32)
    w = np.empty(count, np.float32)
    lo = 0
    for vi, j, idx, ratio in plan:
        hi = lo + len(idx)
        x[lo:hi] = views[vi]["features"][j, idx, :POINT_D]
        y[lo:hi] = views[vi]["labels"][j, idx]
        w[lo:hi] = ratio
        lo = hi
    if lo != count:
        raise AssertionError("LambdaRank group size mismatch")
    details = dict(queries=total_queries, informative=useful, used=len(plan),
                   rows=count, positives=int(y.sum()), pre_cap_hits=kept_hit,
                   pool_hits=n_hit, features=POINT_D, offset="0.8*clip(catalog_logit,-12,7)")
    log("LambdaRank sampling", details)
    data = lgb.Dataset(x, label=y, group=groups, weight=w, init_score=_lambda13_offset(x),
                       feature_name=names, params=params, free_raw_data=True)
    data.construct()
    return data, details


def fit_lambda13(a, views, tune, stage, seed, fixed=None):
    """Residual LambdaRank (Burges et al., 2006) via LightGBM (Ke et al., 2017)."""
    import lightgbm as lgb
    best = a.cache / (stage + "_lambda.txt")
    info = a.cache / (stage + "_lambda.json")
    if not (best.is_file() and info.is_file()):
        if not views:
            raise FileNotFoundError("Incomplete LambdaRank checkpoint for " + stage)
        params = dict(objective="lambdarank", metric="None", label_gain=[0, 1],
                      lambdarank_truncation_level=20, lambdarank_norm=False,
                      learning_rate=.045, num_leaves=23, min_data_in_leaf=300,
                      lambda_l2=8., feature_fraction=.75, max_bin=95, verbosity=-1,
                      deterministic=True, force_col_wise=True, num_threads=a.threads,
                      seed=int(seed))
        data, details = _lambda13_dataset(lgb, views, params, seed)
        rounds = int(fixed) if fixed is not None else (24 if a.quick else 240)
        log("LambdaRank fitting", stage, rounds, "trees")
        model = lgb.train(params, data, num_boost_round=rounds)
        del data
        available = int(model.num_trees())
        chosen, value, curve = available, -1., []
        if fixed is None and tune is not None:
            grid = (8, 16, 24) if a.quick else (30, 60, 100, 150, 200, 240)
            for r in sorted({min(n, available) for n in grid}):
                scores = lambda13_predict(model, tune, a.threads, r)
                v, stop = monitor_score(a, tune, scores, "lambda", r, best.name)
                curve.append(dict(rounds=r, ndcg20=float(v)))
                if v > value:
                    value, chosen = v, r
                if stop:
                    break
        tmp = best.with_suffix(".part")
        model.save_model(str(tmp), num_iteration=chosen)
        os.replace(tmp, best)
        gain = model.feature_importance(importance_type="gain", iteration=chosen)
        details.update(rounds=chosen, requested=rounds, seed=int(seed), curve=curve,
                       top_gain={FEATURES[i]:float(gain[i]) for i in np.argsort(-gain)[:25]})
        write_json(info, details)
        del model
    model = lgb.Booster(model_file=str(best))
    chosen = int(read_json(info)["rounds"])
    if model.feature_name() != FEATURES[:POINT_D] or model.num_trees() != chosen:
        raise ValueError("LambdaRank checkpoint incompatible with current schema or round count")
    return model, chosen


def narrow13(q):
    """View of the original candidate prefix, without copying the large arrays."""
    if q is None:
        return None
    k = int(q["prefix"])
    return {key:(val[:,:k] if key in ("features","logits","ids","labels","pop") else val)
            for key,val in q.items()}


def train(a, views, tune, stage, fixed=None):
    settings, models = {}, {}
    ref = [narrow13(q) for q in views]
    narrow = narrow13(tune)
    stats, original_stats = model_input(views), model_input(ref)
    cache = stage_features13(a,views)
    for name in NET_NAMES:
        control = name in LEGACY_MODELS
        models[name], settings[name] = fit_net(
            a, ref if control else views, narrow if control else tune, stage,
            original_stats if control else stats, a.seed+(1807 if name=="cross" else 700),
            None if fixed is None else fixed[name], name=name, cache=cache)
    del cache
    clear()
    if not a.no_tree:
        models["tree"], settings["tree"] = fit_tree(
            a, ref, narrow, stage, a.seed+960, None if fixed is None else fixed["tree"])
        clear()
        models["lambda"], settings["lambda"] = fit_lambda13(
            a, views, tune, stage, a.seed+1507, None if fixed is None else fixed["lambda"])
        write_json(a.output/(stage+"_lambda.json"),read_json(a.cache/(stage+"_lambda.json")))
    return models, settings


def model_file13(stage,name):
    return f"{stage}_{name}.txt" if name in ("tree","lambda") else f"{stage}_{name}_best.pt"


def fitted_stage(a, x, allowed, stage, seed, tune=None, fixed=None):
    """A fit marker is committed before releasing bulky training matrices.

    The marker, trained weights and the view summaries suffice for exact
    reuse. Incomplete stages retain their per-view and per-epoch checkpoints.
    """
    marker = a.cache/(stage+"_fitted.json")
    names = NET_NAMES
    needed = [a.cache/f"{stage}_{name}_best.pt" for name in names]
    if not a.no_tree:
        needed.extend(a.cache/f"{stage}_{kind}.{ext}" for kind in ("tree","lambda")
                      for ext in ("txt","json"))
    if marker.is_file() and all(p.is_file() for p in needed):
        status = read_json(marker)
        settings = status["settings"]
        if (status["key"] != a.key or status["graph"] != fingerprint(x)
                or (fixed is not None and fixed != settings)):
            raise ValueError("Mismatched fit marker")
        log(stage, "restoring fitted models", settings)
        models = {}
        for name in names:
            state = load_state(a.cache/f"{stage}_{name}_best.pt")
            if state["run_key"] != a.key or state["epoch"] != settings[name]:
                raise ValueError("Mismatched neural checkpoint")
            net = LinkRank(torch.zeros(D),torch.ones(D),name)
            net.load_state_dict(state["net"])
            models[name] = net.to(a.device).eval()
        if not a.no_tree:
            models["tree"], rounds = fit_tree(a, [], None, stage, a.seed+960, settings["tree"])
            if rounds != settings["tree"]:
                raise ValueError("Mismatched tree checkpoint")
            models["lambda"], rounds = fit_lambda13(a, [], None, stage, a.seed+1507, settings["lambda"])
            if rounds != settings["lambda"]:
                raise ValueError("Mismatched LambdaRank checkpoint")
            write_json(a.output/(stage+"_lambda.json"),read_json(a.cache/(stage+"_lambda.json")))
        for file in sorted(a.cache.glob(stage+"_pass*_fold*/summary.json")):
            write_json(a.output/(file.parent.name+"_summary.json"), read_json(file))
        if tune is not None:
            a.restored_predictions = scores_for(a,tune,models)
            for name, scores in a.restored_predictions.items():
                if name != "catalog":
                    subset = narrow13(tune) if name in LEGACY_MODELS else tune
                    monitor_score(a,subset,scores[:,:subset["labels"].shape[1]],name,
                                  settings[name],model_file13(stage,name))
    else:
        views = make_train(a,x,allowed,stage,seed)
        models, settings = train(a,views,tune,stage,fixed)
        if not all(p.is_file() for p in needed):
            raise RuntimeError("Missing fitted weights")
        write_json(marker,dict(key=a.key, graph=fingerprint(x), settings=settings,
                               rows=sum(len(q["truth"]) for q in views)))
        del views
        clear()
    if not a.keep_features:
        freed = 0
        for directory in a.cache.glob(stage+"_pass*_fold*"):
            if not (directory/"summary.json").is_file():
                continue
            # Only regenerate-able training views created by this exact run.
            # Keep model weights, view summary, tune, outer and test views.
            for leaf in ("features.npy","view.npz"):
                file = directory/leaf
                if file.is_file():
                    freed += file.stat().st_size
                    file.unlink()
        if freed:
            log(stage, "released", round(freed/2**30,2), "GiB of training matrices")
    clear()
    return models, settings


def scores_for(a, q, models):
    raw = {"catalog":q["logits"]}
    for name, model in models.items():
        raw[name] = (lambda13_predict(model,q,a.threads) if name=="lambda"
                     else tree_predict(model,q,a.threads) if name=="tree"
                     else predict_net(model,q,a.device))
    out = {}
    for key, pred in raw.items():
        norm = pred[:,:int(q["prefix"])] if key in LEGACY_MODELS else pred
        cut = min(80,norm.shape[1])
        head = np.partition(norm,-cut,axis=1)[:,-cut:]
        z = (pred-head.mean(1,keepdims=True))/head.std(1,keepdims=True).clip(.08)
        if not np.isfinite(z).all():
            raise ArithmeticError("Invalid predictions from "+key)
        out[key] = z
    return out


def restrict13(q,scores):
    # A zero challenger weight reproduces the original list length as well
    # as the original scores. Do not let exploratory picks displace a control.
    out = scores.copy()
    out[:,int(q["prefix"]):] = -1.e6
    return out


def combine(q, preds, recipe):
    if "control" in recipe:
        base = combine(q,preds,recipe["control"])
        candidate = combine(q,preds,recipe["challenger"])
        a = np.full((len(base),1),float(recipe["alpha"]),np.float32)
        for key,group in segments(q["history"]):
            a[group,0] = float(recipe["alpha_by_history"][key])
        mixed = (1.-a)*base + a*candidate
        mixed[a[:,0]<=0.,int(q["prefix"]):] = -1.e6
        return mixed
    if "weights" in recipe:
        out = sum(preds[k]*float(w) for k,w in recipe["weights"].items())
        for label, mask in segments(q["history"]):
            if not mask.any():
                continue
            local = recipe["segments"][label]
            strength = float(local["strength"])
            spec = sum(preds[k][mask]*float(w) for k,w in local["weights"].items())
            out[mask] = (1.-strength)*out[mask]+strength*spec
    else:
        out = sum(preds[k]*float(w) for k,w in recipe.items())
    cold = q["history"]==0
    if cold.any():
        out[cold] = np.log1p(q["pop"][cold])
    return out


def segments(h):
    return [("0-5",h<=5),("6-20",(h>5)&(h<=20)),("21+",h>20)]


def choose_control(a, q, preds, settings):
    # Compare a small prespecified grid. For each history length prefer the
    # global recipe unless a local alternative survives a paired uncertainty
    # penalty on the inner sample. Shrink local changes toward global weights.
    grid = [dict(catalog=1.),dict(context=1.),dict(cutoff=1.),
            dict(context=.5,cutoff=.5),dict(catalog=.25,context=.375,cutoff=.375)]
    if "tree" in preds:
        grid.extend([dict(tree=1.), dict(context=.5,tree=.5), dict(context=.75,tree=.25),
                     dict(cutoff=.5,tree=.5),dict(context=.25,cutoff=.25,tree=.5),
                     dict(context=.4,cutoff=.4,tree=.2),
                     dict(catalog=.1,context=.3,cutoff=.3,tree=.3)])
    trials, values = [], []
    for recipe in grid:
        nd,_,result = metrics(q,combine(q,preds,recipe))
        trials.append(dict(weights=recipe,**result))
        values.append(nd)
    values = np.stack(values)
    # Prefer a diversified blend if the inner winner is within one
    # paired standard error of it, limiting noisy winner selection.
    winner = int(values.mean(1).argmax())
    anchor = (grid.index(dict(context=.25,cutoff=.25,tree=.5))
              if "tree" in preds else grid.index(dict(context=.5,cutoff=.5)))
    delta = values[winner]-values[anchor]
    se = float(delta.std(ddof=1)/math.sqrt(len(delta))) if len(delta)>1 else 0.
    idx = anchor if delta.mean() <= se else winner
    choice = dict(weights=grid[idx],segments={})
    for name,mask in segments(q["history"]):
        n = int(mask.sum())
        j, strength = idx, 0.
        if n>=300:
            diff = values[:,mask]-values[idx,mask]
            lower = diff.mean(1)-1.5*diff.std(1,ddof=1)/math.sqrt(n)
            j = int(lower.argmax())
            if lower[j]>0:
                strength = min(.60,n/(n+900.))
        choice["segments"][name] = dict(weights=grid[j],strength=strength,n=n)
    proposed = combine(q,preds,choice)
    if metrics(q,proposed)[2]["NDCG@20"] < trials[idx]["NDCG@20"]:
        for spec in choice["segments"].values():
            spec["strength"] = 0.
    selected = combine(q,preds,choice)
    selection = dict(recipe=choice, fit=settings, trials=trials, inner=metrics(q,selected)[2],
                     run_key=a.key, inner_coverage=a.tune_cov, raw_best=grid[winner],
                     paired_se_vs_anchor=se, anchor=grid[anchor])
    return selection


def compare13(q, pred, baseline):
    """Prespecified challengers and a stability check on the inner users.

    All underlying scorers and the reference recipe are fixed within this
    diagnostic. Fit blend weights on four fifths and inspect the remaining
    fifth. Early stopping also used the inner cohort, so these are stability
    diagnostics. Only the later outer evaluation assesses the entire pipeline.
    """
    trials = [
        {"evidence":1.}, {"slate":1.}, {"cross":1.},
        {"evidence":.5,"slate":.5}, {"slate":.5,"cross":.5},
        {"evidence":.5,"cross":.5}, {"evidence":.25,"slate":.375,"cross":.375},
        {"evidence":.2,"slate":.6,"cross":.2}, {"evidence":.2,"slate":.2,"cross":.6}]
    if "lambda" in pred:
        trials.extend([
            {"lambda":1.}, {"lambda":.5,"cross":.5}, {"lambda":.5,"slate":.5},
            {"lambda":.5,"evidence":.5}, {"lambda":.5,"evidence":.1,"slate":.2,"cross":.2},
            {"lambda":.25,"evidence":.25,"slate":.25,"cross":.25},
            {"lambda":.1,"evidence":.2,"slate":.35,"cross":.35},
            {"lambda":.15,"slate":.65,"cross":.2}, {"lambda":.15,"slate":.2,"cross":.65}])
    ref = combine(q,pred,baseline)
    target = metrics(q,restrict13(q,ref))[0]
    curve = [np.zeros_like(target)]
    detail = [dict(weights={},alpha=0.,penalized_gain=0.,index=0)]
    for weights in trials:
        if not math.isclose(sum(weights.values()),1.):
            raise ValueError("Invalid ensemble recipe")
        alternative = combine(q,pred,weights)
        for alpha in (.15,.30,.50,.75,1.):
            nd,_,measure = metrics(q,(1.-alpha)*ref + alpha*alternative)
            d = nd-target
            curve.append(d)
            detail.append(dict(weights=weights,alpha=alpha,**measure,paired=by_user(d),index=len(detail)))
    return np.stack(curve),detail,ref,target


def lower13(d, factor=1.):
    n = d.shape[-1]
    if n < 2:
        return d.mean(axis=-1)
    return d.mean(axis=-1)-factor*d.std(axis=-1,ddof=1)/math.sqrt(n)


def choose(a, q, preds, settings):
    width = int(q["prefix"])
    base_preds = {key:p[:,:width] for key,p in preds.items() if key in LEGACY_MODELS}
    baseline = choose_control(a,narrow13(q),base_preds,settings)
    baseline["inner_coverage"] = coverage(narrow13(q))
    old = baseline["recipe"]
    delta,trials,base,target = compare13(q,preds,old)
    lower = lower13(delta)
    for j,t in enumerate(trials):
        t["penalized_gain"] = float(lower[j])
    best = int(np.argmax(lower))
    members = [best]
    checks = []
    held = np.zeros_like(target)
    # Stratify folds using only the visible history bucket.
    rng = np.random.default_rng(a.seed+9323)
    fold = np.empty(len(target),np.int32)
    for _,g in segments(q["history"]):
        ids = rng.permutation(np.flatnonzero(g))
        fold[ids] = np.arange(len(ids))%5
    for f in range(5):
        g = fold==f
        if not g.any() or (~g).sum()<2:
            continue
        j = int(np.argmax(lower13(delta[:,~g])))
        members.append(j)
        held[g] = delta[j,g]
        checks.append(dict(fold=f,train=int((~g).sum()),held=int(g.sum()),winner=j,
                           validation=by_user(held[g])))
    # Average the picked coefficients before ranking. Folds that preferred the
    # baseline contribute zero. Rescore the actual averaged mixture.
    mass = {}
    for j in members:
        for name,w in trials[j]["weights"].items():
            mass[name] = mass.get(name,0.) + w*trials[j]["alpha"]/len(members)
    total = sum(mass.values())
    average = {k:w/total for k,w in mass.items()} if total else {"slate":1.}
    winner = trials[best]
    candidate = winner["weights"] or average
    weight = winner["alpha"]
    def assess(variant,alpha):
        if not alpha:
            return target
        return metrics(q,(1.-alpha)*base+alpha*combine(q,preds,variant))[0]
    average_gain = assess(average,total)-target
    if total and lower13(average_gain)>0 and lower13(average_gain,.6) >= .80*lower[best]:
        candidate,weight = average,min(1.,total)
    # A winner that fails on the held folds needs stronger evidence.
    if checks and held.mean() <= 0 and lower13(assess(candidate,weight)-target,1.65)<=0:
        weight = 0.
    global_nd = assess(candidate,weight)
    sub = {label:weight for label,_ in segments(q["history"])}
    # Test the same mix in each history bucket, shrink local weights and
    # demand a paired gain for the actual final recipe across ALL users.
    if weight>0:
        grid = sorted(set([0.,.15,.3,.5,.75,1.,weight]))
        choices = np.stack([assess(candidate,t) for t in grid])
        for label,g in segments(q["history"]):
            n = int(g.sum())
            if n >= 350:
                advantage = lower13((choices-global_nd)[:,g],1.6)
                pick = int(np.argmax(advantage))
                if advantage[pick]>0:
                    sub[label] += min(.65,n/(n+1200.))*(grid[pick]-weight)
    recipe = dict(control=old,challenger=candidate,alpha=weight,alpha_by_history=sub)
    scores = combine(q,preds,recipe)
    nd,_,measure = metrics(q,scores)
    if lower13(nd-target) < lower13(global_nd-target):
        recipe["alpha_by_history"] = {label:weight for label in sub}
        scores = combine(q,preds,recipe)
        nd,_,measure = metrics(q,scores)
    if lower13(nd-target)<=0:
        recipe["alpha"] = 0.
        recipe["alpha_by_history"] = {label:0. for label in sub}
        scores = combine(q,preds,recipe)
        nd,_,measure = metrics(q,scores)
    stability = dict(folds=checks, held_gain=by_user(held),
                     best_full=best, average=average,average_weight=total,
                     average_gain=by_user(average_gain),
                     note="Inner blend stability only. Heads, early stopping and reference are shared.")
    selection = dict(recipe=recipe, fit=settings, control_selection=baseline,
        trials=trials, inner=measure, paired_vs_control=by_user(nd-target), stability=stability,
        uses_new_models=any(w>0 for w in recipe["alpha_by_history"].values()),
        run_key=a.key, inner_coverage=a.tune_cov)
    write_json(a.cache/"selection.json",selection)
    write_json(a.output/"selection.json",selection)
    monitor_score(a,q,scores,"locked_blend",1,"selection.json")
    log("V011-style control inner",baseline["inner"],"V013 inner",measure)
    log("Trials",len(trials)-1,"plus prefix control. Fold winners",members[1:])
    log("New model weights by history",recipe["alpha_by_history"])
    if not selection["uses_new_models"]:
        log("The rebuilt control won the inner comparison.")
    return selection


def by_user(delta):
    avg = float(delta.mean())
    err = 1.96 * float(delta.std(ddof=1))/math.sqrt(len(delta)) if len(delta)>1 else 0.
    return dict(gain=avg, descriptive_95pct=[avg-err, avg+err],
                improved=int((delta>1e-10).sum()), hurt=int((delta < -1e-10).sum()),
                unchanged=int((np.abs(delta)<=1e-10).sum()))


@njit
def held_support(up, ui, ip, iu, yp, yi, users):
    """Count all held-out items by support AFTER model choice and prediction.

    Column 0 has no audience, column 1 has an audience but no shared peer,
    column 2 has exactly one shared peer, and column 3 has several.
    No truth item is inserted into any model feature or candidate list.
    """
    flag = np.full(len(up)-1, -1, np.int32)
    result = np.zeros((len(users),4),np.int32)
    for b in range(len(users)):
        u = users[b]
        for p in range(up[u],up[u+1]):
            j = ui[p]
            for t in range(ip[j],ip[j+1]):
                flag[iu[t]] = b
        for p in range(yp[u],yp[u+1]):
            i = yi[p]
            if ip[i] == ip[i+1]:
                result[b,0] += 1
                continue
            count = 0
            for t in range(ip[i],ip[i+1]):
                if flag[iu[t]] == b:
                    count += 1
                    if count == 2:
                        break
            result[b,count+1] += 1
    return result


def disagreement13(a,q,pred,recipe,score,old_score):
    """Compact, label-blind union of shortlists, for the next analysis.

    Store within-query positions only. No competition IDs, raw interaction
    matrix, model weights or test scores. The union is exact for each
    constituent top 20, approximate for hypothetical future blends.
    """
    count = q["truth"]
    history = q["history"]
    width = int(q["prefix"])
    reference,ref_hits,_ = metrics(q,old_score)
    main,main_hits,_ = metrics(q,score)
    old = take20(old_score)
    selected = take20(score)
    y = q["labels"]
    eligible = np.zeros_like(y,dtype=bool)
    chosen = np.zeros_like(eligible)
    np.put_along_axis(eligible,old,True,1)
    np.put_along_axis(chosen,selected,True,1)
    keep = eligible|chosen
    best = np.maximum(reference,main)
    rows = []
    columns = {}
    for name,p in pred.items():
        values = combine(q,pred,{name:1.})
        if name in LEGACY_MODELS:
            values = restrict13(q,values)
        order = take20(values)
        np.put_along_axis(keep,order,True,1)
        nd,hits,measure = metrics(q,values)
        best = np.maximum(best,nd)
        columns[name] = nd
        correct = np.take_along_axis(y,order,1)
        add = ~np.take_along_axis(eligible,order,1)
        unseen = ~np.take_along_axis(chosen,order,1)
        for group,g in [("all",count>0)]+segments(history):
            if not g.any():
                continue
            d = by_user((nd-reference)[g])
            rows.append(dict(model=name,history=group,users=int(g.sum()),
                ndcg20=float(nd[g].mean()),recall20=float(np.mean(hits[g]/count[g])),
                vs_control=d["gain"],low=d["descriptive_95pct"][0],high=d["descriptive_95pct"][1],
                changed_items_vs_control=int(add[g].sum()),
                extra_hits_vs_control=int((correct[g]*add[g]).sum()),
                missed_by_selected=int((correct[g]*unseen[g]).sum()),
                users_rescued_vs_control=int(((ref_hits[g]==0)&(hits[g]>0)).sum()),
                users_lost_vs_control=int(((ref_hits[g]>0)&(hits[g]==0)).sum()),
                graph_discovery_hits=int((correct[g]*(order[g]>=width)).sum())))
    pd.DataFrame(rows).to_csv(a.output/"ranker_comparison.csv",index=False)
    # Include both sides of the selected cutoff to characterize near misses.
    np.put_along_axis(keep,np.argsort(-score,axis=1,kind="stable")[:,:40],True,1)
    row,col = np.nonzero(keep)
    offset = np.r_[0,np.cumsum(keep.sum(1),dtype=np.int64)]
    if len(col)!=offset[-1] or (np.diff(offset)<20).any():
        raise ValueError("Review list indexing error")
    trace = np.column_stack([p[row,col] for p in pred.values()]).astype(np.float32,copy=False)
    save_arrays(a.output/"validation_candidates.npz",
                offsets=offset,position=col.astype(np.int16),prefix=np.int32(width),
                history=history.astype(np.int32),truth=count.astype(np.int32),
                labels=y[row,col].astype(np.uint8), model_names=np.asarray(list(pred)),
                z_scores=trace, selected=score[row,col].astype(np.float32),
                control=old_score[row,col].astype(np.float32),
                pop=q["pop"][row,col].astype(np.int32),
                peer_log=q["features"][row,col,FEATURES.index("distinct_consumers")])
    # How much would be left if the extra picks were forbidden at the end?
    fixed = metrics(narrow13(q),score[:,:width])
    unrestricted = combine(q,pred,recipe["control"])
    joint = metrics(q,unrestricted)
    selected_y = np.take_along_axis(y,selected,1)
    extra = selected>=width
    report = dict(prefix=width,total_width=y.shape[1],review_positions=len(row),
        prefix_only_fixed_scores=fixed[2],discovery_gain=by_user(main-fixed[0]),
        discovery_chosen=int(extra.sum()),discovery_hits=int((selected_y*extra).sum()),
        control_on_expanded_list=joint[2],ranking_delta_same_list=by_user(main-joint[0]),
        selected_vs_reference=by_user(main-reference),
        optimistic_user_oracle=float(best.mean()),
        note="Oracle picks a different ranker per user with hindsight. "
             "Prefix comparisons keep all scores fixed. No refit or reselection.")
    report["by_history"] = {name:dict(
        added=int(extra[g].sum()),extra_hits=int((selected_y[g]*extra[g]).sum()),
        gain=by_user((main-fixed[0])[g]),
        oracle_margin=float((best-main)[g].mean()),
        retrieved_but_missed=int(((y[g].sum(1)>0)&(main_hits[g]==0)).sum()))
        for name,g in segments(history) if g.any()}
    write_json(a.output/"discovery.json",report)
    return report,columns


def evaluate(a, q, truth, pred, recipe, visible):
    score = combine(q, pred, recipe)
    old_score = restrict13(q,combine(q,pred,recipe["control"]))
    previous, old_hits, old_summary = metrics(q,old_score)
    ev, ev_hits, _ = metrics(q,combine(q,pred,{"evidence":1.}))
    graph, graph_hits, _ = metrics(q,combine(q,pred,{"slate":1.}))
    control = restrict13(q,combine(q, pred, {"catalog": 1.}))
    path = restrict13(q,combine(q, pred, {"context": 1.}))
    nd, hits, main = metrics(q, score)
    ref, hits0, _ = metrics(q, control)
    challenger = metrics(q, path)[0]
    cutoff_nd = metrics(q, restrict13(q,combine(q, pred, {"cutoff": 1.})))[0]
    before = coverage(q)
    discovery, per_head = disagreement13(a,q,pred,recipe,score,old_score)
    model = {}
    for name in pred:
        s = combine(q,pred,{name:1.})
        if name in LEGACY_MODELS:
            s = restrict13(q,s)
        model[name] = metrics(q,s)[2]
    model["fixed_within_shortlist"] = metrics(q, q["features"][:, :, BASE_COLS.index("rrf")].astype(np.float32))[2]
    # Score true first-stage top 20 directly, independently of pool membership.
    single = {}
    for i, name in enumerate(CHANNELS+LATENT_HEADS):
        h = edge_labels(truth, q["users"], q["heads"][:, i])
        vals = h @ DISC / IDCG[np.minimum(20, q["truth"])]
        single[name] = {"NDCG@20": float(vals.mean()),
                        "Recall@20": float(np.mean(h.sum(1)/q["truth"]))}
    count, hist = q["truth"], q["history"]
    retrieved = q["labels"].sum(1).astype(np.int64)
    top, base = take20(score), take20(control)
    a1 = np.take_along_axis(q["labels"], top, 1)
    a0 = np.take_along_axis(q["labels"], base, 1)
    # Work in candidate-column space so that no raw user or item IDs are exported.
    def in_top(pos):
        result = np.zeros_like(q["labels"], dtype=bool)
        np.put_along_axis(result, pos, True, axis=1)
        return result
    added = ~np.take_along_axis(in_top(base), top, 1)
    lost = ~np.take_along_axis(in_top(top), base, 1)
    ideal = IDCG[np.minimum(20, count)]
    change = ((a1 * added) @ DISC - (a0 * lost) @ DISC)/ideal
    segs = {}
    for name, g in segments(hist):
        if g.any():
            segs[name] = dict(users=int(g.sum()), ndcg=float(nd[g].mean()),
                              catalog=float(ref[g].mean()), context=float(challenger[g].mean()),
                              control=float(previous[g].mean()), slate=float(graph[g].mean()),
                              recall=float((hits[g]/count[g]).mean()),
                              pool_recall=float(retrieved[g].sum()/count[g].sum()),
                              oracle=float((IDCG[np.minimum(20,retrieved[g])]/ideal[g]).mean()),
                              no_candidate_hits=int((retrieved[g]==0).sum()))
    by_pop = {}
    pos = q["labels"].astype(bool)
    chosen = in_top(top)
    # Only counts among retrieved positives; unretrieved ones have a separate total.
    for name, g in [("1-5",q["pop"]<=5), ("6-25",(q["pop"]>5)&(q["pop"]<=25)),
                    ("26-100",(q["pop"]>25)&(q["pop"]<=100)), ("101+",q["pop"]>100)]:
        by_pop[name] = dict(retrieved_positives=int((g&pos).sum()), hits=int((g&pos&chosen).sum()),
                            recommended=int((g&chosen).sum()))
    no_local = q["features"][:,:,BASE_COLS.index("direct")] < .5
    support = {}
    vt = visible.T.tocsr()
    evidence = held_support(visible.indptr,visible.indices,vt.indptr,vt.indices,
                            truth.indptr,truth.indices,q["users"])
    if not np.array_equal(evidence.sum(1), count):
        raise AssertionError("All-truth diagnostic mismatch")
    support["no_visible_audience"] = dict(held=int(evidence[:,0].sum()), hits=0)
    peer_log = q["features"][:,:,FEATURES.index("distinct_consumers")]
    for name,g,totals in (("direct",~no_local,evidence[:,2:].sum(1)),
                          ("indirect",no_local,evidence[:,1]),
                          ("one_peer",(peer_log>.1)&(peer_log<.9),evidence[:,2]),
                          ("several_peers",peer_log>=.9,evidence[:,3])):
        held, found, converted = int(totals.sum()), int((g&pos).sum()), int((g&pos&chosen).sum())
        if found > held:
            raise AssertionError("Inconsistent peer-support counts for "+name)
        support[name] = dict(held=held, retrieved_positives=found, missed_pool=held-found,
                             hits=converted, recommended=int((g&chosen).sum()),
                             candidate_recall=found/max(1,held), recall20=converted/max(1,held))
    # Report early ranks and actual conversions. Compute these diagnostics
    # after ranking. No reporting label changes a candidate or model weight.
    audit_k = q["control_ids"].shape[1]
    selected_ids = np.take_along_axis(q["ids"],top,1)
    def membership(rows, reference):
        result = np.empty(rows.shape, bool)
        for i in range(0,len(rows),256):
            sl = slice(i,i+256)
            result[sl] = (rows[sl,:,None] == reference[sl,None,:]).any(2)
        return result
    outside_old = ~membership(selected_ids, q["control_ids"])
    promoted = ((top < audit_k) & outside_old & a1.astype(bool)).sum(1)
    beyond = ((top >= audit_k) & a1.astype(bool)).sum(1)
    weak = np.take_along_axis(no_local, top, axis=1)
    old_top = take20(old_score)
    old_truth = np.take_along_axis(q["labels"],old_top,1)
    prior_mask = in_top(old_top)
    gain_items = a1 * ~np.take_along_axis(prior_mask, top, 1)
    loss_items = old_truth * ~np.take_along_axis(chosen, old_top, 1)
    membership_gain = ((gain_items @ DISC)-(loss_items @ DISC))/ideal
    early = ((a1[:,:5].astype(float)-old_truth[:,:5])@DISC[:5])/ideal
    def paired(g):
        return dict(users=int(g.sum()), control=float(previous[g].mean()),
            selected=float(nd[g].mean()), selected_minus_control=by_user((nd-previous)[g]),
            per_ranker_minus_control={key:by_user((z-previous)[g]) for key,z in per_head.items()},
            evidence_minus_cutoff=by_user((ev-cutoff_nd)[g]),
            slate_minus_evidence=by_user((graph-ev)[g]),
            slate_minus_control=by_user((graph-previous)[g]),
            rescued=int(((old_hits[g]==0)&(hits[g]>0)).sum()),
            lost=int(((old_hits[g]>0)&(hits[g]==0)).sum()),
            added_correct=int(gain_items[g].sum()), displaced_correct=int(loss_items[g].sum()),
            early_gain=float(early[g].mean()), membership_gain=float(membership_gain[g].mean()),
            reorder_gain=float((nd-previous-membership_gain)[g].mean()))
    comparisons = dict(all=paired(count>0))
    group_report = {}
    groups = segments(hist) + [("truth_1",count==1), ("truth_2_4",(count>=2)&(count<=4)),
                                ("truth_5_plus",count>=5)]
    for name, g in groups:
        if not g.any():
            continue
        comparisons[name] = paired(g)
        group_report[name] = dict(users=int(g.sum()), empty_pool=int((retrieved[g]==0).sum()),
            retrieved_but_missed=int(((retrieved[g]>0)&(hits[g]==0)).sum()),
            zero_ndcg=int((hits[g]==0).sum()), early_hits=int(a1[g,:5].sum()),
            held_no_audience=int(evidence[g,0].sum()),
            held_indirect=int(evidence[g,1].sum()),
            found_indirect=int((no_local[g]&pos[g]).sum()),
            hits_indirect=int((weak[g]*a1[g]).sum()),
            rank6_20_hits=int(a1[g,5:].sum()),
            gain_from_ranks_1_5=float((((a1[g,:5].astype(float)-a0[g,:5])@DISC[:5])/ideal[g]).mean()),
            cutoff_minus_context=by_user((cutoff_nd-challenger)[g]),
            selected_minus_catalog=by_user((nd-ref)[g]))
    # Report the selected ranker on the first 320 columns separately.
    # Both lists use exactly the same scores and eligibility rules.
    prefix = dict(labels=q["labels"][:,:audit_k], truth=count)
    limited = metrics(prefix, score[:,:audit_k])
    detail = dict(k=audit_k, prefix_metrics=limited[2], full_minus_prefix=by_user(nd-limited[0]),
                  note="Fixed-score prefix only. The candidate graph was built at full width.",
                  hits_from_outside_prefix=int(beyond.sum()),
                  top20_hits_in_prefix_absent_from_original_votes=int(promoted.sum()),
                  top20_hits_without_direct_support=int((weak*a1).sum()),
                  users_rescued_vs_catalog=int(((hits0==0)&(hits>0)).sum()),
                  users_lost_vs_catalog=int(((hits0>0)&(hits==0)).sum()),
                  by_group=group_report)
    write_json(a.output/"conversion_report.json", detail)
    write_json(a.output/"paired_ranking.json",comparisons)
    # No identifiers. These rank bands reveal where relevant items stalled
    # and whether promoting new candidates displaced good recommendations.
    bands = []
    for name in ["control","selected"]+[k for k in pred if k not in LEGACY_MODELS]:
        p = old_score if name=="control" else score if name=="selected" else combine(q,pred,{name:1.})
        if name=="control":
            p = p[:,:int(q["prefix"])]
        order = np.argsort(-p, axis=1,kind="stable")
        labels = np.take_along_axis(q["labels"],order,1)
        for low,high in ((1,1),(2,5),(6,10),(11,20),(21,40),(41,100),(101,320),(321,p.shape[1])):
            end = min(high,p.shape[1])
            if low>end:
                continue
            for segment,g in [("all",count>0)]+segments(hist):
                if g.any():
                    sub = labels[g,low-1:end]
                    bands.append(dict(model=name,history=segment,low=low,high=end,
                        users=int(g.sum()), positives=int(sub.sum()),
                        users_with_hit=int((sub.sum(1)>0).sum()), precision=float(sub.mean())))
    pd.DataFrame(bands).to_csv(a.output/"rank_bands.csv",index=False)
    pd.DataFrame(dict(history_size=hist, truth_count=count, candidate_hits=retrieved,
                      original_vote_hits_at_k=q["control_hits"], mixed_hits_at_k=q["mixed_hits"],
                      hidden_no_audience=evidence[:,0], hidden_no_direct_path=evidence[:,1],
                      hidden_one_peer=evidence[:,2], hidden_multiple_peers=evidence[:,3],
                      top20_hits_from_new_candidates=promoted, hits_from_larger_pool=beyond,
                      rank1_5_hits=a1[:,:5].sum(1), indirect_hits=(weak*a1).sum(1),
                      catalog_ndcg=ref, context_ndcg=challenger, cutoff_ndcg=cutoff_nd,
                      selected_ndcg=nd, control_ndcg=previous, evidence_ndcg=ev, slate_ndcg=graph,
                      control_hits=old_hits, evidence_hits=ev_hits, slate_hits=graph_hits,
                      discovery_hits=((top>=int(q["prefix"]))*a1).sum(1),
                      **{key+"_ndcg":value for key,value in per_head.items()
                         if key in ("tree","lambda","cross")},
                      early_gain=early, membership_gain=membership_gain,
                      hits=hits, catalog_hits=hits0,
                      added_hits_vs_control=gain_items.sum(1), displaced_hits_vs_control=loss_items.sum(1),
                      new_slots_vs_catalog=added.sum(1), new_hits_vs_catalog=(a1*added).sum(1),
                      displaced_hits_vs_catalog=(a0*lost).sum(1))
                 ).to_csv(a.output/"validation_users.csv", index=False, float_format="%.7g")
    report = dict(selected=main, v011_style_control=old_summary, paired_ranking=comparisons,
                  candidate_pool=before, rankers=model, support=support, discovery=discovery,
                  equal_budget=read_json(a.output/"outer_summary.json")["retrieval_report"]["same_budget"],
                  retrieval_top20=single, by_visible_history=segs, by_item_popularity=by_pop,
                  context_minus_catalog=by_user(challenger-ref), selected_minus_catalog=by_user(nd-ref),
                  cutoff_minus_context=by_user(cutoff_nd-challenger), conversion=detail,
                  vs_catalog=dict(mean_changed_slots=float(added.sum(1).mean()),new_hits=int((a1*added).sum()),
                                  displaced_hits=int((a0*lost).sum()),gain_from_changed_items=float(change.mean()),
                                  gain_from_reordering=float((nd-ref-change).mean())),
                  historical_reference=dict(R10=.15499608583190524, R21=.15609017280206716,
                                            V010=.1535757868651518, V011=.15748835967435365, R21_public=.16030,
                                            V010_public=.15932, V011_public=.162, public_target=.175,
                                            note="Non-paired context. Public and local scores differ."))
    log("OUTER", main, "candidate recall", round(before["candidate_recall"], 6))
    log("Rebuilt control",old_summary,"Selected minus control",comparisons["all"]["selected_minus_control"])
    log("Selected minus catalog", report["selected_minus_catalog"])
    log("Equal-budget retrieval", report["equal_budget"]["all"])
    if a.validation_seed==106139 and len(hist)==13721 and int(count.sum())==91631:
        report["reference_deltas"] = {label:main["NDCG@20"]-report["historical_reference"][label]
                                      for label in ("R10","R21","V010","V011")}
        log("Historical holdout deltas",report["reference_deltas"])
    try:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(11, 4), tight_layout=True)
        ax, bx = fig.subplots(1, 2)
        xx = np.arange(len(segs))
        for j, field in enumerate(["control", "slate", "ndcg"]):
            ax.bar(xx+(j-1)*.24, [d[field] for d in segs.values()], .24,
                   label=["Control", "Slate", "Selected"][j])
        ax.set_xticks(xx, list(segs))
        ax.set_title("Outer NDCG@20 by visible profile size")
        ax.legend(fontsize=8)
        labels = ["Control","Selected"]
        for label, z in zip(labels,[old_truth, a1]):
            curve = np.cumsum(z*DISC, axis=1) / ideal[:, None]
            bx.plot(np.arange(1,21), curve.mean(0), marker=".", label=label)
        bx.set_title("Cumulative contribution to NDCG@20")
        bx.set_xlabel("Rank")
        bx.legend()
        fig.savefig(a.output/"outer_diagnostics.png", dpi=140)
    except ImportError:
        pass
    return report


def submit(a, x, q, user_names, item_names, preds, recipe):
    score = combine(q, preds, recipe)
    rec = np.take_along_axis(q["ids"], take20(score), 1)
    check_queries(x, q["users"], rec, None)
    if rec.shape != (len(user_names), 20) or rec.min()<0 or rec.max()>=len(item_names):
        raise ValueError("Invalid submission dimensions or item index")
    file = a.output / "submission_v013.csv"
    tmp = file.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["UserID", "item_list"])
        for name, items in zip(user_names, rec):
            writer.writerow([name, " ".join(item_names[items])])
    os.replace(tmp, file)
    log("Submission written", file)
    return dict(filename=file.name, users=len(rec), distinct_items=int(np.unique(rec).size),
                cold_users=int((q["history"]==0).sum()),
                sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def sensitivity(a, q, net, reference):
    """A fixed-model input diagnostic. This cannot measure retraining effects."""
    history = q["history"]
    report = {"reference":"slate",
        "method":"Replace a group by training means or remove directed edges. "
                 "Positive deltas favor the unmodified head. No retuning."}
    full = metrics(q,combine(q,{"slate":reference},{"slate":1.}))[0]
    for group in ("motifs","slim","edges","anchors","conditional","latent"):
        raw = predict_net(net,q,a.device,drop=group)
        nd = metrics(q,combine(q,{"slate":raw},{"slate":1.}))[0]
        report[group] = {name:by_user((full-nd)[g]) for name,g in
                         [("all",history>=0)]+segments(history) if g.any()}
    write_json(a.output/"feature_sensitivity.json",report)
    return report


def complete_stage(a, graph, users, truth, stage, seed, models, recipe, names=None, items=None):
    """Persist reports or submission before releasing the large outer/test matrix.

    A change to a selected checkpoint or recipe invalidates its result.
    Incomplete stages use the ordinary view/row checkpoints.
    """
    is_eval = stage=="outer"
    fit = "dev" if is_eval else "full"
    sig = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode())
    for name in sorted(models):
        file = a.cache / model_file13(fit,name)
        sig.update(file.read_bytes())
    key = dict(run_key=a.key, seed=seed, model=sig.hexdigest(),
               graph=fingerprint(graph), users=hashlib.sha256(users.tobytes()).hexdigest(),
               labels=fingerprint(truth) if is_eval else None)
    bundle = a.cache/(stage+"_results")
    bundle.mkdir(exist_ok=True)
    marker = bundle/"finished.json"
    files = ([stage+"_summary.json","conversion_report.json","paired_ranking.json",
              "validation_users.csv","rank_bands.csv","feature_sensitivity.json",
              "discovery.json","ranker_comparison.csv","validation_candidates.npz"]
             if is_eval else [stage+"_summary.json","submission_v013.csv"])
    manifest = read_json(marker) if marker.is_file() else {}
    if (manifest.get("key")==key and all(leaf in manifest.get("files",{}) for leaf in files)
            and all((bundle/leaf).is_file() and
                    hashlib.sha256((bundle/leaf).read_bytes()).hexdigest()==digest
                    for leaf,digest in manifest["files"].items() if leaf in files or
                    (is_eval and leaf=="outer_diagnostics.png"))):
        log(stage,"restoring verified completed outputs")
        for leaf in files + (["outer_diagnostics.png"] if is_eval and
                             "outer_diagnostics.png" in manifest["files"] else []):
            shutil.copyfile(bundle/leaf,a.output/leaf)
        result = manifest["result"]
    else:
        q = view(a,graph,users,truth,stage,seed)
        pred = scores_for(a,q,models)
        if is_eval:
            result = evaluate(a,q,truth,pred,recipe,graph)
            result["sensitivity"] = sensitivity(a,q,models["slate"],pred["slate"])
            if (a.output/"outer_diagnostics.png").is_file():
                files.append("outer_diagnostics.png")
        else:
            result = submit(a,graph,q,names,items,pred,recipe)
        del q, pred
        clear()
        digests = {}
        for leaf in files:
            src = a.output/leaf
            tmp = bundle/(leaf+".part")
            shutil.copyfile(src,tmp)
            os.replace(tmp,bundle/leaf)
            digests[leaf] = hashlib.sha256((bundle/leaf).read_bytes()).hexdigest()
        write_json(marker,dict(key=key,files=digests,result=result))
    if not a.keep_features:
        for leaf in ("features.npy","view.npz"):
            (a.cache/stage/leaf).unlink(missing_ok=True)
    return result


def pipeline(a, report, x, names, items, target):
    dev, truth = outer_split(x, a.validation_seed)
    eligible = target[np.diff(truth.indptr)[target] > 0]
    if not len(eligible):
        raise ValueError("No eligible target users on this split")
    report["protocol"] = dict(validation_seed=a.validation_seed, train_edges=dev.nnz,
        held_edges=truth.nnz, masked_targets=len(eligible), outer_train=fingerprint(dev),
        outer_truth=fingerprint(truth), mask="Global 20% of sorted binary CSR entries without replacement",
        scoring="Mean over every target with >=1 held edge. Full truth IDCG including missed positives.",
        candidate_recall="Micro over all held interactions of those targets before ranking",
        selection="Independent inner target block. OOF training sees none of its masked positives.",
        monitor="Inner selection only. Batch loss is ranker loss. Outer metrics are in v013_metrics.json.",
        submission="Locked model sizes and blend. New cross-fitted rows and retrieval on all supplied data.")
    if a.validation_seed==106139 and x.shape==(20000,34908) and x.nnz==504512:
        if len(eligible)!=13721 or truth[eligible].nnz!=91631:
            raise ValueError("Unexpected historical split counts. Check data and ID mapping.")
    # Reserve the selection block BEFORE making any ranker rows.
    pool = target[np.diff(dev.indptr)[target] >= 2]
    n = min(a.tune_users, max(1, len(pool)//4))
    tune_ids = np.random.default_rng(a.seed+5).choice(pool, n, replace=False)
    tr, labels = selection_mask(dev, tune_ids, a.seed+6)
    users = tune_ids[np.diff(labels.indptr)[tune_ids] > 0]
    if len(users)==0:
        raise ValueError("No inner positives")
    allowed = np.ones(x.shape[0], bool)
    allowed[tune_ids] = False
    report["protocol"]["nested_fit"] = (
        "Two user blocks per pass. Each eligible edge is a ranker target in at most one pass. "
        "Mask 20% per query in the current block. Inside that visible graph, hide 20% of the "
        "edges of a random half of users for catalog learning. The training loss excludes "
        "isolated catalog queries and unseen items. Full-truth evaluation excludes neither.")
    report["protocol"]["selection_users"] = len(users)
    report["protocol"]["selection_train"] = fingerprint(tr)
    if a.validation_seed == 106139 and x.shape == (20000,34908) and x.nnz==504512:
        if fingerprint(truth) != "be42876334936108ba903dbc86a9260fd329d6e8b6c452fa9926b5b077f634ea":
            raise ValueError("Historical mask mismatch; verify the competition input.")
    log("Outer edges", dev.nnz, "/", truth.nnz, "targets", len(eligible),
        "inner selection users", len(users))
    tune = view(a, tr, users, labels, "tune", a.seed+350)
    a.tune_cov = coverage(tune)
    log("Inner retrieval", read_json(a.output/"tune_summary.json")["retrieval_report"]["same_budget"]["all"])
    models, settings = fitted_stage(a, tr, allowed, "dev", a.seed+120, tune=tune)
    predictions = vars(a).pop("restored_predictions",None)
    if predictions is None:
        predictions = scores_for(a,tune,models)
    selection = choose(a,tune,predictions,settings)
    del predictions
    report["ranker_check"] = dict(chosen_epochs=settings,
                                  auxiliary_active_in_selected_cutoff=settings["cutoff"]>1,
                                  uses_new_models=selection["uses_new_models"],
                                  note="Controls use the base prefix. Challengers also see the extra graph picks.")
    report["selection"] = selection
    recipe = selection["recipe"]
    log("Locked weights", recipe, "fixed training lengths", settings)
    del tune
    clear()
    write_json(a.output/"v013_metrics.json", report)
    if a.mode in ("both", "validate"):
        report["validation"] = complete_stage(a,dev,eligible,truth,"outer",a.seed+360,models,recipe)
        report["inner_history"] = a.history
        report["last_completed"] = "outer_validation"
        write_json(a.output/"v013_metrics.json", report)
        # A forced stop during the later refit still leaves a usable review ZIP.
        if a.mode=="both":
            package(a)
    del models, dev, truth, tr, labels
    clear()
    if a.mode in ("both", "submit"):
        log("Submission refit with frozen recipe")
        models, fixed = fitted_stage(a, x, np.ones(x.shape[0], bool), "full",
                                     a.seed+400, fixed=settings)
        clear()
        report["submission"] = complete_stage(a,x,target,None,"test",a.seed+650,models,recipe,names,items)
        report["full_fit"] = fixed
        report["last_completed"] = "submission"


def package(a):
    dest = a.output/"V013_FULL_REVIEW.zip"
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.write(ROOT, "source/version_013.py")
        for file in sorted(a.output.rglob("*")):
            if (file.is_file() and (file.suffix in {".json",".csv",".png",".txt"}
                    or file.name=="validation_candidates.npz")
                    and not file.name.startswith("submission_") and a.cache not in file.parents):
                z.write(file, "outputs/"+str(file.relative_to(a.output)))
    os.replace(temp, dest)
    log("Review ZIP", dest)


def main():
    a = choose_args()
    start = time.monotonic()
    if not a.no_tree:
        try:
            import lightgbm
        except ImportError:
            a.no_tree = True
            log("LightGBM unavailable, using the catalog and five neural rankers")
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    x, names, items, target = read_data(a.data)
    versions = dict(torch=str(torch.__version__), scipy=scipy.__version__,
                    numpy=np.__version__, pandas=pd.__version__,
                    lightgbm=None if a.no_tree else lightgbm.__version__)
    config = dict(version=VERSION, patch=PATCH, source=hashlib.sha256(ROOT.read_bytes()).hexdigest(),
                  shape=x.shape, data=fingerprint(x), targets=hashlib.sha256(target.tobytes()).hexdigest(),
                  catalog=hashlib.sha256(json.dumps([names.tolist(),items.tolist()]).encode()).hexdigest(),
                  features=FEATURES, packages=versions,
                  args={k:v for k,v in args.items() if k not in
                        {"data","output","checkpoint_dir","no_resume","mode","keep_features","stream_features"}})
    a.key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
    a.cache = a.checkpoint_dir/a.key
    if a.no_resume:
        a.cache = a.checkpoint_dir/(a.key+"_"+str(time.time_ns()))
    a.cache.mkdir(parents=True, exist_ok=True)
    write_json(a.cache/"identity.json", config)
    log("Independent run", a.key, "device", a.device, "checkpoints", a.cache)
    log(PATCH, "| ALS and EASE on CPU | catalog scoring and neural ranker on", a.device)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        log("GPU", torch.cuda.get_device_name(), "PyTorch", str(torch.__version__),
            "CUDA", torch.version.cuda)
    log(x.shape, "interactions", x.nnz, "targets", len(target))
    if a.quick:
        log("Reduced settings: diagnostic only. Dense Gram matrix size is unchanged.")
    report = dict(version=VERSION, patch=PATCH, status="running", run_key=a.key, args=args,
                  solver_device="cpu", gpu=torch.cuda.get_device_name() if a.device=="cuda" else None,
                  cuda_build=torch.version.cuda,
                  users=x.shape[0], items=x.shape[1], interactions=x.nnz, targets=len(target),
                  checkpoints=str(a.cache), config=config,
                  retrieval=dict(channels=CHANNELS, weights=WEIGHTS, pool_size=a.pool_size,
                                 discovery_heads=LATENT_HEADS,extra=a.discovery,
                                 hard_examples=160, tail_examples=192, correct_sample_odds=True,
                                 fusion="Full catalog, preserve top 20 learned, then .71 learned and .29 fixed",
                                 support_tokens_per_side=SLOTS),
                  audit=dict(original_votes=list(CHANNELS[:CLASSIC]),
                             plus_filters=list(CHANNELS[CLASSIC:CLASSIC+3]),
                             plus_interests=list(CHANNELS[CLASSIC+3:]),
                             fixed="All 15 signals with fixed weights. Catalog is learned. Mixed combines both.",
                             context="CE, swap and calibration losses",
                             cutoff="Same inputs, plus guarded SL@20-style auxiliary after epoch 1",
                             evidence="Cutoff loss, motifs, sparse item fit, anchors, conditional and latent scores",
                             cross="Low-rank feature interactions with a smooth discounted top-20 loss",
                             lambda_rank="Grouped LightGBM residuals on frozen catalog logits when available",
                             slate="Same features plus three directed links per candidate and list context",
                             layout=dict(control=CONTROL_D,point=POINT_D,stored=D),
                             transfer="Inner cohort only. Paired SE guard, fold stability and prefix fallback."),
                  free_disk_GiB=round(shutil.disk_usage(a.cache).free/2**30, 1))
    log("Free checkpoint storage (GiB)",report["free_disk_GiB"])
    if report["free_disk_GiB"]<14 and not a.quick:
        log("Disk space may be tight for a fresh run. This version never deletes older checkpoints.")
    log("Control columns",CONTROL_D,"evidence columns",POINT_D,"including graph",D)
    log("Outer target for comparison: V011 historical NDCG@20 = 0.15748836")
    if len(FEATURES) != len(set(FEATURES)) or len(WEIGHTS) != len(CHANNELS):
        raise ValueError("Duplicate feature or inconsistent channel layout")
    a.batches, a.history = 0, []
    try:
        from recsys_live_monitor import LiveMonitor
    except ImportError:
        LiveMonitor = LocalMonitor
    a.monitor = LiveMonitor(output_dir=a.output, version=VERSION,
                            run_id=os.environ.get("RECSYS_RUN_ID") or a.output.parent.name,
                            refresh_seconds=20, patience=None, min_delta=0.)
    old_threads = torch.get_num_threads()
    old_precision = torch.get_float32_matmul_precision()
    try:
        seed_all(a.seed)
        torch.set_num_threads(a.threads)
        torch.set_float32_matmul_precision("highest")
        with threadpool_limits(limits=a.threads):
            pipeline(a, report, x, names, items, target)
        report["status"] = "complete"
        if "validation" in report:
            v = report["validation"]
            log("Final outer NDCG@20",round(v["selected"]["NDCG@20"],7),
                "rebuilt control",round(v["v011_style_control"]["NDCG@20"],7),
                "paired delta",round(v["paired_ranking"]["all"]["selected_minus_control"]["gain"],7))
        log("New models used:",report["selection"]["uses_new_models"])
    except BaseException as exc:
        report.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        torch.set_num_threads(old_threads)
        torch.set_float32_matmul_precision(old_precision)
        try:
            a.monitor.finalize()
        except Exception as exc:
            report["monitor_warning"] = str(exc)
            log("Could not finalize dashboard:", exc)
        if a.device=="cuda":
            report["peak_allocated_gpu_MiB"] = round(torch.cuda.max_memory_allocated()/2**20, 1)
        report["free_after_GiB"] = round(shutil.disk_usage(a.cache).free/2**30, 1)
        report["inner_history"] = a.history
        report["elapsed_seconds"] = round(time.monotonic()-start, 2)
        report["checkpoint_files"] = [
            dict(path=str(p.relative_to(a.cache)), bytes=p.stat().st_size)
            for p in sorted(a.cache.rglob("*")) if p.is_file() and not p.name.endswith(".part")]
        write_json(a.output/"v013_metrics.json", report)
        (a.output/"REVIEW.txt").write_text(
            "V013 review. Start with v013_metrics.json -> validation -> selected.\n"
            "The previous V011 historical split score was 0.15748836. Use reference_deltas.V011\n"
            "only on that split. The paired control is rebuilt entirely inside this run.\n"
            "The live monitor is for inner selection. It is not the outer or Kaggle score.\n"
            "Check selection.uses_new_models and recipe.alpha_by_history. Zero means control only.\n"
            "paired_ranking.json compares the same users and labels. The control uses the base prefix.\n"
            "discovery.json isolates extra slots with fixed scores. ranker_comparison.csv compares heads.\n"
            "selection.stability is an inner-fold check with shared early stopping and reference.\n"
            "Always use validation.selected for the local result. The V011 public score was about 0.162.\n"
            "Rank bands, the per-user CSV, and the 6-20 group quantify hit gains and losses.\n"
            "feature_sensitivity.json masks inputs after fitting. No models are selected on these results.\n"
            "Read equal_budget for retrieval and vs_catalog for the first-stage comparison.\n"
            "Compare original_votes, plus_filters, plus_interests, fixed (all), catalog and mixed.\n"
            "support.direct is the union of one_peer and several_peers. indirect excludes unseen items\n"
            "with zero audience. Support counts include all hidden items, even outside the pool.\n"
            "Votes measure candidate coverage. They do not isolate the effect on final NDCG.\n"
            "Check cutoff_minus_context and conversion_report.json for zero scores, early hits,\n"
            "changes by group and the fixed-score prefix check after full-width inference.\n"
            "Large feature matrices are temporary by default. Learned models are retained.\n"
            "Intervals describe paired user variation on one repeatedly inspected split.\n"
            "validation_candidates.npz contains only validation scores and labels, with no IDs.\n"
            "For row i of validation_users.csv use offsets[i]:offsets[i+1]. Columns of z_scores follow\n"
            "model_names. position is a zero-based shortlist index. Scores below -1e5 are excluded.\n"
            "For individual z_scores use log1p(pop) on cold rows, then exclude position >= prefix\n"
            "for catalog, context, cutoff and tree. selected and control are final scores.\n"
            "Keep the top 20 of each head and control, plus the selected top 40, with duplicates removed.\n"
            "A new blend can draw items outside that union. Use for diagnostics only.\n"
            "No raw input CSVs, submission, test predictions or model weights are included.\n"
            "To resume, preserve the checkpoint directory and rerun with the same model settings.\n"
            "Changing only the mode from validate to both reuses development checkpoints.\n"
            "A new Kaggle session needs the saved checkpoint directory restored first.\n"
            "For feedback, send this ZIP plus the public score if you decide to submit.\n",
            encoding="utf-8")
        package(a)


if __name__ == "__main__":
    main()
