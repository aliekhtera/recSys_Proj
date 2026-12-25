"""V011 | Interest-conditioned graph paths and two-sided collaborative filtering.

Revision: graph_interests_2. A full replacement, compatible with the original
notebook runner. Checkpoints are keyed by this file, input data and settings.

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
* Two supervised neural heads share the inputs and initialization. One adds
  a top-20 loss after warm-up. Inner validation decides whether to use it.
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

VERSION = "V011"
PATCH = "graph_interests_2"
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
D = len(FEATURES)
P = len(BASE_COLS)
T = P + len(PATH_COLS)


def log(*args):
    print("[V011]", *args, flush=True)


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
    p = argparse.ArgumentParser(description="V011 full-catalog retrieval")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-seed", type=int, default=106139)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoint-dir", type=Path,
                   default=Path("/kaggle/working/recsys_checkpoints/v011"))
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--passes", type=int, default=2, choices=[1,2,3])
    p.add_argument("--keep-features", action="store_true",
                   help="Keep large regenerable training matrices after saving the fitted models.")
    p.add_argument("--pool-size", type=int, default=448)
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
    p.add_argument("--quick", action="store_true", help="Reduced diagnostic run. Full EASE memory still needed.")
    a = p.parse_args()
    if min(a.threads, a.epochs, a.patience, a.infer_batch, a.als_steps, a.tune_users,
           a.router_epochs, a.em_steps, a.spectral_rank) < 1 or a.topics < 4 or a.pool_size < 20:
        p.error("Need positive counts, >=4 topics and >=20 candidates")
    if a.quick:
        a.passes, a.pool_size, a.epochs, a.als_steps = 1, min(a.pool_size, 96), 3, 2
        a.topics, a.em_steps, a.router_epochs = 32, 4, 2
        a.spectral_rank = min(48,a.spectral_rank)
        a.tune_users = min(300, a.tune_users)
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


def retrieve(x, users, y, a, folder, seed, stage):
    # y is withheld from both levels of fitting and from shortlist generation.
    clear()
    model, report = train_router(x, a, folder, seed)
    clear()
    bank = CatalogBank(x, users, a, folder/"visible", seed+77)
    data, ref, learned, contrasts = candidate_rows(bank, model, a, folder, stage)
    report = dict(catalog=report, visible_mixture=bank.trace, interest_graph=bank.interest_info)
    check_queries(x, users, data["ids"], y)
    if y is not None:
        labels = edge_labels(y, users, data["ids"])
        data.update(labels=labels, truth=np.diff(y.indptr)[users],
                    visible_truth=np.asarray(y[users] @ bank.active.astype(np.int32)).ravel().astype(np.int32))
        report["same_budget"] = retrieval_summary(y, users, labels, ref, learned,
                                                       data["history"], contrasts)
        if stage in ("outer", "tune"):
            audit_k = min(320, labels.shape[1])
            old = contrasts[:,0,:audit_k]
            data["control_ids"] = old.copy()
            data["control_hits"] = edge_labels(y, users, old).sum(1).astype(np.int32)
            data["mixed_hits"] = labels[:,:audit_k].sum(1).astype(np.int32)
        report["no_direct_hit_count"] = int(((data["features"][...,BASE_COLS.index("direct")]==0)
                                              & (labels>0)).sum())
    return data, report


@torch.no_grad()
def candidate_rows(bank, net, a, folder, stage):
    users, dev, x, xt = bank.users, bank.dev, bank.x, bank.xt
    k = min(a.pool_size, int(bank.limits.min()))
    if k < 20:
        raise ValueError("Fewer than 20 eligible items")
    n = len(users)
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
    ref, learned = np.empty_like(ids), np.empty_like(ids)
    contrasts = np.empty((n,3,min(k,320)),np.int32)
    heads_out = np.empty((n,len(CHANNELS),20),np.int32)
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
        depth = min(k*2, int(bank.limits[st:en].min()))
        fixed, heads, alt = bank.baseline(channels, mask, depth, audit=True)
        for j, z in enumerate(alt):
            contrasts[st:en,j] = z.topk(min(k,320),1).indices.cpu().numpy()
        del alt, z
        v, order = scores.topk(depth,1)
        if not torch.isfinite(v).all():
            raise ArithmeticError("Nonfinite learned retrieval scores")
        heads_out[st:en] = torch.stack([l[:,:20] for l in heads],1).cpu().numpy()
        ref[st:en] = fixed.topk(k,1).indices.cpu().numpy()
        learned[st:en] = order[:,:k].cpu().numpy()
        # No mandatory quotas for weak channels. Preserve the learned head,
        # then hedge with the independent retrieval scores. No target labels.
        rank = torch.full_like(scores, float(depth+1))
        rank_values = torch.arange(1.,depth+1.,device=dev).expand(b,-1)
        rank.scatter_(1,order,rank_values)
        priority = .71*40./(39.+rank) + .29*fixed/sum(WEIGHTS)
        priority.scatter_(1, order[:,:20], 20.-rank_values[:,:20]*.01)
        c = priority.topk(k,1).indices
        ids[st:en] = c.cpu().numpy()
        logit = scores.gather(1,c)
        unrounded[st:en] = logit.cpu().numpy()
        scale = v[:,:min(100,depth)].std(1,keepdim=True).clamp_min(.1)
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
        feats[st:en,:,P:] = a0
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
    return dict(features=feats,logits=unrounded,ids=ids,users=users,history=bank.history[users],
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
            out.append({k:q[k] for k in ("features","labels","truth")})
            del q
            if a.quick:
                break
    if not out:
        raise ValueError("No masked training rows")
    return out


def take20(score):
    idx = np.argpartition(-score, 19, axis=1)[:, :20]
    vals = np.take_along_axis(score, idx, axis=1)
    return np.take_along_axis(idx, np.argsort(-vals, axis=1, kind="stable"), axis=1)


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


class LinkRank(nn.Module):
    """Learn a correction to the catalog log odds, conditional on the profile.

    A gate lets two experts specialize according to history length, community
    entropy and other user statistics. Both learn from the same labels.
    """
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(TOKEN,16),nn.SiLU(),nn.Linear(16,10),nn.SiLU())
            for _ in range(2)])
        self.profile = [FEATURES.index(k) for k in
                        ("log_hist","user_entropy","profile_mean","profile_sd","within_user_mass","als_user")]
        self.gate = nn.Sequential(nn.Linear(len(self.profile),16), nn.SiLU(),
                                  nn.Linear(16,2), nn.Softmax(dim=-1))
        self.experts = nn.ModuleList([])
        for _ in range(2):
            expert = nn.Sequential(nn.Linear(T+40,96), nn.SiLU(),nn.Dropout(.12),
                                   nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
            nn.init.zeros_(expert[-1].bias)
            nn.init.normal_(expert[-1].weight,std=.005)
            self.experts.append(expert)

    def forward(self, f):
        x = ((f-self.mu)/self.sd).clamp(-7,7)
        gate = self.gate(x[:,0,self.profile])
        parts = [x[...,:T]]
        tokens = x[...,T:].reshape(*x.shape[:2],2,SLOTS,TOKEN)
        present = f[...,T:].reshape(*f.shape[:2],2,SLOTS,TOKEN)[...,0]>0
        for j, encoder in enumerate(self.encoders):
            mask = present[:,:,j,:,None]
            e = encoder(tokens[:,:,j])*mask
            parts += [e.sum(-2)/mask.sum(-2).clamp_min(1),e.amax(-2)]
        inp = torch.cat(parts,-1)
        delta = torch.cat([expert(inp) for expert in self.experts],2)
        return f[:,:,0]+(gate[:,None,:]*delta).sum(-1)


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


@torch.no_grad()
def predict_net(net, q, dev):
    net.eval()
    parts = []
    for lo in range(0, len(q["features"]), 96):
        x = torch.from_numpy(np.array(q["features"][lo:lo+96], copy=True)).to(dev, torch.float32)
        parts.append(net(x).cpu().numpy())
    pred = np.concatenate(parts)
    if not np.isfinite(pred).all():
        raise ArithmeticError("Invalid neural ranker scores")
    return pred


def monitor_score(a, q, scores, name, epoch, checkpoint, loss=None, lr=None):
    _, _, result = metrics(q, scores)
    cand = a.tune_cov["candidate_recall"]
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


def fit_net(a, views, tune, stage, stats, seed, fixed=None, name="context"):
    # Paired runs have the same initialization and batch order. Only the
    # auxiliary objective changes, starting at epoch two.
    stem = stage+"_"+name
    last, best = a.cache/(stem+"_last.pt"), a.cache/(stem+"_best.pt")
    seed_all(seed)
    net = LinkRank(*stats).to(a.device)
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
            f = torch.from_numpy(q["features"][ids]).to(a.device, torch.float32)
            y = torch.from_numpy(q["labels"][ids]).to(a.device, torch.float32)
            ideal = torch.as_tensor(IDCG[np.minimum(20, q["truth"][ids])],
                                    dtype=torch.float32, device=a.device)
            opt.zero_grad(set_to_none=True)
            s = net(f)
            loss = rank_loss(s, y, ideal)
            if name == "cutoff" and ep > 1:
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
        x = a[lo:lo+512].astype(np.float32).reshape(-1, D)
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
        X = np.empty((count, D), np.float32)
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
                X[lo:hi] = q["features"][j, idx]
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
        data = lgb.Dataset(X, label=Y, weight=W, feature_name=FEATURES, params=params)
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
    pd.DataFrame(dict(feature=FEATURES, gain=gain)).sort_values(
        "gain", ascending=False).to_csv(a.output/(stage+"_tree_importance.csv"), index=False)
    return model, read_json(info)["rounds"]


def train(a, views, tune, stage, fixed=None):
    settings, models = {}, {}
    stats = model_input(views)
    for name in ("context","cutoff"):
        models[name], settings[name] = fit_net(
            a, views, tune, stage, stats, a.seed+700,
            None if fixed is None else fixed[name], name=name)
    if not a.no_tree:
        models["tree"], settings["tree"] = fit_tree(
            a, views, tune, stage, a.seed+960, None if fixed is None else fixed["tree"])
    return models, settings


def fitted_stage(a, x, allowed, stage, seed, tune=None, fixed=None):
    """A fit marker is committed before releasing bulky training matrices.

    The marker, trained weights and the view summaries suffice for exact
    reuse. Incomplete stages retain their per-view and per-epoch checkpoints.
    """
    marker = a.cache/(stage+"_fitted.json")
    names = ("context","cutoff")
    needed = [a.cache/f"{stage}_{name}_best.pt" for name in names]
    if not a.no_tree:
        needed.extend([a.cache/(stage+"_tree.txt"), a.cache/(stage+"_tree.json")])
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
            net = LinkRank(torch.zeros(D),torch.ones(D))
            net.load_state_dict(state["net"])
            models[name] = net.to(a.device).eval()
        if not a.no_tree:
            models["tree"], rounds = fit_tree(a, [], None, stage, a.seed+960, settings["tree"])
            if rounds != settings["tree"]:
                raise ValueError("Mismatched tree checkpoint")
        for file in sorted(a.cache.glob(stage+"_pass*_fold*/summary.json")):
            write_json(a.output/(file.parent.name+"_summary.json"), read_json(file))
        if tune is not None:
            for name, scores in scores_for(a,tune,models).items():
                if name != "catalog":
                    suffix = "_tree.txt" if name=="tree" else f"_{name}_best.pt"
                    monitor_score(a,tune,scores,name,settings[name],stage+suffix)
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
        raw[name] = (tree_predict(model,q,a.threads) if name=="tree"
                     else predict_net(model,q,a.device))
    out = {}
    for key, pred in raw.items():
        cut = min(80,pred.shape[1])
        head = np.partition(pred,-cut,axis=1)[:,-cut:]
        z = (pred-head.mean(1,keepdims=True))/head.std(1,keepdims=True).clip(.08)
        if not np.isfinite(z).all():
            raise ArithmeticError("Invalid predictions from "+key)
        out[key] = z
    return out


def combine(q, preds, recipe):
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


def choose(a, q, preds, settings):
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
    write_json(a.cache/"selection.json",selection)
    write_json(a.output/"selection.json",selection)
    monitor_score(a,q,selected,"locked_blend",1,"selection.json")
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


def evaluate(a, q, truth, pred, recipe, visible):
    score = combine(q, pred, recipe)
    control = combine(q, pred, {"catalog": 1.})
    path = combine(q, pred, {"context": 1.})
    nd, hits, main = metrics(q, score)
    ref, hits0, _ = metrics(q, control)
    challenger = metrics(q, path)[0]
    cutoff_nd = metrics(q, combine(q, pred, {"cutoff": 1.}))[0]
    before = coverage(q)
    model = {k: metrics(q, combine(q, pred, {k: 1.}))[2] for k in pred}
    model["fixed_within_shortlist"] = metrics(q, q["features"][:, :, BASE_COLS.index("rrf")].astype(np.float32))[2]
    # Score true first-stage top 20 directly, independently of pool membership.
    single = {}
    for i, name in enumerate(CHANNELS):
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
    group_report = {}
    groups = segments(hist) + [("truth_1",count==1), ("truth_2_4",(count>=2)&(count<=4)),
                                ("truth_5_plus",count>=5)]
    for name, g in groups:
        if not g.any():
            continue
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
                  hits_from_outside_prefix=int(beyond.sum()),
                  top20_hits_in_prefix_absent_from_original_votes=int(promoted.sum()),
                  top20_hits_without_direct_support=int((weak*a1).sum()),
                  users_rescued_vs_catalog=int(((hits0==0)&(hits>0)).sum()),
                  users_lost_vs_catalog=int(((hits0>0)&(hits==0)).sum()),
                  by_group=group_report)
    write_json(a.output/"conversion_report.json", detail)
    pd.DataFrame(dict(history_size=hist, truth_count=count, candidate_hits=retrieved,
                      original_vote_hits_at_k=q["control_hits"], mixed_hits_at_k=q["mixed_hits"],
                      hidden_no_audience=evidence[:,0], hidden_no_direct_path=evidence[:,1],
                      hidden_one_peer=evidence[:,2], hidden_multiple_peers=evidence[:,3],
                      top20_hits_from_new_candidates=promoted, hits_from_larger_pool=beyond,
                      rank1_5_hits=a1[:,:5].sum(1), indirect_hits=(weak*a1).sum(1),
                      catalog_ndcg=ref, context_ndcg=challenger, cutoff_ndcg=cutoff_nd,
                      selected_ndcg=nd,
                      hits=hits, catalog_hits=hits0, new_slots=added.sum(1),
                      new_hits=(a1*added).sum(1), displaced_hits=(a0*lost).sum(1))
                 ).to_csv(a.output/"validation_users.csv", index=False, float_format="%.7g")
    report = dict(selected=main, candidate_pool=before, rankers=model, support=support,
                  equal_budget=read_json(a.output/"outer_summary.json")["retrieval_report"]["same_budget"],
                  retrieval_top20=single, by_visible_history=segs, by_item_popularity=by_pop,
                  context_minus_catalog=by_user(challenger-ref), selected_minus_catalog=by_user(nd-ref),
                  cutoff_minus_context=by_user(cutoff_nd-challenger), conversion=detail,
                  mean_changed_slots=float(added.sum(1).mean()), new_hits=int((a1*added).sum()),
                  displaced_hits=int((a0*lost).sum()), gain_from_changed_items=float(change.mean()),
                  gain_from_reordering=float((nd-ref-change).mean()),
                  historical_reference=dict(R10=.15499608583190524, R21=.15609017280206716,
                                            V010=.1535757868651518, R21_public=.16030,
                                            V010_public=.15932, public_target=.175,
                                            note="Non-paired context. Public and local scores differ."))
    log("OUTER", main, "candidate recall", round(before["candidate_recall"], 6))
    log("Selected minus catalog", report["selected_minus_catalog"])
    log("Equal-budget retrieval", report["equal_budget"]["all"])
    if a.validation_seed==106139 and len(hist)==13721 and int(count.sum())==91631:
        report["reference_deltas"] = {label:main["NDCG@20"]-report["historical_reference"][label]
                                      for label in ("R10","R21","V010")}
        log("Historical holdout deltas",report["reference_deltas"])
    try:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(11, 4), tight_layout=True)
        ax, bx = fig.subplots(1, 2)
        xx = np.arange(len(segs))
        for j, field in enumerate(["catalog", "context", "ndcg"]):
            ax.bar(xx+(j-1)*.24, [d[field] for d in segs.values()], .24,
                   label=["Catalog", "Context", "Selected"][j])
        ax.set_xticks(xx, list(segs))
        ax.set_title("Outer NDCG@20 by visible profile size")
        ax.legend(fontsize=8)
        labels = ["Catalog","Selected"]
        for label, z in zip(labels,[a0, a1]):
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
    file = a.output / "submission_v011.csv"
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
        monitor="Inner selection only. Batch loss is ranker loss. Outer metrics are in v011_metrics.json.",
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
    selection = choose(a, tune, scores_for(a, tune, models), settings)
    report["ranker_check"] = dict(chosen_epochs=settings,
                                  auxiliary_active_in_selected_cutoff=settings["cutoff"]>1,
                                  note="Context and cutoff have independently selected epochs.")
    report["selection"] = selection
    recipe = selection["recipe"]
    log("Locked weights", recipe, "fixed training lengths", settings)
    del tune
    clear()
    write_json(a.output/"v011_metrics.json", report)
    if a.mode in ("both", "validate"):
        v = view(a, dev, eligible, truth, "outer", a.seed+360)
        report["validation"] = evaluate(a, v, truth, scores_for(a, v, models), recipe, dev)
        write_json(a.output/"v011_metrics.json", report)
        del v
    del models, dev, truth, tr, labels
    clear()
    if a.mode in ("both", "submit"):
        log("Submission refit with frozen recipe")
        models, fixed = fitted_stage(a, x, np.ones(x.shape[0], bool), "full",
                                     a.seed+400, fixed=settings)
        clear()
        q = view(a, x, target, None, "test", a.seed+650)
        report["submission"] = submit(a, x, q, names, items, scores_for(a, q, models), recipe)
        report["full_fit"] = fixed


def package(a):
    dest = a.output/"V011_FULL_REVIEW.zip"
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.write(ROOT, "source/version_011.py")
        for file in sorted(a.output.rglob("*")):
            if (file.is_file() and file.suffix in {".json",".csv",".png",".txt"}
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
            log("LightGBM unavailable, using the catalog and two neural rankers")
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
                        {"data","output","checkpoint_dir","no_resume","mode","keep_features"}})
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
                                 hard_examples=160, tail_examples=192, correct_sample_odds=True,
                                 fusion="Full catalog, preserve top 20 learned, then .71 learned and .29 fixed",
                                 support_tokens_per_side=SLOTS),
                  audit=dict(original_votes=list(CHANNELS[:CLASSIC]),
                             plus_filters=list(CHANNELS[CLASSIC:CLASSIC+3]),
                             plus_interests=list(CHANNELS[CLASSIC+3:]),
                             fixed="All 15 signals with fixed weights. Catalog is learned. Mixed combines both.",
                             context="CE, swap and calibration losses",
                             cutoff="Same inputs, plus guarded SL@20-style auxiliary after epoch 1",
                             transfer="Only the inner cohort chooses settings, with a paired one-SE blend rule."),
                  free_disk_GiB=round(shutil.disk_usage(a.cache).free/2**30, 1))
    log("Free checkpoint storage (GiB)",report["free_disk_GiB"])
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
        write_json(a.output/"v011_metrics.json", report)
        (a.output/"REVIEW.txt").write_text(
            "V011 review. Start with v011_metrics.json -> validation -> selected.\n"
            "The live monitor is for inner selection. It is not the outer or Kaggle score.\n"
            "Compare equal_budget for retrieval, then selected_minus_catalog on the same candidates.\n"
            "Compare original_votes, plus_filters, plus_interests, fixed (all), catalog and mixed.\n"
            "support.direct is the union of one_peer and several_peers. indirect excludes unseen items\n"
            "with zero audience. Support counts include all hidden items, even outside the pool.\n"
            "Votes measure candidate coverage. They do not isolate the effect on final NDCG.\n"
            "Check cutoff_minus_context and conversion_report.json for zero scores, early hits,\n"
            "changes by group and whether candidates beyond position 320 earned top-20 hits.\n"
            "Training feature matrices are temporary by default. Learned models are retained.\n"
            "Intervals describe paired user variation on one repeatedly inspected split.\n"
            "validation_users.csv has no original IDs. No raw data, predictions or weights in this ZIP.\n"
            "To resume, preserve the checkpoint directory and rerun with the same model settings.\n"
            "Changing only the mode from validate to both reuses development checkpoints.\n"
            "A new Kaggle session needs the saved checkpoint directory restored first.\n"
            "For feedback, send this ZIP plus the public score if you decide to submit.\n",
            encoding="utf-8")
        package(a)


if __name__ == "__main__":
    main()
