"""V010 | Predict missing links from their two-sided local neighborhoods.

One independent Kaggle script. No weights, results or source from previous versions.
Patch 1 runs the ALS, quadratic kernel and EASE linear solves on CPU. The graph,
candidate scoring and neural rankers still use the requested device.
Use --mode both; the default outer split matches R10 and V009. The outer score is
reported once after selection. Submission is a separate fit on the supplied data.
--mode submit skips outer scoring. --mode validate stops before submission.
Resume a trusted local run with the same source, seed, model settings and data.

The graph is binary. A missing edge is unobserved, not a recorded dislike.
For (u,i), a path u-h-v-i connects a history item h to a consumer v of i.
We encode both ends separately and count how paths share their middle edges.
A wide user with ten matches need not mean ten independent recommendations.
There is no geography, time, original ID order or external data in the features.

Original implementation. Reading and inspiration, not claims of exact replication:
  Steck (2019) EASE https://arxiv.org/abs/1905.03375
  Polato & Aiolli, kernel methods https://arxiv.org/abs/1612.05729
  Hu, Koren & Volinsky (2008), implicit ALS, doi:10.1109/ICDM.2008.22
  He et al. (2020) LightGCN https://arxiv.org/abs/2002.02126
  Zhang & Chen (2020) IGMC https://arxiv.org/abs/1904.12058
  Neighborhood link prediction https://arxiv.org/abs/2203.15789
  Zaheer et al. (2017) Deep Sets https://arxiv.org/abs/1703.06114
  Lee et al. (2026) https://proceedings.mlr.press/v306/lee26w.html
  Ke et al. (2017) LightGBM, used only as a supervised second-stage model.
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

VERSION = "V010"
PATCH = "cpu_solvers_1"
ROOT = Path(__file__).resolve()
CHANNELS = ("ease", "quadratic", "walk", "sharp", "broad", "ials",
            "graph_early", "graph_late")
WEIGHTS = (1.2, 1.0, .9, 1., .7, 1.1, .85, 1.15)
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
BASE_COLS = [f"{c}_{s}" for c in CHANNELS
             for s in ("relative", "z", "rank", "gap", "top20")]
BASE_COLS += ["votes20", "votes80", "rrf", "max_rank_score", "dispersion",
              "user_degree", "item_degree", "profile_logpop", "profile_spread",
              "relative_pop", "item_audience", "audience_spread", "relative_activity",
              "als_user_norm", "als_item_norm", "gcn_user_norm", "gcn_item_norm"]
FEATURES = BASE_COLS + list(PATH_COLS) + [
    f"{side}{s+1}_{field}" for side in ("peer", "history") for s in range(SLOTS)
    for field in ("support", "degree", "cosine", "conditional", "strength", "joint", "latent")]
D = len(FEATURES)
P = len(BASE_COLS)
T = P + len(PATH_COLS)


def log(*args):
    print("[V010]", *args, flush=True)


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
    p = argparse.ArgumentParser(description="V010 two-sided link prediction")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-seed", type=int, default=106139)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoint-dir", type=Path,
                   default=Path("/kaggle/working/recsys_checkpoints/v010"))
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=2, choices=[1, 2])
    p.add_argument("--pool-size", type=int, default=320)
    p.add_argument("--tune-users", type=int, default=3200)
    p.add_argument("--graph-steps", type=int, default=288)
    p.add_argument("--als-steps", type=int, default=13)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--infer-batch", type=int, default=128)
    p.add_argument("--no-tree", action="store_true")
    p.add_argument("--quick", action="store_true", help="Reduced diagnostic run only.")
    a = p.parse_args()
    if min(a.threads, a.epochs, a.patience, a.infer_batch, a.als_steps, a.tune_users) < 1:
        p.error("Counts must be positive")
    if a.folds < 2 or a.graph_steps < 2 or a.pool_size < 20:
        p.error("Need at least 2 folds, 2 graph steps and 20 candidates")
    if a.quick:
        a.folds, a.repeats, a.pool_size = 2, 1, min(a.pool_size, 96)
        a.graph_steps, a.als_steps, a.epochs = 8, 2, 2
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


def inner_split(x, group, seed, repeat=0, tune=False):
    # Keep validation positives out of every training graph. For training pass 2
    # use a disjoint slice of the same within-user permutation, not new labels
    # sampled with replacement. Singletons are included in the outer evaluation.
    rng = np.random.default_rng(seed)
    mask = np.zeros(x.nnz, bool)
    for u in group:
        lo, hi = x.indptr[u:u+2]
        n = int(hi-lo)
        if tune:
            mask[lo:hi] = rng.random(n) < .2
        elif n >= 2:
            k = min(n//2, max(1, round(.2*n)))
            perm = rng.permutation(n)
            mask[lo + perm[repeat*k:(repeat+1)*k]] = True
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


def graph(x, d, steps, dev, path, seed):
    """Alternate user->all items and item->all users, using only observed edges
    as targets. No negative sampler. Fixed early and late views are features;
    final ranker selection uses the separate inner validation set.
    """
    final = path / "graph.pt"
    if final.exists():
        saved = load_state(final, dev)
        return saved["early"], saved["late"], saved["trace"]
    seed_all(seed)
    n, m = x.shape
    xt = x.T.tocsr()
    du, di = np.diff(x.indptr), np.diff(xt.indptr)
    coo = x.tocoo()
    w = (du[coo.row].astype(np.float64)*di[coo.col])**(-.5)
    r = np.r_[coo.row, coo.col+n]
    c = np.r_[coo.col+n, coo.row]
    adj = sparse(sp.csr_matrix((np.tile(w, 2).astype(np.float32), (r, c)),
                               shape=(n+m, n+m)), dev)
    emb = nn.Parameter(torch.randn(n+m, d, device=dev) * .08)
    opt = torch.optim.Adam([emb], lr=.006)
    degrees = [torch.as_tensor(g, device=dev).float() for g in (du, di)]
    active = [np.flatnonzero(g) for g in (du, di)]

    def propagate():
        v = emb
        out = .36*v
        for weight in (.30, .21, .13):
            v = torch.sparse.mm(adj, v)
            out = out + weight*v
        return out

    start, early, trace = 0, None, []
    latest = path / "graph_latest.pt"
    if latest.exists():
        state = load_state(latest)
        emb.data.copy_(state["emb"])
        opt.load_state_dict(state["opt"])
        start, early, trace = state["step"], state["early"], state["trace"]
        del state
        log("Resuming graph at step", start)

    running = [[], []]
    for step in range(start+1, steps+1):
        opt.zero_grad(set_to_none=True)
        reverse = int(step % 3 == 0)
        data = xt if reverse else x
        # The direction changes which endpoint must explain the other.
        rng = np.random.default_rng(seed+step)
        size = min(len(active[reverse]), 2048 if dev == "cuda" else 768)
        ids = rng.choice(active[reverse], size, replace=False)
        sub = data[ids].tocoo()
        src = torch.as_tensor(ids, device=dev)
        rr = torch.as_tensor(sub.row, device=dev, dtype=torch.long)
        cc = torch.as_tensor(sub.col, device=dev, dtype=torch.long)
        z = F.normalize(propagate(), dim=1)
        a, b = (z[n:], z[:n]) if reverse else (z[:n], z[n:])
        pop = degrees[1-reverse]
        score = (a[src] @ b.T) * 13. + .35 * torch.log1p(pop)
        score.masked_fill_(pop[None, :] == 0, -1e4)
        weight = degrees[reverse][src][rr].rsqrt()
        nll = torch.logsumexp(score, 1)[rr] - score[rr, cc]
        loss = (weight*nll).sum()/weight.sum() + .001*emb.square().mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite graph loss")
        loss.backward()
        opt.step()
        running[reverse].append(float(loss.detach()))
        if step == steps//2:
            with torch.no_grad():
                early = propagate().cpu()
        if step % 48 == 0 or step == steps:
            means = [round(float(np.mean(v)), 6) if v else None for v in running]
            trace.append(dict(step=step, user_to_item_loss=means[0], item_to_user_loss=means[1]))
            log(path.name, "graph step", step, "/", steps, "user/item losses", means)
            running = [[], []]
            save_state(latest, dict(step=step, emb=emb.detach().cpu(), opt=opt.state_dict(),
                                    early=early, trace=trace))
    with torch.no_grad():
        late = propagate()
    save_state(final, dict(early=early, late=late.cpu(), trace=trace))
    latest.unlink(missing_ok=True)
    return early.to(dev), late, trace


@njit
def ease_diag(ptr, idx, inv):
    # Woodbury: lambda * diag((X'X+lambda I)^-1) = 1 - diag(X' H X).
    den = np.ones(len(ptr)-1, np.float32)
    for i in range(len(den)):
        total = 0.
        for a in range(ptr[i], ptr[i+1]):
            for b in range(ptr[i], ptr[i+1]):
                total += inv[idx[a], idx[b]]
        den[i] -= total
    return den


@torch.no_grad()
def precision(z, quadratic):
    """Invert a regularized user Gram on CPU with in-place LAPACK calls."""
    n = z.shape[0]
    gram = np.empty((n, n), dtype=np.float32, order="F")
    zt = z.T.tocsr()
    for start in range(0, n, 512):
        block = (z[start:start+512] @ zt).toarray()
        if quadratic:
            block += .85 * block**2
        gram[start:start+len(block)] = block
    gram[np.diag_indices(n)] += .35 if quadratic else 65.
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


@torch.no_grad()
def retrieve(x, users, y, a, folder, seed, stage):
    """Build the same label-blind features for fit, selection, evaluation and test."""
    dev = a.device
    n, m = x.shape
    xt = x.T.tocsr()
    du, di = np.diff(x.indptr), np.diff(xt.indptr)
    valid = di > 0
    k = min(a.pool_size, int(valid.sum()-du[users].max()))
    if k < 20:
        raise ValueError("Fewer than 20 eligible candidates for a query")
    seed_all(seed)
    with torch.enable_grad():
        early, late, trace = graph(x, 64 if a.quick else 128, a.graph_steps, dev, folder, seed)
    if dev == "cuda":
        # Report any asynchronous graph error before starting CPU work.
        torch.cuda.synchronize()
    log(stage, "ALS on CPU")
    au, ai = als(x, 48 if a.quick else 112, a.als_steps, folder, seed+1)
    au, ai = au.to(dev), ai.to(dev)
    eu, ei = F.normalize(early[:n], dim=1), F.normalize(early[n:], dim=1)
    gu, gi = F.normalize(late[:n], dim=1), F.normalize(late[n:], dim=1)
    lu = F.normalize(torch.cat([gu, F.normalize(au, dim=1)], 1), dim=1)
    li = F.normalize(torch.cat([gi, F.normalize(ai, dim=1)], 1), dim=1)
    log(stage, "second-order kernel on CPU")
    sx = sparse(xt, dev)
    z = x.multiply((di.astype(np.float32)+5.)**(-.22)).tocsr()
    z = z.multiply(1./np.sqrt(np.maximum(np.asarray(z.multiply(z).sum(1)), 1e-8))).tocsr()
    z = z.astype(np.float32)
    zt = z.T.tocsr()
    zn = precision(z, True)
    # Select query rows before copying to the scoring device.
    host_ids = torch.as_tensor(users, device="cpu", dtype=torch.long)
    qid = host_ids.to(dev)
    kernel = zn.index_select(0, host_ids)
    kernel.div_(-zn.diagonal()[host_ids, None])
    del zn
    kernel = kernel.to(dev)
    log(stage, "EASE on CPU")
    full_h = precision(x, False)
    denom = ease_diag(xt.indptr, xt.indices, full_h.numpy())
    h = full_h.index_select(0, host_ids).to(dev)
    del full_h
    if denom.min() <= 0 or not np.isfinite(denom).all():
        raise ArithmeticError("Ill-conditioned EASE matrix")
    den = torch.as_tensor(denom, device=dev)
    hp, hs = audience(x, di)
    ap, asp = audience(xt, du)
    tensor = lambda b: torch.as_tensor(b, dtype=torch.float32, device=dev)
    pop, degree = tensor(di), tensor(du)
    plog, dlog = torch.log1p(pop), torch.log1p(degree)
    hp, hs, ap, asp = map(tensor, (hp, hs, ap, asp))
    prior = .001 * plog
    weights = tensor(WEIGHTS)
    feats = np.empty((len(users), k, D), dtype=np.float16)
    ids = np.empty((len(users), k), dtype=np.int32)
    all_best = np.empty((len(users), len(CHANNELS), 20), dtype=np.int32)
    count = min(k, 20*len(CHANNELS))
    quota = count // len(CHANNELS)
    log(stage, f"{len(users)} queries x {k} items; extracting paths")
    block_rows = max(1, 2048//a.infer_batch)*a.infer_batch
    for st in range(0, len(users), a.infer_batch):
        lo = (st//block_rows)*block_rows
        hi = min(lo+block_rows, len(users))
        part = folder/f"rows_{lo}_{hi}.npz"
        if part.exists():
            if st == lo:
                log(stage, "restoring candidate rows", lo, hi)
                with np.load(part, allow_pickle=False) as saved:
                    feats[lo:hi], ids[lo:hi], all_best[lo:hi] = saved["f"], saved["i"], saved["h"]
            continue
        en = min(st+a.infer_batch, len(users))
        us = users[st:en]
        u = qid[st:en]
        b = len(us)
        ix = torch.arange(b, device=dev)
        zsim = tensor((z[us] @ zt).toarray())
        zsim[ix, u] = 0
        # Each sparse product aggregates a different notion of user evidence.
        def votes(mat):
            return torch.sparse.mm(sx, mat.T.contiguous()).T.contiguous()

        mat = h[st:en].clone()
        mat[ix, u] = 0
        q = kernel[st:en].clone()
        q[ix, u] = 0
        walk = tensor((x[us].multiply((di.astype(np.float32)+2.)**(-.6)) @ xt).toarray())
        walk[ix, u] = 0
        scores = [-votes(mat)*65./den, votes(q),
                  votes(walk/(degree+2.).pow(.65))/(pop+3.).pow(.25),
                  votes(zsim.pow(3.1))/(pop+2.).pow(.16),
                  votes(zsim.pow(1.45))/(pop+2.).pow(.32),
                  au[u] @ ai.T, eu[u] @ ei.T, gu[u] @ gi.T]
        visible = x[us].tocoo()
        rr = torch.as_tensor(visible.row, device=dev, dtype=torch.long)
        cc = torch.as_tensor(visible.col, device=dev, dtype=torch.long)
        mask = (pop == 0).expand(b, m).clone()
        mask[rr, cc] = True
        pool = torch.zeros((b, m), device=dev)
        mandatory = torch.zeros_like(mask)
        heads = []
        depth = min(2*k, int(valid.sum()-du[us].max()))
        rrw = (25. / (25.+torch.arange(depth, device=dev))).expand(b, -1)
        for j, score in enumerate(scores):
            # Rank ties among zero votes by popularity. An empty profile falls
            # back to a popularity shortlist and is handled explicitly below.
            score[degree[u] == 0] = plog
            score.masked_fill_(mask, -torch.inf)
            vals, idx = (score+plog*1.e-9).topk(depth, 1)
            heads.append(idx)
            if quota:
                mandatory.scatter_(1, idx[:, :quota], True)
            pool.scatter_add_(1, idx, weights[j]*rrw)
        all_best[st:en] = torch.stack([v[:, :20] for v in heads], 1).cpu().numpy()
        c = (pool + 100.*mandatory + 1.e-7*prior).masked_fill(mask, -torch.inf).topk(k, 1).indices
        ids[st:en] = c.cpu().numpy()
        cols, ranks = [], []
        for score, head in zip(scores, heads):
            vals = score.gather(1, c)
            best = score.gather(1, head[:, :1])
            scale = score.gather(1, head[:, :min(80, depth)]).abs().mean(1, keepdim=True)
            scale = torch.maximum(scale, best.abs()*.02).clamp_min(1.e-7)
            rank = torch.full_like(pool, float(depth+1))
            rank.scatter_(1, head, torch.arange(1., depth+1., device=dev).expand(b, -1))
            rank = rank.gather(1, c)
            ranks.append(rank)
            zval = (vals-vals.mean(1, keepdim=True))/vals.std(1, keepdim=True).clamp_min(1.e-7)
            cols += [vals/scale, zval, 1./torch.log2(1.+rank), (best-vals)/scale, rank <= 20]
        rs = torch.stack(ranks, -1)
        rep = lambda arr: arr[u, None].expand(-1, k)
        cols += [(rs<=20).float().sum(-1), (rs<=80).float().sum(-1), pool.gather(1, c),
                 1./torch.log2(1.+rs.amin(-1)), torch.log1p(rs).std(-1),
                 rep(dlog), plog[c], rep(hp), rep(hs), plog[c]-rep(hp), ap[c], asp[c],
                 rep(dlog)-ap[c], rep(au.norm(dim=1)), ai.norm(dim=1)[c],
                 rep(late[:n].norm(dim=1)), late[n:].norm(dim=1)[c]]
        base = torch.stack(cols, -1).clamp(-50, 50)
        a0, tid = paths(x.indptr, x.indices, xt.indptr, xt.indices, us, ids[st:en])
        # Add latent similarity to each actual supporting user / historical item.
        t = torch.as_tensor(tid, dtype=torch.long, device=dev)
        for start, emb, center in ((0, lu, lu[u, None, None, :]), (SLOTS, li, li[c][:, :, None, :])):
            arg = t[:, :, start:start+SLOTS]
            sim = (emb[arg.clamp_min(0)] * center).sum(-1).masked_fill(arg < 0, 0.)
            a0[:, :, 20+(start+1)*TOKEN-1:20+(start+SLOTS)*TOKEN:TOKEN] = sim.cpu().numpy()
        feats[st:en, :, :P] = base.cpu().numpy()
        feats[st:en, :, P:] = a0
        if not np.isfinite(feats[st:en]).all():
            raise ArithmeticError("Nonfinite candidate features")
        if en == hi and en < len(users):
            save_arrays(part, f=feats[lo:hi], i=ids[lo:hi], h=all_best[lo:hi])
        if st == 0 or en == len(users) or st//2000 != en//2000:
            log(stage, en, "/", len(users))
    check_queries(x, users, ids, y)
    out = dict(features=feats, ids=ids, users=users, history=du[users],
               pop=di[ids], heads=all_best)
    if y is not None:
        out["labels"] = edge_labels(y, users, ids)
        out["truth"] = np.diff(y.indptr)[users]
        out["visible_truth"] = np.asarray(y[users] @ valid.astype(np.int32)).ravel().astype(np.int32)
    return out, trace


def view(a, x, users, y, stage, seed):
    """A completed graph view is a reusable checkpoint, including its OOF rows."""
    path = a.cache / stage
    path.mkdir(exist_ok=True)
    file = path / "view.npz"
    meta = path / "summary.json"
    signature = dict(graph=fingerprint(x), users=hashlib.sha256(users.tobytes()).hexdigest(),
                     labels=fingerprint(y) if y is not None else None, seed=seed)
    if file.is_file() and meta.is_file() and read_json(meta)["key"] == signature:
        log(stage, "restoring completed view")
        data = load_arrays(file)
        info = read_json(meta)
    else:
        start = time.monotonic()
        clear()
        data, trace = retrieve(x, users, y, a, path, seed, stage)
        clear()
        info = dict(key=signature, rows=len(users), edges=x.nnz, width=data["ids"].shape[1],
                    seconds=round(time.monotonic()-start, 2), graph_trace=trace)
        if y is not None:
            info.update(coverage(data))
        save_arrays(file, **data)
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
    ids = np.flatnonzero(allowed & (np.diff(x.indptr) >= 2))
    if a.quick:
        ids = np.random.default_rng(seed).permutation(ids)[:1600]
    if len(ids) < a.folds:
        raise ValueError("Too few profiles for cross-fitting")
    groups = np.array_split(np.random.default_rng(seed+1).permutation(ids), a.folds)
    out = []
    for rep in range(a.repeats):
        for i, group in enumerate(groups):
            # Identical per-fold permutations give disjoint masks across passes.
            tr, y = inner_split(x, group, seed+30+i, rep)
            q = view(a, tr, group, y, f"{stage}_mask{rep+1}_fold{i+1}", seed+100*rep+i)
            out.append({key: q[key] for key in ("features", "labels", "truth")})
            del q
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
    """Control sees the eight channel scores and endpoint statistics.
    Challenger also sees the full path summaries and both sets of support tokens.
    """
    def __init__(self, mu, sd, local):
        super().__init__()
        self.local = local
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        if local:
            self.encoders = nn.ModuleList([
                nn.Sequential(nn.Linear(TOKEN, 16), nn.SiLU(), nn.Linear(16, 10), nn.SiLU())
                for _ in range(2)])
        self.net = nn.Sequential(nn.Linear(T+40 if local else P, 96), nn.SiLU(),
                                 nn.Dropout(.12), nn.Linear(96, 48), nn.SiLU(),
                                 nn.Linear(48, 1))

    def forward(self, f):
        x = ((f-self.mu)/self.sd).clamp(-7, 7)
        if self.local:
            parts = [x[..., :T]]
            tokens = x[..., T:].reshape(*x.shape[:2], 2, SLOTS, TOKEN)
            present = f[..., T:].reshape(*f.shape[:2], 2, SLOTS, TOKEN)[..., 0] > 0
            for j, encoder in enumerate(self.encoders):
                mask = present[:, :, j, :, None]
                e = encoder(tokens[:, :, j]) * mask
                parts += [e.sum(-2)/mask.sum(-2).clamp_min(1), e.amax(-2)]
            x = torch.cat(parts, -1)
        else:
            x = x[..., :P]
        return self.net(x).squeeze(-1)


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
    return ce.mean() + .45*pair


@torch.no_grad()
def predict_net(net, q, dev):
    net.eval()
    parts = []
    for lo in range(0, len(q["features"]), 96):
        x = torch.from_numpy(q["features"][lo:lo+96]).to(dev, torch.float32)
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


def fit_net(a, views, tune, stage, local, stats, seed, fixed=None):
    name = "paths" if local else "control"
    stem = stage+"_"+name
    last, best = a.cache/(stem+"_last.pt"), a.cache/(stem+"_best.pt")
    seed_all(seed)
    net = LinkRank(*stats, local).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0005)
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
            loss = rank_loss(net(f), y, ideal)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            a.batches += 1
            if (b+1) % 50 == 0:
                now = time.monotonic()
                a.monitor.log_batch(a.batches, train_loss=float(torch.stack(losses[-50:]).mean()),
                                    learning_rate=.002, batches_per_second=50/max(now-tick, 1e-6),
                                    gpu_memory_mb=torch.cuda.memory_allocated()/2**20
                                    if a.device=="cuda" else None)
                tick = now
        avg = float(torch.stack(losses).mean())
        stop = False
        if tune is not None:
            scores = predict_net(net, tune, a.device)
            value, stop = monitor_score(a, tune, scores, name, ep, best.name, avg, .002)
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
    # Keep every hit and an unbiased uniform sample of unobserved rows.
    # Inverse inclusion weights avoid distorting the head of the list.
    import lightgbm as lgb
    best = a.cache/(stage+"_tree.txt")
    info = a.cache/(stage+"_tree.json")
    if not (best.exists() and info.exists()):
        count = 0
        for q in views:
            pos = q["labels"].sum(1).astype(int)
            count += int(np.minimum(pos+56, q["labels"].shape[1]).sum())
        X = np.empty((count, D), np.float32)
        Y = np.empty(count, np.float32)
        W = np.empty(count, np.float32)
        rng, lo = np.random.default_rng(seed), 0
        for q in views:
            for j, label in enumerate(q["labels"]):
                pos, neg = np.flatnonzero(label), np.flatnonzero(label == 0)
                take = min(len(neg), 56)
                idx = np.r_[pos, rng.choice(neg, take, replace=False)]
                hi = lo + len(idx)
                X[lo:hi] = q["features"][j, idx]
                Y[lo:hi] = label[idx]
                W[lo:hi] = 1./IDCG[min(20, q["truth"][j])]
                W[lo+len(pos):hi] *= len(neg)/max(1, take)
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
    for j, name in enumerate(["control", "paths"]):
        models[name], settings[name] = fit_net(
            a, views, tune, stage, j == 1, stats, a.seed+700,
            None if fixed is None else fixed[name])
    if not a.no_tree:
        models["tree"], settings["tree"] = fit_tree(
            a, views, tune, stage, a.seed+960, None if fixed is None else fixed["tree"])
    return models, settings


def scores_for(a, q, models):
    # Rescale each list using its strongest 80 scores. Rank fusion alone loses
    # the size of the gap between the first and second item.
    outputs = {}
    for key, model in models.items():
        pred = (tree_predict(model, q, a.threads) if key == "tree"
                else predict_net(model, q, a.device))
        cut = min(80, pred.shape[1])
        head = np.partition(pred, -cut, axis=1)[:, -cut:]
        z = (pred-head.mean(1, keepdims=True))/head.std(1, keepdims=True).clip(.08)
        if not np.isfinite(z).all():
            raise ArithmeticError("Invalid scores from "+key)
        outputs[key] = z.clip(-15., 15.)
    return outputs


def combine(q, preds, recipe):
    out = sum(float(w)*preds[k] for k, w in recipe.items())
    cold = q["history"] == 0
    if cold.any():
        out[cold] = np.log1p(q["pop"][cold])
    return out


def choose(a, q, preds, settings):
    grid = [dict(control=1.), dict(paths=1.), dict(control=.5, paths=.5)]
    if "tree" in preds:
        grid.extend([dict(tree=1.), dict(paths=.5, tree=.5), dict(control=.5, tree=.5),
                     dict(control=.25, paths=.5, tree=.25),
                     dict(control=.2, paths=.35, tree=.45)])
    trials = []
    for recipe in grid:
        result = metrics(q, combine(q, preds, recipe))[2]
        trials.append(dict(weights=recipe, **result))
    choice = max(trials, key=lambda r: r["NDCG@20"])
    selection = dict(weights=choice["weights"], fit=settings, trials=trials,
                     run_key=a.key, inner_coverage=a.tune_cov)
    write_json(a.cache/"selection.json", selection)
    write_json(a.output/"selection.json", selection)
    monitor_score(a, q, combine(q, preds, choice["weights"]), "locked_blend", 1, "selection.json")
    return selection


def by_user(delta):
    avg = float(delta.mean())
    err = 1.96 * float(delta.std(ddof=1))/math.sqrt(len(delta)) if len(delta)>1 else 0.
    return dict(gain=avg, descriptive_95pct=[avg-err, avg+err],
                improved=int((delta>1e-10).sum()), hurt=int((delta < -1e-10).sum()),
                unchanged=int((np.abs(delta)<=1e-10).sum()))


def evaluate(a, q, truth, pred, recipe):
    score = combine(q, pred, recipe)
    control = combine(q, pred, {"control": 1.})
    path = combine(q, pred, {"paths": 1.})
    nd, hits, main = metrics(q, score)
    ref, hits0, _ = metrics(q, control)
    challenger = metrics(q, path)[0]
    before = coverage(q)
    model = {k: metrics(q, combine(q, pred, {k: 1.}))[2] for k in pred}
    model["rrf"] = metrics(q, q["features"][:, :, BASE_COLS.index("rrf")].astype(np.float32))[2]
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
    for name, g in [("cold",hist==0), ("1-5",(hist>0)&(hist<=5)),
                    ("6-15",(hist>5)&(hist<=15)), ("16-40",(hist>15)&(hist<=40)),
                    ("41+",hist>40)]:
        if g.any():
            segs[name] = dict(users=int(g.sum()), ndcg=float(nd[g].mean()),
                              control=float(ref[g].mean()), paths=float(challenger[g].mean()),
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
    pd.DataFrame(dict(history_size=hist, truth_count=count, candidate_hits=retrieved,
                      control_ndcg=ref, paths_ndcg=challenger, selected_ndcg=nd,
                      hits=hits, control_hits=hits0, new_slots=added.sum(1),
                      new_hits=(a1*added).sum(1), displaced_hits=(a0*lost).sum(1))
                 ).to_csv(a.output/"validation_users.csv", index=False, float_format="%.7g")
    report = dict(selected=main, candidate_pool=before, control_and_rankers=model,
                  retrieval_top20=single, by_visible_history=segs, by_item_popularity=by_pop,
                  paths_minus_control=by_user(challenger-ref), selected_minus_control=by_user(nd-ref),
                  mean_changed_slots=float(added.sum(1).mean()), new_hits=int((a1*added).sum()),
                  displaced_hits=int((a0*lost).sum()), gain_from_changed_items=float(change.mean()),
                  gain_from_reordering=float((nd-ref-change).mean()),
                  historical_reference=dict(R10=.15499608583190524, R21=.15609017280206716,
                                            reported_public_approx=.16, public_target=.175,
                                            note="Non-paired context. Public and local scores differ."))
    log("OUTER", main, "candidate recall", round(before["candidate_recall"], 6))
    log("Paths minus control", report["paths_minus_control"])
    try:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(11, 4), tight_layout=True)
        ax, bx = fig.subplots(1, 2)
        xx = np.arange(len(segs))
        for j, field in enumerate(["control", "paths", "ndcg"]):
            ax.bar(xx+(j-1)*.24, [d[field] for d in segs.values()], .24,
                   label=["Control", "Paths", "Selected"][j])
        ax.set_xticks(xx, list(segs))
        ax.set_title("Outer NDCG@20 by visible profile size")
        ax.legend(fontsize=8)
        labels = ["Control","Selected"]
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
    file = a.output / "submission_v010.csv"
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
        monitor="Inner selection only. Batch loss is ranker loss. Outer metrics are in v010_metrics.json.",
        submission="Locked model sizes and blend. New cross-fitted rows and retrieval on all supplied data.")
    if a.validation_seed==106139 and x.shape==(20000,34908) and x.nnz==504512:
        if len(eligible)!=13721 or truth[eligible].nnz!=91631:
            raise ValueError("Unexpected historical split counts. Check data and ID mapping.")
    # Reserve the selection block BEFORE making any ranker rows.
    pool = target[np.diff(dev.indptr)[target] >= 2]
    n = min(a.tune_users, max(1, len(pool)//4))
    tune_ids = np.random.default_rng(a.seed+5).choice(pool, n, replace=False)
    tr, labels = inner_split(dev, tune_ids, a.seed+6, tune=True)
    users = tune_ids[np.diff(labels.indptr)[tune_ids] > 0]
    if len(users)==0:
        raise ValueError("No inner positives")
    allowed = np.ones(x.shape[0], bool)
    allowed[tune_ids] = False
    report["protocol"]["selection_users"] = len(users)
    report["protocol"]["selection_train"] = fingerprint(tr)
    log("Outer edges", dev.nnz, "/", truth.nnz, "targets", len(eligible),
        "inner selection users", len(users))
    views = make_train(a, tr, allowed, "dev", a.seed+120)
    tune = view(a, tr, users, labels, "tune", a.seed+350)
    a.tune_cov = coverage(tune)
    models, settings = train(a, views, tune, "dev", None)
    del views
    selection = choose(a, tune, scores_for(a, tune, models), settings)
    report["selection"] = selection
    recipe = selection["weights"]
    log("Locked weights", recipe, "fixed training lengths", settings)
    del tune
    clear()
    write_json(a.output/"v010_metrics.json", report)
    if a.mode in ("both", "validate"):
        v = view(a, dev, eligible, truth, "outer", a.seed+360)
        report["validation"] = evaluate(a, v, truth, scores_for(a, v, models), recipe)
        write_json(a.output/"v010_metrics.json", report)
        del v
    del models, dev, truth, tr, labels
    clear()
    if a.mode in ("both", "submit"):
        log("Submission refit with frozen recipe")
        views = make_train(a, x, np.ones(x.shape[0], bool), "full", a.seed+400)
        models, fixed = train(a, views, None, "full", settings)
        del views
        clear()
        q = view(a, x, target, None, "test", a.seed+650)
        report["submission"] = submit(a, x, q, names, items, scores_for(a, q, models), recipe)
        report["full_fit"] = fixed


def package(a):
    dest = a.output/"V010_FULL_REVIEW.zip"
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.write(ROOT, "source/version_010.py")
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
            log("LightGBM unavailable; using both neural models")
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
                        {"data","output","checkpoint_dir","no_resume","mode"}})
    a.key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
    a.cache = a.checkpoint_dir/a.key
    if a.no_resume:
        a.cache = a.checkpoint_dir/(a.key+"_"+str(time.time_ns()))
    a.cache.mkdir(parents=True, exist_ok=True)
    write_json(a.cache/"identity.json", config)
    log("Independent run", a.key, "device", a.device, "checkpoints", a.cache)
    log(PATCH, "| ALS, EASE and quadratic solves on CPU | graph and neural rankers on", a.device)
    if a.device == "cuda":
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
                                 per_channel_quota=min(20, a.pool_size//len(CHANNELS)),
                                 fusion="Weighted reciprocal rank, offset 25, depth <= 2x pool size",
                                 support_tokens_per_side=SLOTS),
                  free_disk_GiB=round(shutil.disk_usage(a.cache).free/2**30, 1))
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
        report["inner_history"] = a.history
        report["elapsed_seconds"] = round(time.monotonic()-start, 2)
        report["checkpoint_files"] = [
            dict(path=str(p.relative_to(a.cache)), bytes=p.stat().st_size)
            for p in sorted(a.cache.rglob("*")) if p.is_file() and not p.name.endswith(".part")]
        write_json(a.output/"v010_metrics.json", report)
        (a.output/"REVIEW.txt").write_text(
            "V010 review. Start with v010_metrics.json -> validation -> selected.\n"
            "The live monitor is for inner selection. It is not the outer or Kaggle score.\n"
            "Compare paths_minus_control on identical candidates. Check oracle_ndcg20,\n"
            "zero_hit_users, gain_from_changed_items, gain_from_reordering and by_visible_history.\n"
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
