#!/usr/bin/env python3
"""V004: Contrastive graph retrieval plus complementary sparse models and leakage-safe ranking.

Designed for the Polimi RecSys 2026 Kaggle competition. This script uses no
outputs, model weights, candidate views, or modules from previous project rounds.

Methods implemented directly here: weighted item-item neighborhoods, a
popularity-penalized random-walk proxy, top-catalog EASE, degree-adjusted
spectral reconstruction, and reciprocal-rank candidate fusion. XGBoost is used
only as a general-purpose learning-to-rank optimizer, not a recommender package.

References:
  Steck (2019), Embarrassingly Shallow Autoencoders for Sparse Data.
  Christoffel et al. (2015), random walks for top-N recommendation (RP3beta).
  Burges et al. (2006), learning to rank with gradient methods (LambdaRank).

Runner: --data, --output, --mode {validate,submit,both}, --seed.
"""

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

VERSION = "V004"
DATA_FILES = ("data_train.csv", "data_target_users_test.csv", "alg_sample_submission.csv")
DISCOUNT = (1.0 / np.log2(np.arange(2, 22, dtype=np.float64)))
IDEAL = np.r_[0.0, np.cumsum(DISCOUNT)]
MODEL_NAMES = ("cosine", "walk", "ease", "spectral", "graph")


def log(message):
    print(f"[V004] {message}", flush=True)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False, default=str)
    os.replace(tmp, path)


def digest(*objects):
    h = hashlib.sha256()
    for value in objects:
        if sp.issparse(value):
            mat = value.tocsr()
            h.update(str(mat.shape).encode())
            for arr in (mat.indptr, mat.indices, mat.data):
                h.update(np.ascontiguousarray(arr).view(np.uint8))
        elif isinstance(value, np.ndarray):
            h.update(np.ascontiguousarray(value).view(np.uint8))
        else:
            h.update(json.dumps(value, sort_keys=True, default=str).encode())
    return h.hexdigest()[:20]


def locate_data(folder):
    root = Path(folder)
    if all((root / p).is_file() for p in DATA_FILES):
        return root
    found = sorted({p.parent for p in root.rglob(DATA_FILES[0])
                    if all((p.parent / f).is_file() for f in DATA_FILES)})
    if len(found) != 1:
        raise FileNotFoundError(f"Expected a unique data directory beneath {root}, got: {found}")
    return found[0]


def read_data(folder):
    root = locate_data(folder)
    interactions = pd.read_csv(root / DATA_FILES[0], dtype=str)
    targets = pd.read_csv(root / DATA_FILES[1], dtype=str)
    sample = pd.read_csv(root / DATA_FILES[2], dtype=str, keep_default_na=False)
    if "UserID" not in interactions or "ItemID" not in interactions:
        raise ValueError("Training data must include UserID and ItemID")
    if "UserID" not in targets or list(sample.columns) != ["UserID", "item_list"]:
        raise ValueError("Invalid target or sample-submission schema")
    if not sample.UserID.is_unique or not targets.UserID.is_unique:
        raise ValueError("Duplicate target users")
    if set(targets.UserID) != set(sample.UserID):
        raise ValueError("Target users and sample submission do not match")
    if interactions[["UserID", "ItemID"]].isna().any().any():
        raise ValueError("Null interaction identifiers")
    # Match the historical R10 integer ID ordering before masking CSR edges.
    raw_users = pd.concat([interactions.UserID, targets.UserID], ignore_index=True).unique()
    raw_items = interactions.ItemID.unique()
    if all(str(v).isdigit() for v in raw_users) and all(str(v).isdigit() for v in raw_items):
        user_ids = pd.Index(sorted(raw_users, key=lambda v: int(v)))
        item_ids = pd.Index(sorted(raw_items, key=lambda v: int(v)))
    else:
        user_ids = pd.Index(sorted(raw_users))
        item_ids = pd.Index(sorted(raw_items))
    if len(item_ids) < 21:
        raise ValueError("Too few catalog items for a top-20 submission")
    u = user_ids.get_indexer(interactions.UserID)
    i = item_ids.get_indexer(interactions.ItemID)
    X = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)),
                      shape=(len(user_ids), len(item_ids)), dtype=np.float32)
    X.sum_duplicates()
    X.data[:] = 1.0
    X.sort_indices()
    target_ids = user_ids.get_indexer(sample.UserID)
    if (target_ids < 0).any():
        raise AssertionError("Unknown target ID")
    return X, item_ids, sample, target_ids, root


def outer_split(X, seed):
    """Replicate the global 20% interaction-mask mechanism of historical R10."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(X.nnz, dtype=bool)
    mask[rng.permutation(X.nnz)[:round(0.20 * X.nnz)]] = True
    co = X.tocoo()
    def selected(sel):
        mat = sp.csr_matrix((np.ones(int(sel.sum()), np.float32),
                            (co.row[sel], co.col[sel])), shape=X.shape)
        mat.sum_duplicates()
        mat.data[:] = 1
        mat.sort_indices()
        return mat
    visible, truth = selected(~mask), selected(mask)
    if visible.multiply(truth).nnz != 0 or visible.nnz + truth.nnz != X.nnz:
        raise AssertionError("Outer split overlap or missing interactions")
    return visible, truth


def oof_splits(X, count, seed, max_users):
    """Disjoint evaluation users; held-out items never appear in their retrieval graph."""
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(np.diff(X.indptr) >= 2)
    rng.shuffle(eligible)
    if max_users > 0:
        eligible = eligible[:max_users]
    for fold, user_group in enumerate(np.array_split(eligible, count)):
        row_chunks, col_chunks = [], []
        for user in user_group:
            items = X.indices[X.indptr[user]:X.indptr[user + 1]]
            n = min(len(items) - 1, max(1, round(0.20 * len(items))))
            withheld = rng.choice(items, size=n, replace=False)
            row_chunks.extend([int(user)] * n)
            col_chunks.extend(withheld.tolist())
        truth = sp.csr_matrix((np.ones(len(row_chunks), np.float32),
                              (row_chunks, col_chunks)), shape=X.shape)
        visible = (X - truth).tocsr()
        visible.eliminate_zeros()
        visible.sort_indices()
        if visible.multiply(truth).nnz != 0:
            raise AssertionError("OOF data leakage")
        yield fold, visible, truth, np.sort(user_group)


def topk_sparse(matrix, k):
    matrix = matrix.tocsr()
    indptr, columns, values = [0], [], []
    for row in range(matrix.shape[0]):
        a, b = matrix.indptr[row:row+2]
        if a == b:
            indptr.append(indptr[-1])
            continue
        idx = matrix.indices[a:b]
        vals = matrix.data[a:b]
        selected = np.arange(len(vals))
        if len(vals) > k:
            selected = np.argpartition(-vals, k - 1)[:k]
        selected = selected[np.lexsort((idx[selected], -vals[selected]))]
        columns.extend(idx[selected].tolist())
        values.extend(vals[selected].tolist())
        indptr.append(len(values))
    W = sp.csr_matrix((np.asarray(values, np.float32),
                       np.asarray(columns, np.int32), np.asarray(indptr, np.int64)),
                      shape=matrix.shape)
    W.sort_indices()
    return W


def item_neighborhoods(X, pop, k):
    user_degree = np.diff(X.indptr).astype(np.float32)
    weights = 1.0 / np.sqrt(np.maximum(user_degree, 1))
    co = (X.T @ X.multiply(weights[:, None])).tocsr()
    co.setdiag(0)
    co.eliminate_zeros()
    n = len(pop)
    result = {}
    for name in ("cosine", "walk"):
        sim = co.copy()
        if name == "cosine":
            penalty = np.sqrt(np.maximum(pop, 1))
            sim = sim.multiply((1.0 / penalty)[:, None])
            sim = sim.multiply((1.0 / penalty)[None, :])
        else:
            # Degree-aware item graph; distinct from classical exact RP3beta.
            penalty = np.maximum(pop, 1) ** 0.35
            sim = sim.multiply((1.0 / penalty)[None, :])
            row_norm = np.asarray(sim.sum(axis=1)).ravel().astype(np.float32)
            sim = sim.multiply((1.0 / np.maximum(row_norm, 1e-8))[:, None])
        W = topk_sparse(sim, k)
        result[name] = W
    return result


def fit_ease(X, pop, core_size, ridge, device):
    core = np.argsort(-pop, kind="stable")
    core = core[pop[core] > 0][:min(core_size, int((pop > 0).sum()))]
    if len(core) == 0:
        return {"core": np.zeros(0, np.int32), "B": np.empty((0, 0), np.float32)}
    Z = X[:, core]
    gram = (Z.T @ Z).toarray().astype(np.float32)
    gram.flat[::len(core)+1] += ridge
    if device == "cuda":
        import torch
        with torch.no_grad():
            g = torch.from_numpy(gram).to("cuda")
            cf = torch.linalg.cholesky(g)
            P = torch.cholesky_inverse(cf).cpu().numpy()
            del g, cf
        torch.cuda.empty_cache()
    else:
        from scipy.linalg import cho_factor, cho_solve
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            c, lower = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
            P = cho_solve((c, lower), np.eye(len(core), dtype=np.float32), check_finite=False)
    diag = np.maximum(np.diag(P), 1e-12)
    B = -P / diag[None, :]
    np.fill_diagonal(B, 0)
    return {"core": core.astype(np.int32), "B": B.astype(np.float32)}


def fit_spectral(X, pop, dim, seed):
    from threadpoolctl import threadpool_limits
    degree = (1.0 / np.maximum(pop, 1) ** 0.35).astype(np.float32)
    A = X.multiply(degree[None, :]).tocsr()
    n_components = min(dim, min(A.shape) - 1)
    with threadpool_limits(limits=4):
        _, _, V = randomized_svd(A, n_components=n_components,
                                 n_iter=4, random_state=seed)
    return {"degree": degree, "V": np.asarray(V, dtype=np.float32)}


def atomic_pickle(path, object_):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(object_, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_cached(path, alternate=None):
    paths = [path]
    if alternate is not None:
        paths.append(alternate)
    for p in paths:
        if p is not None and Path(p).is_file():
            with open(p, "rb") as f:
                value = pickle.load(f)
            return value, str(p)
    return None, None


def train_graph_retriever(X, args, device, stage_seed):
    """LightGCN with BPR and noise-based cross-layer contrastive regularization.

    This is an independently trained graph candidate channel; no previous
    version weights, targets, or hidden outer interactions are used.
    """
    import torch
    import torch.nn.functional as F

    n_users, n_items = X.shape
    dim = int(args["graph_dim"])
    epochs = int(args["graph_epochs"])
    if epochs <= 0:
        return {"users": np.zeros((n_users, dim), np.float32),
                "items": np.zeros((n_items, dim), np.float32), "enabled": False}
    torch.manual_seed(stage_seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(stage_seed)
    dev = torch.device(device)
    co = X.tocoo()
    udeg = np.asarray(X.getnnz(axis=1)).ravel().astype(np.float32)
    ideg = np.asarray(X.getnnz(axis=0)).ravel().astype(np.float32)
    normalized = (1.0 / np.sqrt(np.maximum(udeg[co.row], 1) * np.maximum(ideg[co.col], 1))).astype(np.float32)
    uv = torch.from_numpy(np.stack([co.row, co.col + n_users]).astype(np.int64))
    vu = torch.stack((uv[1], uv[0]), dim=0)
    indices = torch.cat((uv, vu), dim=1).to(dev)
    weights = torch.from_numpy(np.concatenate([normalized, normalized])).to(dev)
    adj = torch.sparse_coo_tensor(indices, weights, (n_users + n_items, n_users + n_items),
                                  device=dev).coalesce()
    del uv, vu, indices, weights, co
    embeddings = torch.nn.Embedding(n_users + n_items, dim, device=dev)
    torch.nn.init.normal_(embeddings.weight, std=0.1)
    optimizer = torch.optim.Adam(embeddings.parameters(), lr=args["graph_lr"])
    rng = np.random.default_rng(stage_seed + 191)
    edge_users = np.repeat(np.arange(n_users, dtype=np.int64), np.diff(X.indptr))
    edge_items = X.indices.astype(np.int64, copy=False)
    num_edges = len(edge_users)
    batch_size = int(args["graph_batch"])
    num_batches = max(1, int(math.ceil(num_edges / batch_size)))

    def propagate(perturb=False):
        node = embeddings.weight
        original = [node]
        layers = []
        for _ in range(int(args["graph_layers"])):
            node = torch.sparse.mm(adj, node)
            if perturb:
                noise = F.normalize(torch.randn_like(node), dim=1)
                node = node + float(args["graph_noise"]) * torch.sign(node) * noise
            layers.append(node)
            original.append(node)
        return torch.stack(original, dim=0).mean(dim=0), layers

    def contrastive(view_a, view_b, ids):
        ids = torch.unique(ids)
        if ids.numel() < 2:
            return view_a.sum() * 0.0
        a = F.normalize(view_a[ids], dim=1)
        b = F.normalize(view_b[ids], dim=1)
        logits = a @ b.T / float(args["graph_temperature"])
        targets = torch.arange(len(ids), device=dev)
        return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) * 0.5

    log(f"Graph channel: {epochs} epochs, dim={dim}, layers={args['graph_layers']}, edges={num_edges}")
    for epoch in range(epochs):
        order = rng.permutation(num_edges)
        epoch_loss = 0.0
        # Each batch rebuilds differentiable full-graph propagation: slower but exact.
        for b in range(num_batches):
            selected = order[b*batch_size:(b+1)*batch_size]
            pos_u = edge_users[selected]
            pos_i = edge_items[selected]
            neg_i = rng.integers(n_items, size=len(selected), dtype=np.int64)
            # Rejection sampling prevents false negative observed edges.
            for retry in range(8):
                collision = np.asarray(X[pos_u, neg_i]).ravel() > 0
                if not collision.any():
                    break
                neg_i[collision] = rng.integers(n_items, size=int(collision.sum()))
            users_t = torch.from_numpy(pos_u).to(dev)
            pos_t = torch.from_numpy(pos_i + n_users).to(dev)
            neg_t = torch.from_numpy(neg_i + n_users).to(dev)
            base, _ = propagate(perturb=False)
            user_embeddings = base[users_t]
            positive_embeddings = base[pos_t]
            negative_embeddings = base[neg_t]
            bpr = F.softplus((user_embeddings * negative_embeddings).sum(1) -
                             (user_embeddings * positive_embeddings).sum(1)).mean()
            reg = (embeddings(users_t).square().sum() + embeddings(pos_t).square().sum() +
                   embeddings(neg_t).square().sum()) / (2 * len(selected))
            loss = bpr + float(args["graph_reg"]) * reg
            if float(args["graph_cl_weight"]) > 0:
                _, views = propagate(perturb=True)
                start = views[max(0, len(views)-2)]
                end = views[-1]
                cl_u = contrastive(start, end, users_t)
                cl_i = contrastive(start, end, pos_t)
                loss = loss + float(args["graph_cl_weight"]) * (cl_u + cl_i)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
        log(f"Graph epoch {epoch+1}/{epochs}: loss={epoch_loss/num_batches:.5f}")
    embeddings.eval()
    with torch.no_grad():
        nodes, _ = propagate(perturb=False)
        user_array = nodes[:n_users].cpu().numpy().astype(np.float32)
        item_array = nodes[n_users:].cpu().numpy().astype(np.float32)
    del adj, embeddings, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"users": user_array, "items": item_array, "enabled": True}


def fit_retrievers(X, config, stage_dir, restore_dir, device):
    stage_dir = Path(stage_dir)
    pop = np.asarray(X.getnnz(axis=0), np.float32).ravel()
    fp = digest(X, config)
    model_path = stage_dir / (fp + ".pkl")
    restore = None if restore_dir is None else Path(restore_dir) / stage_dir.name / (fp + ".pkl")
    model, source = load_cached(model_path, restore)
    if model is not None:
        log(f"{stage_dir.name}: restored retrieval model from {source}")
        return model
    start = time.monotonic()
    log(f"{stage_dir.name}: fitting cosine/walk, EASE, spectral, and graph retrieval")
    neighbor = item_neighborhoods(X, pop, config["neighbor_k"])
    ease = fit_ease(X, pop, config["ease_core"], config["ease_ridge"], device)
    spectral = fit_spectral(X, pop, config["svd_dim"], config["svd_seed"])
    graph = train_graph_retriever(X, config, device, config["graph_seed"])
    model = {"cosine": neighbor["cosine"], "walk": neighbor["walk"],
             "ease": ease, "spectral": spectral, "graph": graph, "pop": pop}
    atomic_pickle(model_path, model)
    log(f"{stage_dir.name}: retrieval fitted in {time.monotonic()-start:.1f}s; checkpoint saved")
    return model


def score_batch(X, users, models):
    Z = X[users]
    pop = models["pop"]
    scores = {
        "cosine": np.asarray((Z @ models["cosine"]).toarray(), np.float32),
        "walk": np.asarray((Z @ models["walk"]).toarray(), np.float32),
    }
    core, B = models["ease"]["core"], models["ease"]["B"]
    ease = np.zeros((len(users), X.shape[1]), np.float32)
    if len(core):
        ease[:, core] = np.asarray(Z[:, core] @ B, np.float32)
    scores["ease"] = ease
    spec = models["spectral"]
    projected = (Z.multiply(spec["degree"][None, :]) @ spec["V"].T)
    scores["spectral"] = np.asarray(projected @ spec["V"], np.float32)
    if models["graph"]["enabled"]:
        scores["graph"] = np.asarray(models["graph"]["users"][users] @
                                     models["graph"]["items"].T, np.float32)
    else:
        scores["graph"] = np.zeros_like(scores["spectral"])
    return scores


def top_indices(scores, seen, n):
    scores[seen] = -np.inf
    if np.max(scores) <= 0 or not np.isfinite(np.max(scores)):
        return np.empty(0, np.int32)
    n = min(n, len(scores) - len(seen))
    if n <= 0:
        return np.empty(0, np.int32)
    selected = np.argpartition(-scores, n-1)[:n]
    selected = selected[np.lexsort((selected, -scores[selected]))]
    selected = selected[np.isfinite(scores[selected]) & (scores[selected] > 0)]
    return selected.astype(np.int32)


def build_features(X, users, models, width, top_per_model, batch_size):
    """Yield (user, candidates, float32 features) using only the visible graph."""
    pop = models["pop"]
    poptop = np.argsort(-pop, kind="stable")
    n_items = X.shape[1]
    for start in range(0, len(users), batch_size):
        chunk = users[start:start+batch_size]
        scores = score_batch(X, chunk, models)
        for j, user in enumerate(chunk):
            seen = X.indices[X.indptr[user]:X.indptr[user+1]]
            seen_set = set(seen.tolist())
            heads = {}
            channels = {}
            for name in MODEL_NAMES:
                s = scores[name][j].copy()
                heads[name] = top_indices(s, seen, top_per_model)
                channels[name] = s
            # The popularity fallback also serves users with no visible history.
            fallback = [int(i) for i in poptop if int(i) not in seen_set][:max(80, 20)]
            votes = {}
            for name in MODEL_NAMES:
                for rank, item in enumerate(heads[name]):
                    item = int(item)
                    votes[item] = votes.get(item, 0.0) + 1.0 / (32.0 + rank + 1)
            for rank, item in enumerate(fallback):
                votes[item] = votes.get(item, 0.0) + 0.25 / (32.0 + rank + 1)
            if len(votes) < 20:
                raise RuntimeError("Not enough unseen candidates")
            # Guarantee minimum exposure for every retrieval family before RRF filling.
            # This avoids discarding unique graph/long-tail discoveries too early.
            quota = min(80, max(20, width // (2 * len(MODEL_NAMES))))
            guaranteed = set()
            for name in MODEL_NAMES:
                guaranteed.update(map(int, heads[name][:quota]))
            guaranteed.update(fallback[:min(40, max(20, width // 16))])
            ranked_all = sorted(votes, key=lambda item: (-votes[item], -pop[item], item))
            ranked = [i for i in ranked_all if i in guaranteed]
            ranked += [i for i in ranked_all if i not in guaranteed][:max(0, width - len(ranked))]
            ranked = ranked[:width]
            cand = np.asarray(ranked, np.int32)
            n_features = 3 + 3 * len(MODEL_NAMES) + 2
            feats = np.zeros((len(cand), n_features), dtype=np.float32)
            feats[:, 0] = np.array([votes[int(i)] for i in cand], dtype=np.float32)
            feats[:, 1] = np.log1p(pop[cand])
            feats[:, 2] = np.log1p(len(seen))
            coverage = np.zeros(len(cand), dtype=np.float32)
            for k, name in enumerate(MODEL_NAMES):
                s = channels[name]
                vals = s[cand]
                vals = np.where(np.isfinite(vals), vals, 0.0)
                positive = s[np.isfinite(s) & (s > 0)]
                scale = float(np.max(positive)) if len(positive) else 1.0
                rank_map = {int(item): rank+1 for rank, item in enumerate(heads[name])}
                ranks = np.array([rank_map.get(int(i), 0) for i in cand], np.float32)
                coverage += (ranks > 0).astype(np.float32)
                offs = 3 + 3*k
                feats[:, offs] = np.clip(vals / max(scale, 1e-8), -5.0, 5.0)
                feats[:, offs+1] = np.sign(vals) * np.log1p(np.abs(vals))
                feats[:, offs+2] = np.where(ranks > 0, 1.0 / (10.0 + ranks), 0.0)
            feats[:, -2] = coverage
            feats[:, -1] = np.log1p(float(pop.sum())) - np.log1p(pop[cand])
            yield int(user), cand, feats


def collect_training(X, truth, users, model, args, label):
    user_rows, feat_rows, label_rows, cand_rows, rrf_rows, positive_counts = [], [], [], [], [], []
    hits = 0
    evaluated = 0
    for user, cand, feat in build_features(X, users, model, args.width,
                                            args.top_per_model, args.infer_batch):
        positives = truth.indices[truth.indptr[user]:truth.indptr[user+1]]
        if len(positives) == 0:
            continue
        labels = np.isin(cand, positives).astype(np.float32)
        hits += int(labels.sum())
        evaluated += len(positives)
        user_rows.append(user)
        positive_counts.append(int(len(positives)))
        feat_rows.append(feat)
        label_rows.append(labels)
        cand_rows.append(cand)
        rrf_rows.append(feat[:, 0].copy())
    if not feat_rows:
        raise RuntimeError("No ranking queries with held-out interactions")
    log(f"{label}: {len(user_rows)} queries, {hits}/{evaluated} candidate positives ({hits/max(evaluated,1):.2%})")
    return {"users": np.asarray(user_rows, np.int64), "features": feat_rows,
            "labels": label_rows, "candidates": cand_rows, "anchor": rrf_rows,
            "positive_counts": positive_counts,
            "candidate_recall": float(hits/max(evaluated, 1))}


def ndcg_at_20(candidates, scores, truth, users):
    numbers = []
    recalls = []
    for user, ids, sc in zip(users, candidates, scores):
        actual = truth.indices[truth.indptr[user]:truth.indptr[user+1]]
        if len(actual) == 0:
            continue
        # Stable tie-breaking follows the already stable candidate ordering.
        best = np.argsort(-np.asarray(sc), kind="stable")[:20]
        chosen = ids[best]
        relevant = np.isin(chosen, actual)
        numbers.append(float(np.dot(relevant, DISCOUNT[:len(relevant)]) / IDEAL[min(20, len(actual))]))
        recalls.append(float(relevant.sum()/len(actual)))
    return {"NDCG@20": float(np.mean(numbers)) if numbers else 0.0,
            "Recall@20": float(np.mean(recalls)) if recalls else 0.0,
            "users": int(len(numbers))}


def evaluate_popularity(X, truth, users):
    pop = np.asarray(X.getnnz(axis=0)).ravel()
    pref = np.argsort(-pop, kind="stable")
    proposed = []
    for user in users:
        seen = set(X.indices[X.indptr[user]:X.indptr[user+1]].tolist())
        proposed.append(np.asarray([i for i in pref if int(i) not in seen][:20], np.int32))
    return ndcg_at_20(proposed, [-np.arange(len(i), dtype=float) for i in proposed], truth, users)


def flatten_queries(data, selection):
    feats = [data["features"][int(i)] for i in selection]
    labels = [data["labels"][int(i)] for i in selection]
    features = np.concatenate(feats).astype(np.float32)
    y = np.concatenate(labels).astype(np.float32)
    sizes = np.asarray([len(t) for t in labels], np.uint32)
    return features, y, sizes


def train_ranker(oof, args, cache_dir, restore_dir):
    import xgboost as xgb
    path = cache_dir / "ranker.json"
    info_path = cache_dir / "ranker_metadata.json"
    other_path = None if restore_dir is None else restore_dir / "ranker.json"
    other_info = None if restore_dir is None else restore_dir / "ranker_metadata.json"
    if path.exists() and info_path.exists():
        booster = xgb.Booster(model_file=str(path))
        metadata = json.loads(info_path.read_text())
        log("Ranking checkpoint restored")
        return booster, metadata
    if other_path is not None and other_path.exists() and other_info.exists():
        booster = xgb.Booster(model_file=str(other_path))
        metadata = json.loads(other_info.read_text())
        log("Ranking checkpoint restored from a prior mounted run")
        return booster, metadata
    rng = np.random.default_rng(args.seed + 973)
    selected = rng.permutation(len(oof["users"]))
    # Split by user before excluding zero-positive pools from training.
    # The tuning split MUST retain zero-positive candidate queries.
    n_val = max(1, int(0.18 * len(selected)))
    val_idx = selected[:n_val]
    train_all = selected[n_val:]
    positive = np.asarray([v.sum() > 0 for v in oof["labels"]])
    train_idx = train_all[positive[train_all]]
    if len(train_idx) < 10:
        log("WARNING: too few useful queries for LambdaMART; using reciprocal-rank fusion")
        return None, {"method": "rrf", "positive_queries": int(positive.sum())}
    X_train, y_train, group_train = flatten_queries(oof, train_idx)
    X_val, y_val, group_val = flatten_queries(oof, val_idx)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtrain.set_group(group_train)
    dval.set_group(group_val)
    params = {
        "objective": "rank:ndcg", "disable_default_eval_metric": True, "tree_method": "hist",
        "max_depth": args.ranker_depth, "eta": args.ranker_lr,
        "min_child_weight": 8, "subsample": 0.85, "colsample_bytree": 0.9,
        "reg_lambda": 12.0, "reg_alpha": 0.1, "seed": args.seed,
        "nthread": args.threads,
    }
    log(f"Fitting LambdaMART: {len(train_idx)} train queries, {len(val_idx)} tuning queries")
    # Unlike XGBoost's built-in ndcg@20-, normalize each query by ALL
    # held-out positives, not only positives that survived candidate retrieval.
    # This makes tuning NDCG directly comparable in definition to outer NDCG.
    truth_counts = np.asarray([oof["positive_counts"][int(i)] for i in val_idx], np.int64)
    query_offsets = np.r_[0, np.cumsum(group_val.astype(np.int64))]

    def competition_metric(predictions, dmatrix):
        scores = []
        for q in range(len(group_val)):
            lo, hi = int(query_offsets[q]), int(query_offsets[q+1])
            relevance = y_val[lo:hi]
            order = np.argsort(-predictions[lo:hi], kind="stable")[:20]
            dcg = float(np.dot(relevance[order], DISCOUNT[:len(order)]))
            scores.append(dcg / IDEAL[min(20, int(truth_counts[q]))])
        return "competition_ndcg20", float(np.mean(scores))

    booster = xgb.train(params, dtrain, num_boost_round=args.ranker_rounds,
                        evals=[(dval, "tuning")], early_stopping_rounds=args.ranker_patience,
                        custom_metric=competition_metric, maximize=True,
                        verbose_eval=False)
    best_round = int(booster.best_iteration) + 1
    metadata = {"method": "xgboost_lambdamart", "best_round": best_round,
                "positive_queries": int(positive.sum()), "train_queries": int(len(train_idx)),
                "tuning_queries": int(len(val_idx)),
                "tuning_queries_without_positive_candidate": int((~positive[val_idx]).sum()),
                "tuning_candidate_positive_rate": float(positive[val_idx].mean()),
                "tuning_ndcg_at_20": float(booster.best_score),
                "tuning_metric": "NDCG@20 normalized by all per-user masked positives",
                "parameters": params}
    cache_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    save_json(info_path, metadata)
    log(f"LambdaMART: best round={best_round}, tuning NDCG@20={float(booster.best_score):.6f}")
    return booster, metadata


def predict_ranking(booster, feats, metadata):
    if booster is None:
        return [f[:, 0].copy() for f in feats]
    import xgboost as xgb
    scores = []
    best_round = int(metadata["best_round"])
    for start in range(0, len(feats), 128):
        batch = feats[start:start+128]
        sizes = [len(f) for f in batch]
        full = np.concatenate(batch, axis=0)
        predictions = booster.predict(xgb.DMatrix(full), iteration_range=(0, best_round))
        cut = np.cumsum(sizes)[:-1]
        scores.extend(np.split(predictions, cut))
    return scores


def score_outer(visible, truth, users, model, booster, metadata, args):
    base_scores, new_scores = [], []
    ranked_ids = []
    batch_feas = []
    holder = []
    total_hits = 0
    per_channel_hits = {name: 0 for name in MODEL_NAMES}
    segments = {"history_0_4": [], "history_5_14": [], "history_15_plus": []}
    for user, cand, features in build_features(visible, users, model, args.width,
                                               args.top_per_model, args.infer_batch):
        ranked_ids.append(cand)
        base_scores.append(features[:, 0])
        batch_feas.append(features)
        truth_ids = truth.indices[truth.indptr[user]:truth.indptr[user+1]]
        total_hits += int(np.isin(cand, truth_ids).sum())
        for k, name in enumerate(MODEL_NAMES):
            channel_rank = features[:, 3 + 3*k + 2]
            included = channel_rank > 0
            per_channel_hits[name] += int(np.isin(cand[included], truth_ids).sum())
        history_size = int(visible.indptr[user+1] - visible.indptr[user])
        seg = "history_0_4" if history_size <= 4 else ("history_5_14" if history_size <= 14 else "history_15_plus")
        segments[seg].append(len(ranked_ids)-1)
        if len(batch_feas) >= 128:
            new_scores.extend(predict_ranking(booster, batch_feas, metadata))
            batch_feas.clear()
    if batch_feas:
        new_scores.extend(predict_ranking(booster, batch_feas, metadata))
    anchor = ndcg_at_20(ranked_ids, base_scores, truth, users)
    ranked = ndcg_at_20(ranked_ids, new_scores, truth, users)
    num_positives = int(truth[users].nnz)
    coverage = {"hits_in_pool": total_hits,
                "total_positives": num_positives,
                "candidate_recall": total_hits / max(num_positives, 1),
                "per_channel_hits_in_fused_pool": per_channel_hits,
                "per_channel_recall_in_fused_pool": {
                    name: value / max(num_positives, 1)
                    for name, value in per_channel_hits.items()}}
    coverage["history_segments"] = {}
    for key, positions in segments.items():
        if positions:
            index = np.asarray(positions, dtype=np.int64)
            coverage["history_segments"][key] = ndcg_at_20(
                [ranked_ids[i] for i in index], [new_scores[i] for i in index],
                truth, users[index])
    return anchor, ranked, coverage


def write_submission(visible, item_ids, sample, target_indices, model, booster, metadata, args, output):
    import csv
    path = output / "submission_v004.csv"
    tmp = output / "submission_v004.csv.tmp"
    rows = 0
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["UserID", "item_list"])
        for start in range(0, len(target_indices), args.infer_batch):
            users = target_indices[start:start+args.infer_batch]
            batch = list(build_features(visible, users, model, args.width,
                                        args.top_per_model, args.infer_batch))
            scores = predict_ranking(booster, [f for _, _, f in batch], metadata)
            for j, ((user, candidates, _), predictions) in enumerate(zip(batch, scores)):
                ranking = np.argsort(-predictions, kind="stable")[:20]
                rec = candidates[ranking]
                if len(rec) != 20 or len(set(rec.tolist())) != 20:
                    raise AssertionError("Submission must contain 20 unique items")
                seen = visible.indices[visible.indptr[user]:visible.indptr[user+1]]
                if np.isin(rec, seen).any():
                    raise AssertionError("Submission contains an observed item")
                writer.writerow([sample.UserID.iloc[start+j],
                                 " ".join(str(item_ids[int(i)]) for i in rec)])
                rows += 1
            if start == 0 or (start // args.infer_batch) % 25 == 0:
                log(f"Submission inference: {min(start+len(users), len(target_indices))}/{len(target_indices)} users")
    os.replace(tmp, path)
    if rows != len(sample):
        raise AssertionError("Submission missing users")
    return {"path": str(path), "users": rows, "items_per_user": 20}


def make_plot(results, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = ["Popularity", "RRF retrieval", "LambdaMART"]
        values = [results[name]["NDCG@20"] for name in ("popularity", "rrf", "ranker")]
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(labels, values)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value, f"{value:.5f}", ha="center", va="bottom")
        ax.set_ylim(0, max(values)*1.20 if max(values) else 1.0)
        ax.set_ylabel("NDCG@20")
        ax.set_title("V004 Outer Validation (Global 20% Holdout)")
        fig.tight_layout()
        path = output / "v004_validation.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return str(path)
    except (ImportError, OSError) as exc:
        log(f"Plot skipped: {exc}")
        return None


def prepare_ranker(source, args, cfg, cache_dir, restore, device):
    """Independently construct cross-fitted ranker data for a given graph."""
    oof_path = cache_dir / "oof_features.pkl"
    alternate_oof = None if restore is None else restore / "oof_features.pkl"
    oof, oof_source = load_cached(oof_path, alternate_oof)
    if oof is None:
        oof_parts = []
        for fold, visible, withheld, users in oof_splits(source, args.oof_folds,
                                                         args.seed + 19, args.oof_users):
            model = fit_retrievers(visible, cfg, cache_dir / f"oof{fold}",
                                   None if restore is None else restore,
                                   device)
            batch = collect_training(visible, withheld, users, model, args, f"OOF {fold+1}/{args.oof_folds}")
            oof_parts.append(batch)
            del model
        oof = {key: sum((list(part[key]) if isinstance(part[key], list)
                         else list(part[key]) for part in oof_parts), [])
               for key in ("users", "features", "labels", "candidates", "anchor", "positive_counts")}
        oof["users"] = np.asarray(oof["users"], np.int64)
        atomic_pickle(oof_path, oof)
        log(f"OOF features saved for {len(oof['users'])} users")
    else:
        log(f"Restored {len(oof['users'])} OOF queries from {oof_source}")
    booster, ranker_info = train_ranker(oof, args, cache_dir, restore)
    del oof
    return booster, ranker_info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--validation-seed", type=int, default=106139,
                        help="Historic R10 global outer-split seed for comparable validation")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ease-core", type=int, default=4500)
    parser.add_argument("--ease-ridge", type=float, default=75.0)
    parser.add_argument("--neighbor-k", type=int, default=320)
    parser.add_argument("--svd-dim", type=int, default=160)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--top-per-model", type=int, default=240)
    parser.add_argument("--infer-batch", type=int, default=64)
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument("--oof-users", type=int, default=9000)
    parser.add_argument("--no-refit-ranker-full", action="store_true",
                        help="Skip separate full-data OOF ranker training in both mode")
    parser.add_argument("--graph-epochs", type=int, default=6)
    parser.add_argument("--graph-dim", type=int, default=64)
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--graph-batch", type=int, default=16384)
    parser.add_argument("--graph-lr", type=float, default=0.002)
    parser.add_argument("--graph-reg", type=float, default=0.0001)
    parser.add_argument("--graph-noise", type=float, default=0.1)
    parser.add_argument("--graph-temperature", type=float, default=0.2)
    parser.add_argument("--graph-cl-weight", type=float, default=0.02)
    parser.add_argument("--ranker-rounds", type=int, default=450)
    parser.add_argument("--ranker-depth", type=int, default=5)
    parser.add_argument("--ranker-lr", type=float, default=0.045)
    parser.add_argument("--ranker-patience", type=int, default=40)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-tqdm", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=80,
                        help="Accepted for runner compatibility; checkpointing is stage-based")
    args = parser.parse_args(argv)
    if args.width < 20 or args.top_per_model < 20 or args.oof_folds < 2 or args.graph_layers < 1:
        parser.error("Require width >= 20, top-per-model >= 20, and at least 2 OOF folds")
    import xgboost as xgb
    import torch
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    X, item_ids, sample, target_users, root = read_data(args.data)
    cfg = {"ease_core": args.ease_core, "ease_ridge": args.ease_ridge,
           "neighbor_k": args.neighbor_k, "svd_dim": args.svd_dim,
           "svd_seed": args.seed + 20,
           "graph_seed": args.seed + 41, "graph_epochs": args.graph_epochs,
           "graph_dim": args.graph_dim, "graph_layers": args.graph_layers,
           "graph_batch": args.graph_batch, "graph_lr": args.graph_lr,
           "graph_reg": args.graph_reg, "graph_noise": args.graph_noise,
           "graph_temperature": args.graph_temperature,
           "graph_cl_weight": args.graph_cl_weight}
    training_base = "outer_development" if args.mode in ("validate", "both") else "full_interactions"
    stage_key = digest(X, training_base, args.seed, args.validation_seed, cfg,
                       args.oof_folds, args.oof_users, args.width,
                       args.top_per_model, args.ranker_rounds,
                       args.ranker_depth, args.ranker_lr, args.ranker_patience)
    ckpt_base = Path(args.checkpoint_dir) if args.checkpoint_dir else output.parent / "recsys_checkpoints"
    cache_dir = ckpt_base / ("v004_" + stage_key)
    if args.no_resume:
        cache_dir = cache_dir / ("fresh_" + digest(time.time()))
    cache_dir.mkdir(parents=True, exist_ok=True)
    restore = None
    if not args.no_resume and args.resume_from not in ("auto", "none"):
        candidate = Path(args.resume_from)
        restore = (candidate / ("v004_" + stage_key)) if (candidate / ("v004_" + stage_key)).is_dir() else candidate
        if not restore.is_dir():
            raise FileNotFoundError(f"Missing resume directory: {restore}")
    log(f"Independent hybrid | users={X.shape[0]} items={X.shape[1]} interactions={X.nnz}")
    log(f"Mode={args.mode} | device={device} | data={root} | output={output}")
    log(f"Outer split: global 20%, seed={args.validation_seed} | cache={cache_dir}")
    start = time.monotonic()
    report = {"version": VERSION, "architecture": "Sparse retrieval + LightGCN contrastive graph + LambdaMART",
              "input_folder": str(root), "device": device, "seed": args.seed,
              "users": int(X.shape[0]), "items": int(X.shape[1]), "interactions": int(X.nnz),
              "hyperparameters": vars(args), "data_sha256_prefix": digest(X),
              "protocol": {"outer": "Global 20% edge mask, R10-compatible seed",
                           "validation_seed": args.validation_seed,
                           "population": "Competition target users with at least one held-out interaction",
                           "oof": "Disjoint user-block masked positives; independent retrieval fit per fold",
                           "ranker_tuning": "Reserved OOF users including candidate-negative queries; custom full-truth NDCG@20",
                           "submission_fit": "Separate full-data OOF ranker in both mode unless explicitly disabled"}}
    base, outer_truth = (outer_split(X, args.validation_seed)
                         if args.mode in ("validate", "both") else (X, None))
    booster, ranker_info = prepare_ranker(base, args, cfg, cache_dir, restore, device)
    report["ranker"] = ranker_info
    if outer_truth is not None:
        users = np.intersect1d(target_users, np.flatnonzero(np.diff(outer_truth.indptr) > 0))
        model = fit_retrievers(base, cfg, cache_dir / "outer", restore, device)
        popularity = evaluate_popularity(base, outer_truth, users)
        rrf, ranked, coverage = score_outer(base, outer_truth, users, model, booster, ranker_info, args)
        log(f"Outer target users={len(users)} | popularity={popularity['NDCG@20']:.6f} "
            f"RRF={rrf['NDCG@20']:.6f} LambdaMART={ranked['NDCG@20']:.6f}")
        report["validation"] = {"popularity": popularity, "RRF": rrf,
                                "V004": ranked, "candidate_coverage": coverage,
                                "target": 0.17, "historical_reference": 0.156090}
        plot = make_plot({"popularity": popularity, "rrf": rrf, "ranker": ranked}, output)
        report["validation_plot"] = plot
        del model
    if args.mode in ("submit", "both"):
        submission_booster, submission_info_ranker = booster, ranker_info
        submission_cache, submission_restore = cache_dir, restore
        if args.mode == "both" and not args.no_refit_ranker_full:
            # The full-data retriever has different item statistics. Rebuild OOF
            # ranking features from full data to avoid training-serving mismatch.
            full_key = digest(X, "full_interactions", args.seed, args.validation_seed, cfg,
                              args.oof_folds, args.oof_users, args.width,
                              args.top_per_model, args.ranker_rounds,
                              args.ranker_depth, args.ranker_lr, args.ranker_patience)
            submission_cache = ckpt_base / ("v004_" + full_key)
            submission_cache.mkdir(parents=True, exist_ok=True)
            submission_restore = None
            log("Training a separate full-data OOF ranker for submission consistency")
            submission_booster, submission_info_ranker = prepare_ranker(
                X, args, cfg, submission_cache, submission_restore, device)
            report["submission_ranker"] = submission_info_ranker
        model = fit_retrievers(X, cfg, submission_cache / "full", submission_restore, device)
        submission_info = write_submission(X, item_ids, sample, target_users,
                                           model, submission_booster, submission_info_ranker, args, output)
        log(f"Submission complete: {submission_info['path']}; users={submission_info['users']}")
        report["submission"] = submission_info
    report["elapsed_seconds"] = round(time.monotonic() - start, 2)
    report["checkpoint_dir"] = str(cache_dir)
    save_json(output / "v004_metrics.json", report)
    log(f"DONE in {report['elapsed_seconds']}s | metrics={output/'v004_metrics.json'}")
    return report


if __name__ == "__main__":
    main()
