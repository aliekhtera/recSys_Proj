#!/usr/bin/env python3
"""V006: retrieval-first collaborative graph recommender for the Polimi task.

The script is intentionally independent of historical R10/R17/R21 artifacts.
It benchmarks complementary retrieval channels, reports candidate ceilings and
ablations, trains a LightGCL-style graph model with SVD contrastive views, and
writes a competition-format submission in submit/both mode.

Expected input files:
  data_train.csv
  data_target_users_test.csv
  alg_sample_submission.csv

All identifiers in the submission are original competition identifiers.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.extmath import randomized_svd
from tqdm.auto import tqdm

VERSION = "V006"
DISCOUNT = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
HISTORICAL_R21_REFERENCE = 0.15609


def log(message: str) -> None:
    print(f"[V006] {message}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def find_input_dir(preferred: Path) -> Path:
    names = ("data_train.csv", "data_target_users_test.csv", "alg_sample_submission.csv")
    def complete(folder: Path) -> bool:
        return all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in names)
    if complete(preferred):
        return preferred
    roots = [Path("/kaggle/input"), Path("/mnt/data")]
    candidates = set()
    for root in roots:
        if root.exists():
            for name in names:
                candidates.update(p.parent for p in root.rglob(name))
    valid = sorted({p.resolve() for p in candidates if complete(p)}, key=str)
    official = [p for p in valid if p.name == "recommender-systems-2026-competition-polimi"]
    if len(official) == 1:
        return official[0]
    if len(valid) == 1:
        return valid[0]
    raise FileNotFoundError(
        f"Could not identify one complete competition input directory. Preferred={preferred}; candidates={valid}"
    )


def load_data(data_dir: Path):
    train_path = data_dir / "data_train.csv"
    frame = pd.read_csv(train_path, usecols=["UserID", "ItemID"])
    target = pd.read_csv(data_dir / "data_target_users_test.csv", usecols=["UserID"])["UserID"]
    sample = pd.read_csv(data_dir / "alg_sample_submission.csv", dtype={"UserID": str})
    if list(sample.columns) != ["UserID", "item_list"]:
        raise ValueError(f"Unexpected sample submission columns: {list(sample.columns)}")
    if sample["UserID"].duplicated().any() or target.duplicated().any():
        raise ValueError("Duplicate target users found")
    if set(target.astype(str)) != set(sample["UserID"].astype(str)):
        raise ValueError("Target users and sample submission users differ")
    if frame.isna().any().any() or target.isna().any():
        raise ValueError("Null identifiers are not supported")
    frame = frame.drop_duplicates(["UserID", "ItemID"]).reset_index(drop=True)
    user_ids = np.union1d(frame["UserID"].to_numpy(), target.to_numpy())
    item_ids = np.unique(frame["ItemID"].to_numpy())
    rows = np.searchsorted(user_ids, frame["UserID"].to_numpy())
    cols = np.searchsorted(item_ids, frame["ItemID"].to_numpy())
    x = sp.csr_matrix(
        (np.ones(len(frame), dtype=np.float32), (rows, cols)),
        shape=(len(user_ids), len(item_ids)), dtype=np.float32,
    )
    x.sum_duplicates()
    x.data[:] = 1.0
    x.sort_indices()
    target_idx = np.searchsorted(user_ids, target.to_numpy())
    if len(target_idx) != len(sample):
        raise ValueError("Target/sample length mismatch")
    return x, user_ids, item_ids, target_idx, sample, train_path


def global_holdout(x: sp.csr_matrix, validation_seed: int, fraction: float = 0.20):
    """Global edge holdout while retaining at least one train edge per user."""
    rng = np.random.default_rng(validation_seed)
    mask = np.zeros(x.nnz, dtype=bool)
    n_holdout = int(round(fraction * x.nnz))
    mask[rng.permutation(x.nnz)[:n_holdout]] = True
    degrees = np.diff(x.indptr)
    for u, degree in enumerate(degrees):
        if degree <= 1:
            mask[x.indptr[u]:x.indptr[u + 1]] = False
        elif mask[x.indptr[u]:x.indptr[u + 1]].all():
            j = int(rng.integers(x.indptr[u], x.indptr[u + 1]))
            mask[j] = False
    rows = np.repeat(np.arange(x.shape[0], dtype=np.int32), degrees)
    train = sp.csr_matrix(
        (x.data[~mask], (rows[~mask], x.indices[~mask])), shape=x.shape, dtype=np.float32
    )
    valid = sp.csr_matrix(
        (x.data[mask], (rows[mask], x.indices[mask])), shape=x.shape, dtype=np.float32
    )
    train.sort_indices(); valid.sort_indices()
    if train.multiply(valid).nnz or train.nnz + valid.nnz != x.nnz:
        raise RuntimeError("Invalid train/validation edge partition")
    return train, valid


def evaluate_lists(candidate_ids: np.ndarray, truth: sp.csr_matrix, users: np.ndarray, k: int = 20):
    discounts = DISCOUNT[:k]
    ndcgs, recalls = [], []
    positives_total = hits_total = 0
    for row, u in enumerate(users):
        start, end = truth.indptr[u], truth.indptr[u + 1]
        positives = truth.indices[start:end]
        if len(positives) == 0:
            continue
        recs = candidate_ids[row, :k]
        hit = np.isin(recs, positives, assume_unique=False)
        n_hits = int(hit.sum())
        idcg = discounts[:min(k, len(positives))].sum()
        ndcgs.append(float(np.dot(hit.astype(np.float64), discounts) / idcg))
        recalls.append(n_hits / float(len(positives)))
        positives_total += len(positives)
        hits_total += n_hits
    if not ndcgs:
        return {"NDCG@20": 0.0, "Recall@20": 0.0, "users": 0, "positives": 0}
    return {
        "NDCG@20": float(np.mean(ndcgs)),
        "Recall@20": float(np.mean(recalls)),
        "users": int(len(ndcgs)),
        "positives": int(positives_total),
        "hits_at_20": int(hits_total),
    }


def candidate_recall(candidate_ids: np.ndarray, truth: sp.csr_matrix, users: np.ndarray, cutoff: int):
    hits = total = 0
    for row, u in enumerate(users):
        a, b = truth.indptr[u], truth.indptr[u + 1]
        positives = truth.indices[a:b]
        if len(positives):
            total += len(positives)
            hits += int(np.isin(candidate_ids[row, :cutoff], positives).sum())
    return float(hits / total) if total else 0.0


def segment_metrics(candidate_ids: np.ndarray, truth: sp.csr_matrix, users: np.ndarray, train: sp.csr_matrix):
    history = np.asarray(train[users].getnnz(axis=1)).ravel()
    result = {}
    masks = {
        "history_1_4": (history >= 1) & (history <= 4),
        "history_5_14": (history >= 5) & (history <= 14),
        "history_15_plus": history >= 15,
    }
    for name, mask in masks.items():
        if mask.any():
            result[name] = evaluate_lists(candidate_ids[mask], truth, users[mask])
    return result


def prune_rows(matrix: sp.csr_matrix, topk: int) -> sp.csr_matrix:
    matrix = matrix.tocsr()
    out_rows, out_cols, out_data = [], [], []
    for r in range(matrix.shape[0]):
        a, b = matrix.indptr[r], matrix.indptr[r + 1]
        if a == b:
            continue
        cols, vals = matrix.indices[a:b], matrix.data[a:b]
        keep = np.arange(len(vals)) if len(vals) <= topk else np.argpartition(vals, -topk)[-topk:]
        keep = keep[np.argsort(vals[keep])[::-1]]
        out_rows.extend([r] * len(keep))
        out_cols.extend(cols[keep].tolist())
        out_data.extend(vals[keep].astype(np.float32).tolist())
    out = sp.csr_matrix((out_data, (out_rows, out_cols)), shape=matrix.shape, dtype=np.float32)
    out.sort_indices()
    return out


def sparse_topk_scores(scores: sp.csr_matrix, train: sp.csr_matrix, users: np.ndarray, topk: int):
    ids = np.full((len(users), topk), -1, dtype=np.int32)
    vals = np.full((len(users), topk), -np.inf, dtype=np.float32)
    for r, u in enumerate(users):
        a, b = scores.indptr[r], scores.indptr[r + 1]
        if a == b:
            continue
        cols, data = scores.indices[a:b], scores.data[a:b]
        seen = train.indices[train.indptr[u]:train.indptr[u + 1]]
        keep_mask = ~np.isin(cols, seen)
        cols, data = cols[keep_mask], data[keep_mask]
        if not len(cols):
            continue
        take = min(topk, len(cols))
        sel = np.argpartition(data, -take)[-take:] if len(data) > take else np.arange(len(data))
        sel = sel[np.argsort(data[sel])[::-1]]
        ids[r, :take] = cols[sel].astype(np.int32)
        vals[r, :take] = data[sel].astype(np.float32)
    return ids, vals


def build_rp3(train: sp.csr_matrix, topk: int, alpha: float = 0.65, beta: float = 0.30):
    log("Building RP3beta item transition matrix")
    user_deg = np.maximum(np.asarray(train.sum(axis=1)).ravel(), 1.0)
    item_deg = np.maximum(np.asarray(train.sum(axis=0)).ravel(), 1.0)
    p_ui = sp.diags(1.0 / user_deg) @ train
    p_iu = sp.diags(1.0 / item_deg) @ train.T
    walk = (p_iu @ p_ui).tocsr()
    walk = walk @ sp.diags(np.power(item_deg, -beta))
    walk.setdiag(0); walk.eliminate_zeros()
    walk = prune_rows(walk, topk)
    return walk


def build_bm25(train: sp.csr_matrix, topk: int, k1: float = 1.2, b: float = 0.75):
    log("Building BM25 item-item similarity")
    x = train.tocsr().astype(np.float32)
    n_users = x.shape[0]
    df = np.asarray(x.sum(axis=0)).ravel()
    idf = np.log(1.0 + (n_users - df + 0.5) / (df + 0.5))
    lengths = np.asarray(x.sum(axis=1)).ravel()
    avg_len = max(float(lengths.mean()), 1.0)
    weighted = x.copy()
    for u in range(x.shape[0]):
        a, z = x.indptr[u], x.indptr[u + 1]
        if a == z:
            continue
        norm = k1 * (1.0 - b + b * lengths[u] / avg_len)
        weighted.data[a:z] = idf[x.indices[a:z]] * ((k1 + 1.0) / (1.0 + norm))
    gram = (weighted.T @ weighted).tocsr()
    gram.setdiag(0); gram.eliminate_zeros()
    norms = np.sqrt(np.maximum(np.asarray(gram.power(2).sum(axis=1)).ravel(), 1e-12))
    sim = (sp.diags(1.0 / norms) @ gram).tocsr()
    return prune_rows(sim, topk)


def build_userknn(train: sp.csr_matrix, topk: int = 200):
    log("Building user-user cosine neighborhood")
    gram = (train @ train.T).tocsr().astype(np.float32)
    gram.setdiag(0); gram.eliminate_zeros()
    norms = np.sqrt(np.maximum(np.asarray(train.getnnz(axis=1)).ravel(), 1.0))
    sim = (sp.diags(1.0 / norms) @ gram @ sp.diags(1.0 / norms)).tocsr()
    return prune_rows(sim, topk)


def sparse_channels(train: sp.csr_matrix, users: np.ndarray, topk: int, args):
    channels = {}
    rp3 = build_rp3(train, topk=max(args.neighbor_k, topk), alpha=args.rp3_alpha, beta=args.rp3_beta)
    rp3_scores = (train[users] @ rp3).tocsr()
    channels["rp3beta"] = sparse_topk_scores(rp3_scores, train, users, topk)
    del rp3, rp3_scores; gc.collect()

    bm25 = build_bm25(train, topk=max(args.neighbor_k, topk))
    bm25_scores = (train[users] @ bm25).tocsr()
    channels["bm25_itemknn"] = sparse_topk_scores(bm25_scores, train, users, topk)
    del bm25, bm25_scores; gc.collect()

    user_sim = build_userknn(train, topk=args.user_knn_k)
    user_scores = (user_sim[users] @ train).tocsr()
    channels["userknn"] = sparse_topk_scores(user_scores, train, users, topk)
    del user_sim, user_scores; gc.collect()
    return channels


def dense_topk(user_factors: np.ndarray, item_factors: np.ndarray, train: sp.csr_matrix,
               users: np.ndarray, topk: int, batch_size: int, device: torch.device,
               desc: str, disable: bool = False):
    ids = np.full((len(users), topk), -1, dtype=np.int32)
    vals = np.full((len(users), topk), -np.inf, dtype=np.float32)
    item_t = torch.as_tensor(item_factors, dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in tqdm(range(0, len(users), batch_size), desc=desc, unit="batch", leave=False, disable=disable):
            batch_users = users[start:start + batch_size]
            uf = torch.as_tensor(user_factors[batch_users], dtype=torch.float32, device=device)
            scores = uf @ item_t.T
            for j, u in enumerate(batch_users):
                seen = train.indices[train.indptr[u]:train.indptr[u + 1]]
                if len(seen):
                    scores[j, torch.as_tensor(seen, dtype=torch.long, device=device)] = -torch.inf
            k = min(topk, scores.shape[1])
            v, ix = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)
            ids[start:start + len(batch_users), :k] = ix.cpu().numpy().astype(np.int32)
            vals[start:start + len(batch_users), :k] = v.cpu().numpy().astype(np.float32)
    return ids, vals


class LightGCL(nn.Module):
    def __init__(self, n_users: int, n_items: int, factors: int):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, factors)
        self.item_embedding = nn.Embedding(n_items, factors)
        nn.init.normal_(self.user_embedding.weight, std=0.08)
        nn.init.normal_(self.item_embedding.weight, std=0.08)

    def propagate(self, adjacency: torch.Tensor, layers: int):
        initial = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_layers = [initial]
        current = initial
        for _ in range(layers):
            current = torch.sparse.mm(adjacency, current)
            all_layers.append(current)
        return torch.stack(all_layers, dim=0).mean(dim=0)


def normalized_bipartite_adjacency(train: sp.csr_matrix, device: torch.device):
    n_users, n_items = train.shape
    coo = train.tocoo()
    rows = np.concatenate([coo.row, coo.col + n_users]).astype(np.int64)
    cols = np.concatenate([coo.col + n_users, coo.row]).astype(np.int64)
    deg = np.asarray(train.sum(axis=1)).ravel().tolist() + np.asarray(train.sum(axis=0)).ravel().tolist()
    deg = np.maximum(np.asarray(deg, dtype=np.float32), 1.0)
    values = (1.0 / np.sqrt(deg[rows] * deg[cols])).astype(np.float32)
    indices = torch.as_tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
    vals = torch.as_tensor(values, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, vals, (n_users + n_items, n_users + n_items), device=device).coalesce()


def sample_negatives(train: sp.csr_matrix, pos_users: np.ndarray, n_items: int,
                     rng: np.random.Generator, seen_sets: List[set]):
    neg = rng.integers(0, n_items, size=len(pos_users), dtype=np.int64)
    bad = np.fromiter((int(neg[j]) in seen_sets[int(u)] for j, u in enumerate(pos_users)),
                      dtype=bool, count=len(pos_users))
    rounds = 0
    while bad.any() and rounds < 20:
        neg[bad] = rng.integers(0, n_items, size=int(bad.sum()), dtype=np.int64)
        bad = np.fromiter((int(neg[j]) in seen_sets[int(pos_users[j])] for j in range(len(neg))),
                          dtype=bool, count=len(neg))
        rounds += 1
    if bad.any():
        # Extremely dense users are rare; sample from their complement explicitly.
        for j in np.flatnonzero(bad):
            u = int(pos_users[j])
            candidates = np.setdiff1d(np.arange(n_items), np.fromiter(seen_sets[u], dtype=np.int64), assume_unique=False)
            if not len(candidates):
                neg[j] = int(rng.integers(0, n_items))
            else:
                neg[j] = int(rng.choice(candidates))
    return neg


def svd_global_view(train: sp.csr_matrix, factors: int, seed: int):
    rank = min(factors, min(train.shape) - 1)
    log(f"Computing normalized SVD global view | rank={rank}")
    du = np.maximum(np.asarray(train.sum(axis=1)).ravel(), 1.0)
    di = np.maximum(np.asarray(train.sum(axis=0)).ravel(), 1.0)
    normalized = (sp.diags(1.0 / np.sqrt(du)) @ train @ sp.diags(1.0 / np.sqrt(di))).tocsr()
    u, s, vt = randomized_svd(normalized, n_components=rank, n_iter=5, random_state=seed)
    root = np.sqrt(np.maximum(s, 1e-8)).astype(np.float32)
    user = (u * root[None, :]).astype(np.float32)
    item = (vt.T * root[None, :]).astype(np.float32)
    return user, item


def contrastive_loss(local: torch.Tensor, global_view: torch.Tensor, temperature: float):
    local = F.normalize(local, dim=-1)
    global_view = F.normalize(global_view, dim=-1)
    logits = (local @ global_view.T) / temperature
    labels = torch.arange(len(local), device=local.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def save_checkpoint(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_lightgcl(train: sp.csr_matrix, eval_truth: Optional[sp.csr_matrix], eval_users: Optional[np.ndarray],
                   args, device: torch.device, checkpoint_dir: Path, fingerprint: str,
                   epochs: int, validate: bool, resume: bool = True):
    n_users, n_items = train.shape
    factors = args.factors
    adjacency = normalized_bipartite_adjacency(train, device)
    global_user, global_item = svd_global_view(train, factors, args.seed + 11)
    global_user_t = torch.as_tensor(global_user, dtype=torch.float32, device=device)
    global_item_t = torch.as_tensor(global_item, dtype=torch.float32, device=device)
    model = LightGCL(n_users, n_items, factors).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed + 29)
    pos_u, pos_i = train.nonzero()
    pos_u = pos_u.astype(np.int64); pos_i = pos_i.astype(np.int64)
    seen_sets = [set(train.indices[train.indptr[u]:train.indptr[u + 1]].tolist()) for u in range(n_users)]
    history = []
    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    start_epoch = 1
    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best.pt"
    if resume and args.resume_from == "auto" and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state.get("fingerprint") == fingerprint:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history = state.get("history", [])
            best_score = float(state.get("best_score", -1.0))
            best_epoch = int(state.get("best_epoch", 0))
            bad_epochs = int(state.get("bad_epochs", 0))
            start_epoch = int(state.get("epoch", 0)) + 1
            log(f"Resuming LightGCL from epoch {start_epoch - 1}; best_epoch={best_epoch}")
        else:
            log("Checkpoint fingerprint mismatch; starting a fresh LightGCL fit")
    if start_epoch > epochs and best_path.is_file():
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        return model, history, int(best.get("best_epoch", best_epoch or epochs))

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        final = model.propagate(adjacency, args.layers)
        neg_i = sample_negatives(train, pos_u, n_items, rng, seen_sets)
        order = rng.permutation(len(pos_u))
        total_loss = 0.0
        n_batches = math.ceil(len(order) / args.batch_size)
        cl_users = rng.choice(n_users, size=min(args.cl_batch, n_users), replace=False)
        cl_items = rng.choice(n_items, size=min(args.cl_batch, n_items), replace=False)
        cl = contrastive_loss(final[torch.as_tensor(cl_users, device=device)],
                              global_user_t[torch.as_tensor(cl_users, device=device)], args.temperature)
        cl = cl + contrastive_loss(final[n_users + torch.as_tensor(cl_items, device=device)],
                                   global_item_t[torch.as_tensor(cl_items, device=device)], args.temperature)
        progress = tqdm(range(n_batches), desc=f"LIGHTGCL {epoch:02d}/{epochs:02d}", unit="batch", leave=False, disable=args.no_tqdm)
        for batch_no in progress:
            ix = order[batch_no * args.batch_size:(batch_no + 1) * args.batch_size]
            u = torch.as_tensor(pos_u[ix], dtype=torch.long, device=device)
            p = torch.as_tensor(pos_i[ix] + n_users, dtype=torch.long, device=device)
            n = torch.as_tensor(neg_i[ix] + n_users, dtype=torch.long, device=device)
            ue, pe, ne = final[u], final[p], final[n]
            pos_score = (ue * pe).sum(-1)
            neg_score = (ue * ne).sum(-1)
            bpr = F.softplus(neg_score - pos_score).mean()
            raw_reg = (model.user_embedding(u).pow(2).sum(-1).mean()
                       + model.item_embedding(p - n_users).pow(2).sum(-1).mean()
                       + model.item_embedding(n - n_users).pow(2).sum(-1).mean())
            batch_weight = len(ix) / float(len(order))
            loss = (bpr + args.reg * raw_reg) * batch_weight
            if batch_no == 0:
                loss = loss + args.cl_weight * cl
            retain = batch_no < n_batches - 1
            loss.backward(retain_graph=retain)
            total_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        train_loss = total_loss / max(n_batches, 1)
        val_metrics = None
        if validate and eval_truth is not None and eval_users is not None:
            model.eval()
            with torch.no_grad():
                emb = model.propagate(adjacency, args.layers).detach().cpu().numpy()
            rec_ids, _ = dense_topk(emb[:n_users], emb[n_users:], train, eval_users,
                                    args.topk, args.infer_batch, device, f"LIGHTGCL-VAL {epoch:02d}", args.no_tqdm)
            val_metrics = evaluate_lists(rec_ids, eval_truth, eval_users)
            score = val_metrics["NDCG@20"]
            improved = score > best_score + args.min_delta
            if improved:
                best_score = score
                best_epoch = epoch
                bad_epochs = 0
                save_checkpoint(best_path, {
                    "fingerprint": fingerprint, "model": model.state_dict(), "epoch": epoch,
                    "best_epoch": best_epoch, "best_score": best_score,
                })
            else:
                bad_epochs += 1
            history.append({"epoch": epoch, "train_loss": train_loss,
                            "NDCG@20": score, "Recall@20": val_metrics["Recall@20"],
                            "best_NDCG@20": best_score, "bad_epochs": bad_epochs})
            log(f"LightGCL epoch={epoch} loss={train_loss:.5f} NDCG@20={score:.6f} "
                f"Recall@20={val_metrics['Recall@20']:.6f} best={best_score:.6f}")
        else:
            history.append({"epoch": epoch, "train_loss": train_loss})
            log(f"LightGCL epoch={epoch} loss={train_loss:.5f}")
        save_checkpoint(last_path, {
            "fingerprint": fingerprint, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch,
            "bad_epochs": bad_epochs, "history": history,
        })
        json_write(checkpoint_dir / "history.json", {"history": history, "best_epoch": best_epoch,
                                                       "best_score": best_score})
        if validate and bad_epochs >= args.patience and epoch >= args.min_epochs:
            log(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}")
            break
        del final
        gc.collect()
    if validate and best_path.is_file():
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        best_epoch = int(best.get("best_epoch", best_epoch))
    else:
        best_epoch = int(history[-1]["epoch"]) if history else epochs
        save_checkpoint(best_path, {"fingerprint": fingerprint, "model": model.state_dict(),
                                    "epoch": best_epoch, "best_epoch": best_epoch})
    return model, history, best_epoch


def lightgcl_embeddings(model: LightGCL, train: sp.csr_matrix, layers: int, device: torch.device):
    adjacency = normalized_bipartite_adjacency(train, device)
    model.eval()
    with torch.no_grad():
        emb = model.propagate(adjacency, layers).detach().cpu().numpy().astype(np.float32)
    return emb[:train.shape[0]], emb[train.shape[0]:]


def fit_puresvd(train: sp.csr_matrix, factors: int, seed: int):
    rank = min(factors, min(train.shape) - 1)
    log(f"Fitting PureSVD | rank={rank}")
    u, s, vt = randomized_svd(train, n_components=rank, n_iter=7, random_state=seed)
    root = np.sqrt(np.maximum(s, 1e-8)).astype(np.float32)
    return (u * root[None, :]).astype(np.float32), (vt.T * root[None, :]).astype(np.float32)


def fuse_rrf(channel_lists: Dict[str, Tuple[np.ndarray, np.ndarray]], users: np.ndarray,
             topk: int, rrf_k: int, weights: Optional[Dict[str, float]] = None):
    n = len(users)
    fused_ids = np.full((n, topk), -1, dtype=np.int32)
    fused_scores = np.full((n, topk), -np.inf, dtype=np.float32)
    weights = weights or {name: 1.0 for name in channel_lists}
    for row in range(n):
        accum: Dict[int, float] = {}
        for name, (ids, _) in channel_lists.items():
            weight = float(weights.get(name, 0.0))
            if weight <= 0:
                continue
            for rank, item in enumerate(ids[row]):
                if item < 0:
                    continue
                accum[int(item)] = accum.get(int(item), 0.0) + weight / (rrf_k + rank + 1.0)
        if not accum:
            continue
        pairs = sorted(accum.items(), key=lambda z: z[1], reverse=True)[:topk]
        m = len(pairs)
        fused_ids[row, :m] = [p[0] for p in pairs]
        fused_scores[row, :m] = [p[1] for p in pairs]
    return fused_ids, fused_scores


def model_diagnostics(channels, truth, users, train, fused_ids, args):
    report = {"per_channel": {}, "leave_one_out": {}, "candidate_pool": {}, "rrf_sensitivity": {}}
    for name, (ids, scores) in channels.items():
        report["per_channel"][name] = {
            **evaluate_lists(ids, truth, users),
            "candidate_recall_at_topk": candidate_recall(ids, truth, users, args.topk),
        }
    report["fused"] = {
        **evaluate_lists(fused_ids, truth, users),
        "candidate_recall_at_pool": candidate_recall(fused_ids, truth, users, args.pool_size),
        "history_segments": segment_metrics(fused_ids, truth, users, train),
    }
    report["candidate_pool"] = {
        "pool_size": int(args.pool_size),
        "candidate_recall": candidate_recall(fused_ids, truth, users, args.pool_size),
        "unique_candidates_mean": float(np.mean([len(set(row[row >= 0].tolist())) for row in fused_ids])),
    }
    for name in channels:
        reduced = {k: v for k, v in channels.items() if k != name}
        ids, _ = fuse_rrf(reduced, users, args.pool_size, args.rrf_k)
        report["leave_one_out"][name] = evaluate_lists(ids, truth, users)
    for rrf_k in (20, 40, 60, 100):
        ids, _ = fuse_rrf(channels, users, args.pool_size, rrf_k)
        report["rrf_sensitivity"][str(rrf_k)] = evaluate_lists(ids, truth, users)
    for cutoff in (100, 250, 500, 1000, 1500, 2000):
        report["candidate_pool"][f"recall_at_{cutoff}"] = candidate_recall(fused_ids, truth, users, min(cutoff, fused_ids.shape[1]))
    return report


def plot_reports(output_dir: Path, light_history: list, mf_history: list, diagnostics: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if light_history:
        fig, ax1 = plt.subplots(figsize=(9, 5))
        epochs = [r["epoch"] for r in light_history]
        ax1.plot(epochs, [r["train_loss"] for r in light_history], marker="o", label="LightGCL train loss")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Training loss"); ax1.grid(alpha=0.25)
        if all("NDCG@20" in r for r in light_history):
            ax2 = ax1.twinx()
            ax2.plot(epochs, [r["NDCG@20"] for r in light_history], marker="s", label="Validation NDCG@20")
            ax2.set_ylabel("Validation NDCG@20")
        fig.suptitle("LightGCL training and validation")
        fig.tight_layout(); fig.savefig(output_dir / "v006_training_curves.png", dpi=160); plt.close(fig)

    names = list(diagnostics.get("per_channel", {}).keys())
    if names:
        vals = [diagnostics["per_channel"][n]["NDCG@20"] for n in names]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(names, vals); ax.set_ylabel("NDCG@20"); ax.set_title("Retrieval channel ablation")
        ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(output_dir / "v006_channel_ablation.png", dpi=160); plt.close(fig)

        recalls = [diagnostics["per_channel"][n]["candidate_recall_at_topk"] for n in names]
        recalls.append(diagnostics["candidate_pool"]["candidate_recall"])
        labels = names + ["union_pool"]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(labels, recalls); ax.set_ylabel("Candidate recall"); ax.set_title("Candidate coverage by retrieval channel")
        ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(output_dir / "v006_candidate_coverage.png", dpi=160); plt.close(fig)

        loo_names = list(diagnostics.get("leave_one_out", {}).keys())
        if loo_names:
            loo_vals = [diagnostics["leave_one_out"][n]["NDCG@20"] for n in loo_names]
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(loo_names, loo_vals); ax.axhline(diagnostics["fused"]["NDCG@20"], linestyle="--", label="All channels")
            ax.set_ylabel("NDCG@20"); ax.set_title("Leave-one-channel-out ablation")
            ax.tick_params(axis="x", rotation=20); ax.legend(); ax.grid(axis="y", alpha=0.25)
            fig.tight_layout(); fig.savefig(output_dir / "v006_leave_one_out.png", dpi=160); plt.close(fig)

    segments = diagnostics.get("fused", {}).get("history_segments", {})
    if segments:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        keys = list(segments)
        ax.bar(keys, [segments[k]["NDCG@20"] for k in keys], label="NDCG@20")
        ax.set_ylabel("NDCG@20"); ax.set_title("Performance by user history length")
        ax.tick_params(axis="x", rotation=15); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(output_dir / "v006_history_segments.png", dpi=160); plt.close(fig)


def validate_submission(path: Path, sample: pd.DataFrame, train: sp.csr_matrix,
                        user_ids: np.ndarray, item_ids: np.ndarray, target_idx: np.ndarray):
    result = pd.read_csv(path, dtype={"UserID": str}, keep_default_na=False)
    if list(result.columns) != ["UserID", "item_list"]:
        raise ValueError("Invalid submission columns")
    if result["UserID"].tolist() != sample["UserID"].astype(str).tolist():
        raise ValueError("Submission user order differs from sample")
    item_lookup = {str(v): i for i, v in enumerate(item_ids)}
    user_lookup = {str(v): i for i, v in enumerate(user_ids)}
    for user_id, item_text in result.itertuples(index=False, name=None):
        items = item_text.split()
        if len(items) != 20 or len(set(items)) != 20:
            raise ValueError(f"Invalid item count or duplicates for user {user_id}")
        if any(item not in item_lookup for item in items):
            raise ValueError(f"Unknown item ID for user {user_id}")
        u = user_lookup[user_id]
        seen = set(item_ids[train.indices[train.indptr[u]:train.indptr[u + 1]]].astype(str))
        if seen.intersection(items):
            raise ValueError(f"Seen item recommended to user {user_id}")
    return len(result)


def build_submission_channels(train, target_idx, args, device, checkpoint_root, best_epoch, data_hash):
    topk = args.topk
    channels = {}
    log("Fitting full-data LightGCL")
    fp = hashlib.sha256((data_hash + str(train.shape) + str(train.nnz) + str(args.seed) + str(args.factors) + str(args.layers) + "full-lightgcl").encode()).hexdigest()
    model, hist, _ = train_lightgcl(train, None, None, args, device,
                                    checkpoint_root / "full_lightgcl", fp,
                                    epochs=max(1, best_epoch), validate=False, resume=args.resume_from == "auto")
    uf, itf = lightgcl_embeddings(model, train, args.layers, device)
    channels["lightgcl"] = dense_topk(uf, itf, train, target_idx, topk, args.infer_batch, device, "LIGHTGCL-FULL", args.no_tqdm)
    del model, uf, itf; gc.collect()

    log("Fitting full-data PureSVD")
    uf, itf = fit_puresvd(train, args.svd_dim, args.seed + 101)
    channels["puresvd"] = dense_topk(uf, itf, train, target_idx, topk, args.infer_batch, device, "PURESVD-FULL", args.no_tqdm)
    del uf, itf; gc.collect()

    channels.update(sparse_channels(train, target_idx, topk, args))
    return channels


def run(args):
    started = time.time()
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    data_dir = find_input_dir(Path(args.data))
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_root = Path(args.checkpoint_dir)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    x, user_ids, item_ids, target_idx, sample, train_path = load_data(data_dir)
    data_hash = sha256_file(train_path)
    log(f"Architecture: LightGCL + PureSVD + RP3beta + BM25-ItemKNN + UserKNN + RRF")
    log(f"Device={device} | users={x.shape[0]} items={x.shape[1]} interactions={x.nnz}")
    log(f"Data SHA256={data_hash[:20]} | seed={args.seed} | validation_seed={args.validation_seed}")
    log(f"Targets={len(target_idx)} | output={output_dir}")

    metrics = {
        "version": VERSION,
        "architecture": "LightGCL(SVD-contrastive graph) + PureSVD + RP3beta + BM25-ItemKNN + UserKNN + RRF",
        "seed": args.seed,
        "validation_seed": args.validation_seed,
        "data_sha256": data_hash,
        "users": int(x.shape[0]), "items": int(x.shape[1]), "interactions": int(x.nnz),
        "device": str(device),
        "hyperparameters": vars(args),
        "historical_reference": {
            "R21_NDCG_at_20": HISTORICAL_R21_REFERENCE,
            "note": "Historical reference only; direct comparison requires identical data fingerprint, split, and eligible-user population.",
        },
    }
    best_epoch = args.epochs
    light_history, mf_history = [], []

    if args.mode in {"validate", "both"}:
        dev, valid = global_holdout(x, args.validation_seed, args.validation_fraction)
        eligible = np.intersect1d(target_idx, np.flatnonzero(valid.getnnz(axis=1)), assume_unique=False)
        if not len(eligible):
            raise RuntimeError("No target users have held-out positives; check validation protocol")
        log(f"Validation split: train_edges={dev.nnz} valid_edges={valid.nnz} eligible_target_users={len(eligible)}")
        split_fp = hashlib.sha256((data_hash + str(args.validation_seed) + str(args.validation_fraction) + str(dev.nnz) + str(args.factors) + str(args.layers) + str(args.cl_weight) + str(args.temperature)).encode()).hexdigest()
        model, light_history, best_epoch = train_lightgcl(
            dev, valid, eligible, args, device, checkpoint_root / "validation_lightgcl",
            split_fp, args.epochs, validate=True, resume=args.resume_from == "auto",
        )
        uf, itf = lightgcl_embeddings(model, dev, args.layers, device)
        channels = {"lightgcl": dense_topk(uf, itf, dev, eligible, args.topk,
                                           args.infer_batch, device, "LIGHTGCL-VALIDATION", args.no_tqdm)}
        del model, uf, itf; gc.collect()

        log("Fitting validation PureSVD")
        uf, itf = fit_puresvd(dev, args.svd_dim, args.seed + 101)
        channels["puresvd"] = dense_topk(uf, itf, dev, eligible, args.topk,
                                         args.infer_batch, device, "PURESVD-VALIDATION", args.no_tqdm)
        del uf, itf; gc.collect()
        channels.update(sparse_channels(dev, eligible, args.topk, args))
        fused_ids, fused_scores = fuse_rrf(channels, eligible, args.pool_size, args.rrf_k)
        diagnostics = model_diagnostics(channels, valid, eligible, dev, fused_ids, args)
        diagnostics["lightgcl_training"] = {
            "best_epoch": int(best_epoch),
            "epochs_completed": int(len(light_history)),
            "best_validation_ndcg": float(max((r.get("NDCG@20", -1) for r in light_history), default=-1)),
            "history": light_history,
        }
        diagnostics["overfit_audit"] = {
            "early_stopping_patience": int(args.patience),
            "best_epoch": int(best_epoch),
            "last_epoch": int(light_history[-1]["epoch"]) if light_history else 0,
            "validation_peak_to_last_delta": float(
                (max((r.get("NDCG@20", 0.0) for r in light_history), default=0.0)
                 - light_history[-1].get("NDCG@20", 0.0)) if light_history else 0.0
            ),
            "interpretation": "Monitor validation NDCG against training loss; stop at the best validation epoch. No training NDCG is reported because seen-item ranking would be an invalid overfit diagnostic.",
        }
        metrics["validation"] = diagnostics
        metrics["validation_protocol"] = {
            "type": "global random edge holdout",
            "fraction": args.validation_fraction,
            "retain_at_least_one_train_edge_per_user": True,
            "population": "competition target users with at least one held-out interaction",
            "eligible_users": int(len(eligible)),
        }
        json_write(output_dir / "v006_metrics.json", metrics)
        pd.DataFrame(light_history).to_csv(output_dir / "v006_lightgcl_trace.csv", index=False)
        plot_reports(output_dir, light_history, mf_history, diagnostics)
        log(f"Validation fused NDCG@20={diagnostics['fused']['NDCG@20']:.6f} "
            f"Recall@20={diagnostics['fused']['Recall@20']:.6f} "
            f"CandidateRecall@pool={diagnostics['candidate_pool']['candidate_recall']:.6f}")
        if args.mode == "validate":
            metrics["elapsed_seconds"] = round(time.time() - started, 2)
            json_write(output_dir / "v006_metrics.json", metrics)
            return metrics

    if args.mode in {"submit", "both"}:
        if args.mode == "submit":
            best_epoch = args.epochs
        full_channels = build_submission_channels(x, target_idx, args, device, checkpoint_root, best_epoch, data_hash)
        final_ids, final_scores = fuse_rrf(full_channels, target_idx, args.pool_size, args.rrf_k)
        if np.any(final_ids[:, :20] < 0):
            raise RuntimeError("A target user has fewer than 20 available candidates")
        rows = []
        for row in final_ids[:, :20]:
            rows.append(" ".join(str(v) for v in item_ids[row]))
        submission = pd.DataFrame({"UserID": user_ids[target_idx].astype(str), "item_list": rows})
        sample_order = sample["UserID"].astype(str).tolist()
        by_user = submission.set_index("UserID")
        if set(by_user.index) != set(sample_order):
            raise RuntimeError("Generated target-user set differs from sample submission")
        submission = by_user.loc[sample_order].reset_index()
        path = output_dir / "submission_v006.csv"
        tmp = path.with_suffix(".partial")
        submission.to_csv(tmp, index=False)
        os.replace(tmp, path)
        validated_users = validate_submission(path, sample, x, user_ids, item_ids, target_idx)
        metrics["submission"] = {
            "path": str(path), "users": int(validated_users), "items_per_user": 20,
            "candidate_pool_size": int(args.pool_size),
            "channels": list(full_channels),
            "rrf_k": int(args.rrf_k),
            "full_fit_lightgcl_epochs": int(best_epoch),
        }
        metrics["elapsed_seconds"] = round(time.time() - started, 2)
        json_write(output_dir / "v006_metrics.json", metrics)
        log(f"Submission validated: {validated_users} users | {path}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="V006 retrieval-first recommender")
    parser.add_argument("--data", default="/kaggle/input/competitions/recommender-systems-2026-competition-polimi")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-seed", type=int, default=106139)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=0.00005)
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--svd-dim", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--infer-batch", type=int, default=128)
    parser.add_argument("--cl-batch", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.20)
    parser.add_argument("--cl-weight", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--topk", type=int, default=600)
    parser.add_argument("--pool-size", type=int, default=2500)
    parser.add_argument("--neighbor-k", type=int, default=500)
    parser.add_argument("--user-knn-k", type=int, default=200)
    parser.add_argument("--rp3-alpha", type=float, default=0.65)
    parser.add_argument("--rp3-beta", type=float, default=0.30)
    parser.add_argument("--rrf-k", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoint-dir", default="/kaggle/working/recsys_checkpoints/v006")
    parser.add_argument("--resume-from", choices=["auto", "none"], default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-tqdm", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()
    if args.no_resume:
        args.resume_from = "none"
    if args.pool_size < 20 or args.topk < 20:
        parser.error("topk and pool-size must be at least 20")
    if args.pool_size > args.topk * 5:
        parser.error("pool-size cannot exceed five times topk for this five-channel pipeline")
    if not (0.0 < args.validation_fraction < 0.5):
        parser.error("validation-fraction must be between 0 and 0.5")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments)
