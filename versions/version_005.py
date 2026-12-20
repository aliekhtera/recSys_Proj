#!/usr/bin/env python
"""V005: diagnostic hybrid implicit-feedback recommender.

Architecture:
- ItemKNN cosine retrieval
- RP3beta item-item random-walk retrieval
- EASE on a popularity-selected item core
- Reciprocal-rank fusion
- Fixed, leakage-aware validation with per-channel ablations and user segments

This version deliberately avoids a new neural model or a learned ranker. It is
designed to identify whether the current bottleneck is retrieval coverage,
channel complementarity, or ranking/fusion quality before adding complexity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from tqdm.auto import tqdm


VERSION = "V005"
VALIDATION_SEED = 106139
TOPK_PER_CHANNEL = 240
FINAL_TOPK = 20
RRF_K = 60
EASE_CORE = 3500
EASE_REG = 75.0
KNN_K = 240
RP3_K = 240
RP3_ALPHA = 0.6
RP3_BETA = 0.4
NDCG_CUTOFFS = (20, 100)
RETRIEVAL_CHANNELS = ("itemknn", "rp3beta", "ease")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=("validate", "submit", "both"), default="both")
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--topk", type=int, default=TOPK_PER_CHANNEL)
    p.add_argument("--ease-core", type=int, default=EASE_CORE)
    p.add_argument("--ease-reg", type=float, default=EASE_REG)
    p.add_argument("--knn-k", type=int, default=KNN_K)
    p.add_argument("--rp3-k", type=int, default=RP3_K)
    p.add_argument("--rrf-k", type=int, default=RRF_K)
    p.add_argument("--no-tqdm", action="store_true")
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--resume-from", default="auto")
    return p.parse_args()


def setup_logging(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("V005")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(output_dir / "training.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def load_data(data_dir):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "data_train.csv")
    targets = pd.read_csv(data_dir / "data_target_users_test.csv")
    sample = pd.read_csv(data_dir / "alg_sample_submission.csv")
    required = {"UserID", "ItemID"}
    if not required.issubset(train.columns):
        raise ValueError(f"data_train.csv must contain {sorted(required)}")
    if "UserID" not in targets.columns or "UserID" not in sample.columns:
        raise ValueError("Target and sample files must contain UserID")
    train = train[["UserID", "ItemID"]].drop_duplicates().copy()
    return train, targets, sample


def make_index(train, targets):
    users = pd.Index(pd.concat([train.UserID, targets.UserID]).drop_duplicates())
    items = pd.Index(train.ItemID.drop_duplicates())
    user_map = pd.Series(np.arange(len(users)), index=users)
    item_map = pd.Series(np.arange(len(items)), index=items)
    rows = train.UserID.map(user_map).to_numpy()
    cols = train.ItemID.map(item_map).to_numpy()
    values = np.ones(len(train), dtype=np.float32)
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(users), len(items)))
    matrix.data[:] = 1.0
    return users, items, user_map, item_map, matrix


def split_edges(matrix, seed, holdout_fraction=0.20):
    """Global edge mask; retain at least one train edge for every nonempty user."""
    rng = np.random.default_rng(seed)
    coo = matrix.tocoo()
    order = rng.permutation(coo.nnz)
    held = np.zeros(coo.nnz, dtype=bool)
    held[order[: int(round(coo.nnz * holdout_fraction))]] = True

    user_counts = np.bincount(coo.row, minlength=matrix.shape[0])
    held_by_user = np.bincount(coo.row[held], minlength=matrix.shape[0])
    train_by_user = user_counts - held_by_user
    bad_users = np.flatnonzero((user_counts > 0) & (train_by_user == 0))
    for u in bad_users:
        positions = np.flatnonzero((coo.row == u) & held)
        if len(positions):
            held[positions[0]] = False

    train_mask = ~held
    train = sparse.csr_matrix(
        (coo.data[train_mask], (coo.row[train_mask], coo.col[train_mask])),
        shape=matrix.shape,
    )
    truth = sparse.csr_matrix(
        (coo.data[held], (coo.row[held], coo.col[held])),
        shape=matrix.shape,
    )
    return train, truth


def row_normalize(matrix):
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    invs = np.zeros_like(sums, dtype=np.float32)
    nz = sums > 0
    invs[nz] = 1.0 / sums[nz]
    return sparse.diags(invs) @ matrix


def topk_sparse_rows(matrix, k):
    matrix = matrix.tocsr()
    data, indices, indptr = [], [], [0]
    for r in range(matrix.shape[0]):
        start, end = matrix.indptr[r], matrix.indptr[r + 1]
        row_idx = matrix.indices[start:end]
        row_val = matrix.data[start:end]
        if len(row_val) > k:
            keep = np.argpartition(row_val, -k)[-k:]
            row_idx, row_val = row_idx[keep], row_val[keep]
        order = np.argsort(row_val)[::-1]
        indices.extend(row_idx[order].tolist())
        data.extend(row_val[order].tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int64)),
        shape=matrix.shape,
    )


def fit_itemknn(train, k):
    logger.info("Fitting ItemKNN cosine similarity")
    item_user = train.T.tocsr().astype(np.float32)
    norms = np.sqrt(np.asarray(item_user.multiply(item_user).sum(axis=1)).ravel())
    inv_norm = np.zeros_like(norms)
    inv_norm[norms > 0] = 1.0 / norms[norms > 0]
    normalized = sparse.diags(inv_norm) @ item_user
    similarity = (normalized @ normalized.T).tocsr()
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    return topk_sparse_rows(similarity, k)


def fit_rp3beta(train, k, alpha=RP3_ALPHA, beta=RP3_BETA):
    logger.info("Fitting RP3beta item transition matrix")
    user_degree = np.asarray(train.sum(axis=1)).ravel()
    item_degree = np.asarray(train.sum(axis=0)).ravel()
    user_scale = np.zeros_like(user_degree, dtype=np.float32)
    item_scale = np.zeros_like(item_degree, dtype=np.float32)
    user_scale[user_degree > 0] = user_degree[user_degree > 0] ** (-alpha)
    item_scale[item_degree > 0] = item_degree[item_degree > 0] ** (-beta)

    p_ui = sparse.diags(user_scale) @ train
    p_iu = sparse.diags(1.0 / np.maximum(item_degree, 1.0)) @ train.T
    transition = (p_iu @ p_ui).tocsr()
    transition = sparse.diags(item_scale) @ transition
    transition.setdiag(0)
    transition.eliminate_zeros()
    return topk_sparse_rows(transition, k)


def fit_ease(train, core_size, reg):
    """EASE fit on a popularity core to bound dense inversion memory."""
    logger.info("Fitting EASE on top-%d item core", core_size)
    popularity = np.asarray(train.sum(axis=0)).ravel()
    core = np.argsort(popularity)[::-1][: min(core_size, train.shape[1])]
    x = train[:, core].toarray().astype(np.float64)
    gram = x.T @ x
    gram.flat[:: gram.shape[0] + 1] += reg
    precision = np.linalg.inv(gram)
    diag = np.diag(precision).copy()
    weights = -precision / np.maximum(diag[None, :], 1e-12)
    np.fill_diagonal(weights, 0.0)
    return core.astype(np.int32), weights.astype(np.float32)


def top_items(scores, k, seen=None):
    if sparse.issparse(scores):
        scores = scores.toarray()
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = scores[None, :]
    if seen is not None:
        for r, items in enumerate(seen):
            if len(items):
                scores[r, np.asarray(items, dtype=np.int32)] = -np.inf
    k = min(k, scores.shape[1])
    out = np.full((scores.shape[0], k), -1, dtype=np.int32)
    for r in range(scores.shape[0]):
        row = scores[r]
        valid = np.flatnonzero(np.isfinite(row))
        if len(valid) == 0:
            continue
        take = valid[np.argpartition(row[valid], -min(k, len(valid)))[-min(k, len(valid)):]]
        take = take[np.argsort(row[take])[::-1]]
        out[r, :len(take)] = take
    return out


def get_seen_lists(train):
    train = train.tocsr()
    return [train.indices[train.indptr[u]:train.indptr[u + 1]].copy()
            for u in range(train.shape[0])]


def retrieve(train, itemknn, rp3, ease_model, users, topk):
    core, ease_weights = ease_model
    seen = get_seen_lists(train)
    n_users, n_items = train.shape
    channel_results = {name: [] for name in RETRIEVAL_CHANNELS}
    batch_size = 256
    for start in tqdm(range(0, n_users, batch_size), desc="Candidate retrieval",
                      disable=ARGS.no_tqdm, unit="batch"):
        end = min(start + batch_size, n_users)
        x = train[start:end]
        # ItemKNN and RP3beta are item-item matrices; user scores = user history @ transitions.
        knn_scores = (x @ itemknn).toarray()
        rp3_scores = (x @ rp3).toarray()
        for local, seen_items in enumerate(seen[start:end]):
            if len(seen_items):
                knn_scores[local, seen_items] = -np.inf
                rp3_scores[local, seen_items] = -np.inf
        channel_results["itemknn"].append(top_items(knn_scores, topk))
        channel_results["rp3beta"].append(top_items(rp3_scores, topk))

        core_scores = x[:, core].toarray() @ ease_weights
        # Expand EASE core scores into global item coordinates for common fusion.
        full = np.full((end - start, n_items), -np.inf, dtype=np.float32)
        full[:, core] = core_scores
        for local, seen_items in enumerate(seen[start:end]):
            if len(seen_items):
                full[local, seen_items] = -np.inf
        channel_results["ease"].append(top_items(full, topk))

    return {name: np.vstack(parts) for name, parts in channel_results.items()}


def fuse_rrf(channel_candidates, rrf_k, topk):
    n_users = next(iter(channel_candidates.values())).shape[0]
    fused = np.full((n_users, topk), -1, dtype=np.int32)
    per_user_scores = []
    for u in range(n_users):
        score = {}
        for candidates in channel_candidates.values():
            for rank, item in enumerate(candidates[u]):
                if item >= 0:
                    score[item] = score.get(item, 0.0) + 1.0 / (rrf_k + rank + 1)
        ranked = sorted(score.items(), key=lambda pair: pair[1], reverse=True)
        fused[u, :min(topk, len(ranked))] = [item for item, _ in ranked[:topk]]
        per_user_scores.append(score)
    return fused, per_user_scores


def evaluate(recommendations, truth, train, users, items, label):
    truth = truth.tocsr()
    train = train.tocsr()
    eligible = np.flatnonzero(np.diff(truth.indptr) > 0)
    discounts = 1.0 / np.log2(np.arange(2, FINAL_TOPK + 2))
    ndcg_sum, recall_sum = 0.0, 0.0
    segment = {"history_0_4": [], "history_5_14": [], "history_15_plus": []}
    candidate_hits, total_positives = 0, 0

    for u in eligible:
        actual = set(truth.indices[truth.indptr[u]:truth.indptr[u + 1]])
        recs = [int(x) for x in recommendations[u] if x >= 0]
        hits = np.asarray([1.0 if x in actual else 0.0 for x in recs[:FINAL_TOPK]])
        dcg = float(np.sum(hits * discounts[:len(hits)]))
        ideal = min(len(actual), FINAL_TOPK)
        idcg = float(np.sum(discounts[:ideal]))
        ndcg = dcg / idcg if idcg else 0.0
        recall = len(set(recs[:FINAL_TOPK]) & actual) / len(actual)
        ndcg_sum += ndcg
        recall_sum += recall

        candidate_set = set(int(x) for x in recs if x >= 0)
        candidate_hits += len(candidate_set & actual)
        total_positives += len(actual)
        history_len = train.indptr[u + 1] - train.indptr[u]
        key = "history_0_4" if history_len <= 4 else (
            "history_5_14" if history_len <= 14 else "history_15_plus"
        )
        segment[key].append((ndcg, recall))

    result = {
        "NDCG@20": ndcg_sum / max(len(eligible), 1),
        "Recall@20": recall_sum / max(len(eligible), 1),
        "candidate_recall": candidate_hits / max(total_positives, 1),
        "users": int(len(eligible)),
        "positives": int(total_positives),
        "candidate_hits": int(candidate_hits),
    }
    result["segments"] = {}
    for key, values in segment.items():
        if values:
            result["segments"][key] = {
                "NDCG@20": float(np.mean([x[0] for x in values])),
                "Recall@20": float(np.mean([x[1] for x in values])),
                "users": len(values),
            }
    logger.info(
        "%s | NDCG@20=%.6f | Recall@20=%.6f | CandidateRecall=%.4f | users=%d",
        label, result["NDCG@20"], result["Recall@20"],
        result["candidate_recall"], result["users"]
    )
    return result


def candidate_recall_only(candidates, truth):
    truth = truth.tocsr()
    eligible = np.flatnonzero(np.diff(truth.indptr) > 0)
    hits, total = 0, 0
    for u in eligible:
        actual = set(truth.indices[truth.indptr[u]:truth.indptr[u + 1]])
        cand = set(int(x) for x in candidates[u] if x >= 0)
        hits += len(actual & cand)
        total += len(actual)
    return hits / max(total, 1)


def make_submission(recs, users, items, sample, output_path):
    lookup = {u: i for i, u in enumerate(users)}
    rows = []
    for user_id in sample.UserID:
        u = lookup.get(user_id)
        if u is None:
            raise ValueError(f"Unknown target user: {user_id}")
        item_ids = [items[i] for i in recs[u] if i >= 0]
        if len(item_ids) < 20:
            raise RuntimeError(f"Only {len(item_ids)} recommendations for user {user_id}")
        rows.append((user_id, " ".join(map(str, item_ids[:20]))))
    pd.DataFrame(rows, columns=["UserID", "item_list"]).to_csv(output_path, index=False)


def main():
    global ARGS, logger
    ARGS = parse_args()
    output_dir = Path(ARGS.output)
    logger = setup_logging(output_dir)
    random.seed(ARGS.seed)
    np.random.seed(ARGS.seed)
    started = time.time()

    train_df, targets, sample = load_data(ARGS.data)
    users, items, _, _, full_matrix = make_index(train_df, targets)
    logger.info(
        "V005 | users=%d | items=%d | interactions=%d | mode=%s",
        len(users), len(items), full_matrix.nnz, ARGS.mode
    )
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(train_df, index=False).values.tobytes()
    ).hexdigest()[:20]

    metrics = {
        "version": VERSION,
        "architecture": "ItemKNN cosine + RP3beta + core-EASE + RRF",
        "seed": ARGS.seed,
        "validation_seed": VALIDATION_SEED,
        "data_sha256_prefix": data_hash,
        "users": int(len(users)),
        "items": int(len(items)),
        "interactions": int(full_matrix.nnz),
        "hyperparameters": {
            "topk": ARGS.topk, "ease_core": ARGS.ease_core,
            "ease_reg": ARGS.ease_reg, "knn_k": ARGS.knn_k,
            "rp3_k": ARGS.rp3_k, "rrf_k": ARGS.rrf_k,
        },
        "diagnostics": {},
    }

    if ARGS.mode in ("validate", "both"):
        logger.info("Creating fixed global edge-mask validation split")
        fit_matrix, truth = split_edges(full_matrix, VALIDATION_SEED)
        itemknn = fit_itemknn(fit_matrix, ARGS.knn_k)
        rp3 = fit_rp3beta(fit_matrix, ARGS.rp3_k)
        ease = fit_ease(fit_matrix, ARGS.ease_core, ARGS.ease_reg)

        channels = retrieve(fit_matrix, itemknn, rp3, ease, users, ARGS.topk)
        fused, _ = fuse_rrf(channels, ARGS.rrf_k, ARGS.topk)

        ablations = {}
        for name, candidates in channels.items():
            ablations[name] = evaluate(
                candidates[:, :20], truth, fit_matrix, users, items, f"ABLATION {name}"
            )
        fused_metrics = evaluate(fused[:, :20], truth, fit_matrix, users, items, "V005 RRF")
        metrics["diagnostics"]["channel_ablations"] = ablations
        metrics["validation"] = {
            "fused": fused_metrics,
            "per_channel": ablations,
            "candidate_pool_recall": candidate_recall_only(fused, truth),
            "candidate_count": int(ARGS.topk * len(RETRIEVAL_CHANNELS)),
            "eligible_users": fused_metrics["users"],
            "protocol": "Fixed global 20% edge mask; retain >=1 train edge per user; seed=106139",
        }

        # Controlled RRF sensitivity: does one fixed fusion constant dominate?
        sensitivity = {}
        for rrf_k in (20, 60, 100):
            trial, _ = fuse_rrf(channels, rrf_k, ARGS.topk)
            sensitivity[str(rrf_k)] = evaluate(
                trial[:, :20], truth, fit_matrix, users, items, f"RRF k={rrf_k}"
            )
        metrics["diagnostics"]["rrf_sensitivity"] = sensitivity

        del itemknn, rp3, ease, channels, fused, fit_matrix, truth
        gc.collect()

    if ARGS.mode in ("submit", "both"):
        logger.info("Refitting retrieval models on all observed interactions")
        itemknn = fit_itemknn(full_matrix, ARGS.knn_k)
        rp3 = fit_rp3beta(full_matrix, ARGS.rp3_k)
        ease = fit_ease(full_matrix, ARGS.ease_core, ARGS.ease_reg)
        channels = retrieve(full_matrix, itemknn, rp3, ease, users, ARGS.topk)
        fused, _ = fuse_rrf(channels, ARGS.rrf_k, ARGS.topk)
        submission_path = output_dir / "submission_v005.csv"
        make_submission(fused[:, :20], users, items, sample, submission_path)
        metrics["submission"] = {
            "path": str(submission_path),
            "users": int(len(sample)),
            "items_per_user": 20,
        }

    metrics["elapsed_seconds"] = round(time.time() - started, 2)
    metrics_path = output_dir / "v005_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved metrics: %s", metrics_path)
    logger.info("Completed in %.1f seconds", metrics["elapsed_seconds"])


if __name__ == "__main__":
    main()
