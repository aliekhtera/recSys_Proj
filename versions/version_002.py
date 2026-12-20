#!/usr/bin/env python3
"""RecSys Polimi 2026 -- V002 independent RecVAE experiment.

Self-contained PyTorch/SciPy implementation inspired by:
Shenbin et al., "RecVAE: a New Variational Autoencoder for Top-N
Recommendations with Implicit Feedback", WSDM 2020.
https://arxiv.org/abs/1912.11160

This version uses no weights, candidates, or predictions from V001 or R10-R21.
It accepts the same runner flags as V001 and writes only to --output.

Example:
  python version_002.py --data /kaggle/input --output /kaggle/working/v002 \
      --mode both --seed 20261220
Requires numpy, pandas, scipy and torch (preinstalled in Kaggle).
"""

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

VERSION = "V002"
DATA_FILES = ("data_train.csv", "data_target_users_test.csv", "alg_sample_submission.csv")


def locate_data(folder):
    p = Path(folder)
    if all((p / f).is_file() for f in DATA_FILES):
        return p
    paths = sorted({q.parent for q in p.rglob("data_train.csv")
                    if all((q.parent / f).is_file() for f in DATA_FILES)})
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one dataset folder; got {len(paths)} under {p}: {paths}")
    return paths[0]


def column(frame, kind):
    known = {"user": {"userid", "user", "uid"},
             "item": {"itemid", "item", "iid"}}[kind]
    for c in frame.columns:
        if str(c).strip().lower().replace("_", "") in known:
            return c
    return frame.columns[0 if kind == "user" else 1]


def load_dataset(folder):
    root = locate_data(folder)
    train = pd.read_csv(root / DATA_FILES[0], dtype=str)
    target = pd.read_csv(root / DATA_FILES[1], dtype=str)
    sample = pd.read_csv(root / DATA_FILES[2], dtype=str, keep_default_na=False)
    if train.shape[1] < 2 or target.shape[1] < 1 or sample.shape[1] < 2:
        raise ValueError("Invalid training, target, or sample CSV columns")
    uc, ic = column(train, "user"), column(train, "item")
    tc, sc = column(target, "user"), column(sample, "user")
    lc = "item_list" if "item_list" in sample.columns else sample.columns[-1]
    if lc != "item_list":
        raise ValueError("Sample submission must contain 'item_list'")
    if train[[uc, ic]].isna().any().any():
        raise ValueError("Missing user/item ID in train file")
    if sample[sc].isna().any() or sample[sc].duplicated().any():
        raise ValueError("Sample must have non-null unique target users")
    if set(sample[sc]) != set(target[tc].dropna()):
        raise ValueError("Sample user set differs from test target user set")
    user_ids = pd.Index(pd.concat((train[uc], target[tc], sample[sc]), ignore_index=True).dropna().unique())
    item_ids = pd.Index(train[ic].unique())
    if len(item_ids) < 21:
        raise ValueError("Catalog has fewer than 21 items")
    ui = user_ids.get_indexer(train[uc]); ii = item_ids.get_indexer(train[ic])
    X = sp.csr_matrix((np.ones(len(ui), dtype=np.float32), (ui, ii)),
                      shape=(len(user_ids), len(item_ids)), dtype=np.float32)
    X.data[:] = 1.0
    X.sort_indices()
    target_indices = user_ids.get_indexer(sample[sc])
    if (target_indices < 0).any():
        raise ValueError("Unknown target user")
    return root, X, item_ids, target_indices, sample, lc


def split_holdout(X, seed, fraction=0.2):
    """Same per-user random 20% protocol as V001, for comparable metrics.
    Discards no user's last visible interaction; users with <2 are not evaluated.
    """
    rng = np.random.default_rng(seed)
    Xtrain = X.copy().tolil()
    truth = {}
    eligible = np.flatnonzero(np.diff(X.indptr) >= 2)
    for u in eligible:
        a, b = X.indptr[u], X.indptr[u + 1]
        items = X.indices[a:b]
        n = min(len(items)-1, max(1, int(round(len(items)*fraction))))
        missing = rng.choice(items, size=n, replace=False)
        truth[int(u)] = set(map(int, missing))
        remaining = sorted(set(map(int, items)) - truth[int(u)])
        Xtrain.rows[u] = remaining
        Xtrain.data[u] = [1.0] * len(remaining)
    Xtrain = Xtrain.tocsr()
    Xtrain.sort_indices()
    return Xtrain, truth, eligible


class ResEncoder(nn.Module):
    def __init__(self, n_items, hidden, latent, dropout):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList([
            nn.Linear(n_items, hidden),
            nn.Linear(hidden, hidden),
            nn.Linear(hidden, hidden),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)

    def forward(self, x, denoise=True):
        x = F.normalize(x, p=2, dim=-1)
        if denoise:
            x = F.dropout(x, p=self.dropout, training=True)
        h = x
        for i, (fc, norm) in enumerate(zip(self.layers, self.norms)):
            z = norm(fc(h))
            z = z * torch.sigmoid(z)  # Swish activation
            h = z if i == 0 else h + z
        return self.mu(h), self.logvar(h).clamp(min=-12.0, max=8.0)


class IndependentRecVAE(nn.Module):
    def __init__(self, n_items, hidden=600, latent=200, dropout=0.4):
        super().__init__()
        self.encoder = ResEncoder(n_items, hidden, latent, dropout)
        self.decoder = nn.Linear(latent, n_items)
        self.prior_encoder = copy.deepcopy(self.encoder)
        self.prior_encoder.requires_grad_(False).eval()

    def refresh_prior(self):
        self.prior_encoder.load_state_dict(self.encoder.state_dict())
        self.prior_encoder.requires_grad_(False).eval()

    def sample(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def composite_kl(self, z, mu, logvar, x):
        """Monte-Carlo KL[q(z|x) || mixture prior].
        Components: standard N(0,I), previous encoder q_old(z|x), broad N(0, 10I).
        """
        const = math.log(2 * math.pi)
        def log_normal(zz, mm, lv):
            return (-0.5 * (const + lv + ((zz - mm).square() / lv.exp()))).sum(dim=-1)
        log_q = log_normal(z, mu, logvar)
        with torch.no_grad():
            old_mu, old_lv = self.prior_encoder(x, denoise=False)
        log_p0 = log_normal(z, torch.zeros_like(mu), torch.zeros_like(logvar))
        log_pold = log_normal(z, old_mu, old_lv)
        log_pwide = log_normal(z, torch.zeros_like(mu), torch.full_like(logvar, math.log(10.0)))
        log_mix = torch.logsumexp(torch.stack((
            log_p0 + math.log(.15),
            log_pold + math.log(.75),
            log_pwide + math.log(.10)
        ), dim=0), dim=0)
        return log_q - log_mix

    @torch.no_grad()
    def score(self, x):
        mu, _ = self.encoder(x, denoise=False)
        return self.decoder(mu)


def rows_to_tensor(X, rows, device):
    return torch.from_numpy(X[rows].toarray()).to(device=device, dtype=torch.float32)


def set_trainable(module, flag):
    module.requires_grad_(flag)


def train_cycle(model, X, args, device, rng, opt_encoder, opt_decoder, step_num, started):
    active = np.flatnonzero(np.diff(X.indptr) > 0)
    if len(active) == 0:
        raise ValueError("No positive interactions to train")
    sums = []
    for phase, repeats in (("encoder", args.enc_epochs), ("decoder", args.dec_epochs)):
        set_trainable(model.encoder, phase == "encoder")
        set_trainable(model.decoder, phase == "decoder")
        model.encoder.train(phase == "encoder")
        model.decoder.train(phase == "decoder")
        model.prior_encoder.eval()
        opt = opt_encoder if phase == "encoder" else opt_decoder
        for pass_no in range(repeats):
            ordered = rng.permutation(active)
            batch_loss = 0.0
            for start in range(0, len(ordered), args.batch):
                batch = ordered[start:start+args.batch]
                x = rows_to_tensor(X, batch, device)
                if phase == "encoder":
                    mu, logvar = model.encoder(x, denoise=True)
                    z = model.sample(mu, logvar)
                    logits = model.decoder(z)
                    recon = -(F.log_softmax(logits, dim=-1) * x).sum(dim=-1)
                    beta = args.gamma * x.sum(dim=-1)
                    kl = model.composite_kl(z, mu, logvar, x)
                    loss = (recon + beta * kl).mean()
                else:
                    with torch.no_grad():
                        mu, logvar = model.encoder(x, denoise=False)
                        z = model.sample(mu, logvar)
                    logits = model.decoder(z)
                    loss = (-(F.log_softmax(logits, dim=-1) * x).sum(dim=-1)).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at cycle {step_num}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.encoder.parameters() if phase == "encoder" else model.decoder.parameters(),
                    max_norm=10.0,
                )
                opt.step()
                batch_loss += float(loss.detach()) * len(batch)
            av = batch_loss / len(active)
            sums.append(av)
            print(f"CYCLE {step_num:02d} {phase} {pass_no+1}/{repeats} "
                  f"loss={av:.5f} elapsed={time.time()-started:.1f}s", flush=True)
    model.refresh_prior()
    set_trainable(model.encoder, True)
    set_trainable(model.decoder, True)
    return float(np.mean(sums))


@torch.inference_mode()
def recommend_topk(model, X, users, device, topk, batch, popularity):
    model.eval()
    n_items = X.shape[1]
    k = min(topk, n_items)
    ranks = np.empty((len(users), k), dtype=np.int32)
    for begin in range(0, len(users), batch):
        batch_users = np.asarray(users[begin:begin + batch], dtype=np.int64)
        raw = model.score(rows_to_tensor(X, batch_users, device)).float().cpu().numpy()
        for j, u in enumerate(batch_users):
            seen = X.indices[X.indptr[u]:X.indptr[u + 1]]
            if len(seen) > n_items - 20:
                raise ValueError(f"User {int(u)} has fewer than 20 unseen items")
            score = raw[j]
            # Cold-start fallback and tie-break, learned without external data.
            if len(seen) == 0 or not np.isfinite(score).all():
                score = np.log1p(popularity).astype(np.float32)
            else:
                score = score + 1e-7 * np.log1p(popularity)
            score[seen] = -np.inf
            ind = np.argpartition(-score, kth=k-1)[:k]
            ind = ind[np.argsort(-score[ind], kind="stable")]
            ranks[begin+j] = ind
    return ranks


def calculate_metrics(recs, users, truth, k_values=(20, 100, 512)):
    values = {}
    max_k = recs.shape[1]
    for k in k_values:
        if k > max_k:
            continue
        d = 1.0 / np.log2(np.arange(2, k + 2))
        ndcg, recall = 0., 0.
        for u, row in zip(users, recs):
            gt = truth[int(u)]
            if not gt:
                continue
            hits = np.fromiter((i in gt for i in row[:k]), dtype=np.float64)
            dcg = (hits * d).sum()
            ideal = d[:min(k, len(gt))].sum()
            ndcg += float(dcg / ideal)
            recall += float(hits.sum() / len(gt))
        values[f"NDCG@{k}"] = ndcg / len(users)
        values[f"Recall@{k}"] = recall / len(users)
    values["users"] = len(users)
    return values


def popularity_metrics(X, users, truth, k=20):
    pop = np.asarray(X.sum(axis=0)).ravel()
    result = np.empty((len(users), k), dtype=np.int32)
    for ix, u in enumerate(users):
        v = pop.copy()
        v[X.indices[X.indptr[u]:X.indptr[u+1]]] = -np.inf
        best = np.argpartition(-v, k-1)[:k]
        result[ix] = best[np.argsort(-v[best])]
    return calculate_metrics(result, users, truth, (k,))


def train_model(X, args, device, label, validation=None):
    model = IndependentRecVAE(X.shape[1], args.hidden, args.latent, args.dropout).to(device)
    opt_encoder = torch.optim.Adam(model.encoder.parameters(), lr=args.lr)
    opt_decoder = torch.optim.Adam(model.decoder.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed + 17)
    pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
    best_state = None
    best_metric = -1.
    best_cycle = 0
    stale = 0
    traces = []
    start = time.time()
    outer_cycles = args.cycles
    if validation is not None:
        valid_rows, truth = validation
    for cyc in range(1, outer_cycles + 1):
        loss = train_cycle(model, X, args, device, rng, opt_encoder, opt_decoder, cyc, start)
        trace = {"cycle": cyc, "train_loss": loss}
        if validation is not None:
            candidate = recommend_topk(model, X, valid_rows, device, 20, args.infer_batch, pop)
            metric = calculate_metrics(candidate, valid_rows, truth, (20,))
            trace.update(metric)
            score = metric["NDCG@20"]
            print(f"{label} cycle={cyc} NDCG@20={score:.6f} Recall@20={metric['Recall@20']:.6f}", flush=True)
            if score > best_metric + args.min_delta:
                best_metric = score
                best_cycle = cyc
                stale = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            traces.append(trace)
            if cyc >= args.min_cycles and stale >= args.patience:
                print(f"Early stop at cycle {cyc}; best cycle={best_cycle}", flush=True)
                break
        else:
            traces.append(trace)
    if validation is not None:
        if best_state is None:
            raise RuntimeError("No valid checkpoint selected")
        model.load_state_dict(best_state)
        print(f"{label} restored best checkpoint at cycle {best_cycle} metric={best_metric:.6f}")
    else:
        best_cycle = outer_cycles
    model.eval()
    return model, traces, best_cycle


def get_args():
    ap = argparse.ArgumentParser(description="Independent RecVAE V002 for Polimi RecSys")
    ap.add_argument("--data", type=str, default="/kaggle/input")
    ap.add_argument("--output", type=str, default="/kaggle/working")
    ap.add_argument("--mode", choices=("validate", "submit", "both"), default="both")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--cycles", type=int, default=16)
    ap.add_argument("--enc-epochs", type=int, default=2)
    ap.add_argument("--dec-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=160)
    ap.add_argument("--infer-batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=600)
    ap.add_argument("--latent", type=int, default=200)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--gamma", type=float, default=0.005)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-cycles", type=int, default=6)
    ap.add_argument("--min-delta", type=float, default=0.00005)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args()
    if args.batch < 1 or args.infer_batch < 1 or args.cycles < 1:
        ap.error("Batch sizes and cycle counts must be positive")
    return args


def main():
    args = get_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; enable GPU in Kaggle")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    root, X, item_ids, targets, sample, listcol = load_dataset(args.data)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{VERSION} independent RecVAE | device={device} | users={X.shape[0]} "
          f"items={X.shape[1]} interactions={X.nnz}", flush=True)
    if device.type == "cpu" and X.shape[1] > 10000:
        print("WARNING: CPU training may be very slow; Kaggle GPU recommended", flush=True)
    summary = {
        "version": VERSION, "architecture": "RecVAE composite-prior alternating encoder/decoder",
        "seed": args.seed, "device": str(device), "input_folder": str(root),
        "users": int(X.shape[0]), "items": int(X.shape[1]), "interactions": int(X.nnz),
        "hyperparameters": vars(args),
        "protocol": "Per-user random 20% holdout; >=1 observed interaction retained, seed aligned to V001",
    }
    selected_cycles = args.cycles
    if args.mode in ("validate", "both"):
        train, holdout, eligible = split_holdout(X, args.seed)
        print(f"Holdout: {len(eligible)} eligible users, {sum(map(len, holdout.values()))} positives", flush=True)
        pop_ref = popularity_metrics(train, eligible, holdout)
        print("Popularity reference:", pop_ref, flush=True)
        model, trace, selected_cycles = train_model(train, args, device, "VALIDATION", (eligible, holdout))
        popularity = np.asarray(train.sum(axis=0)).ravel().astype(np.float32)
        max_topk = min(512, X.shape[1])
        recs = recommend_topk(model, train, eligible, device, max_topk, args.infer_batch, popularity)
        full_metrics = calculate_metrics(recs, eligible, holdout)
        print("RecVAE validation:", full_metrics, flush=True)
        groups = {}
        history_size = np.diff(train.indptr)[eligible]
        for label, selection in (
            ("history_1_4", (history_size >= 1) & (history_size <= 4)),
            ("history_5_14", (history_size >= 5) & (history_size <= 14)),
            ("history_15_plus", history_size >= 15),
        ):
            if selection.any():
                groups[label] = calculate_metrics(recs[selection, :20], eligible[selection], holdout, (20,))
        summary["validation"] = {
            "popularity": pop_ref, "RecVAE": full_metrics, "segments": groups,
            "best_cycle": selected_cycles, "trace": trace,
        }
        (out / "v002_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        del model, train
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.mode in ("submit", "both"):
        # Reset RNG before fresh full-data fit; do not inherit validation RNG state.
        random.seed(args.seed + 222)
        np.random.seed(args.seed + 222)
        torch.manual_seed(args.seed + 222)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + 222)
        final_args = copy.copy(args)
        final_args.cycles = selected_cycles
        model, trace_final, _ = train_model(X, final_args, device, "FINAL")
        popularity = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        predictions = recommend_topk(model, X, targets, device, 20, args.infer_batch, popularity)
        recommendation_str = [" ".join(map(str, item_ids.take(indices).tolist())) for indices in predictions]
        if any(len(x.split()) != 20 or len(set(x.split())) != 20 for x in recommendation_str):
            raise RuntimeError("Invalid submission size or repeated items")
        submission = sample.copy()
        submission[listcol] = recommendation_str
        filename = out / "submission_v002.csv"
        submission.to_csv(filename, index=False, quoting=csv.QUOTE_MINIMAL)
        summary["submission"] = {
            "path": str(filename), "users": len(submission),
            "final_train_cycles": selected_cycles, "final_training_trace": trace_final,
        }
        (out / "v002_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Submission saved: {filename}", flush=True)
    print(f"{VERSION} complete. All outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
