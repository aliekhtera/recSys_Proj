"""RecSys Polimi 2026 -- independent MultVAE experiment (V001).

Usage: python version_001.py --data /kaggle/input/competitions/recommender-systems-2026-competition-polimi --mode both
Dependencies: numpy, pandas, scipy, torch
Does NOT use any previous rounds, weights, cached recommendations or external datasets.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


def find_data(path):
    p = Path(path)
    files = ('data_train.csv', 'data_target_users_test.csv', 'alg_sample_submission.csv')
    if all((p / n).is_file() for n in files):
        return p
    found = [q for q in p.rglob('data_train.csv') if all((q.parent / n).is_file() for n in files)]
    if len(found) != 1:
        raise FileNotFoundError(f'Expected exactly one competition input folder, found {len(found)} under {p}')
    return found[0].parent


def load_data(root):
    train = pd.read_csv(root / 'data_train.csv')
    test = pd.read_csv(root / 'data_target_users_test.csv')
    sample = pd.read_csv(root / 'alg_sample_submission.csv')
    if train.shape[1] < 2:
        raise ValueError('Training CSV needs user/item columns')
    def detect(columns, purpose):
        for c in columns:
            lc = str(c).strip().lower().replace('_', '')
            if purpose == 'user' and lc in ('userid', 'user', 'uid'):
                return c
            if purpose == 'item' and lc in ('itemid', 'item', 'iid'):
                return c
        return None
    ucol = detect(train.columns, 'user') or train.columns[0]
    icol = detect(train.columns, 'item') or train.columns[1]
    tcol = detect(test.columns, 'user') or test.columns[0]
    scol = detect(sample.columns, 'user') or sample.columns[0]
    listcol = next((c for c in sample.columns if str(c).lower() == 'item_list'), sample.columns[-1])
    users = pd.Index(pd.concat([train[ucol], test[tcol], sample[scol]], ignore_index=True).dropna().unique())
    items = pd.Index(train[icol].dropna().unique())
    u = users.get_indexer(train[ucol]); i = items.get_indexer(train[icol])
    good = (u >= 0) & (i >= 0)
    X = sp.csr_matrix((np.ones(int(good.sum()), np.float32), (u[good], i[good])), shape=(len(users), len(items)))
    X.data[:] = 1
    X.sort_indices()
    targets = users.get_indexer(sample[scol])
    if (targets < 0).any():
        raise ValueError('Submission contains unrecognized target users')
    if len(items) <= 20:
        raise ValueError('Need more than 20 catalog items')
    return X, users, items, targets, sample, listcol


def leave_out(X, seed, fraction=.20):
    rng = np.random.default_rng(seed)
    visible = X.copy().tolil()
    hold = {}
    eligible = np.flatnonzero(np.diff(X.indptr) >= 2)
    for u in eligible:
        h = X.indices[X.indptr[u]:X.indptr[u + 1]]
        n = min(len(h) - 1, max(1, int(round(len(h) * fraction))))
        chosen = rng.choice(h, n, replace=False)
        hold[int(u)] = set(map(int, chosen))
        visible.rows[u] = sorted(set(map(int, h)) - hold[int(u)])
        visible.data[u] = [1.] * len(visible.rows[u])
    return visible.tocsr(), hold, eligible


class MultiVAE(nn.Module):
    def __init__(self, items, hidden=600, latent=200, dropout=.5):
        super().__init__()
        self.dropout = dropout
        self.encoder = nn.Sequential(nn.Linear(items, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Linear(hidden, items))

    def forward(self, x, sample=True):
        x = F.normalize(x, p=2, dim=1)
        x = F.dropout(x, p=self.dropout, training=self.training)
        z = self.encoder(x)
        mu, logvar = self.mu(z), self.logvar(z)
        if sample:
            z = mu + torch.randn_like(mu) * torch.exp(.5 * logvar)
        else:
            z = mu
        return self.decoder(z), mu, logvar


def to_dense(X, rows, device):
    return torch.as_tensor(X[rows].toarray(), dtype=torch.float32, device=device)


def train_vae(X, args, device, label):
    model = MultiVAE(X.shape[1], args.hidden, args.latent, args.dropout).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    active = np.flatnonzero(np.diff(X.indptr) > 0)
    t = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(active)
        total = 0.
        for begin in range(0, len(order), args.batch):
            rows = order[begin:begin + args.batch]
            x = to_dense(X, rows, device)
            logits, mu, logvar = model(x)
            recon = -torch.sum(F.log_softmax(logits, dim=-1) * x, dim=-1).mean()
            kl = (-.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)).mean()
            anneal = min(args.beta, (epoch - 1) / max(args.anneal_epochs, 1) * args.beta)
            loss = recon + anneal * kl
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += float(loss.detach()) * len(rows)
        print(f'{label} epoch {epoch}/{args.epochs} loss={total/max(len(active),1):.5f} elapsed={time.time()-t:.1f}s', flush=True)
    return model


@torch.inference_mode()
def recommend(model, X, rows, device, k, batch):
    model.eval()
    result = np.empty((len(rows), k), np.int32)
    for begin in range(0, len(rows), batch):
        r = np.asarray(rows[begin:begin+batch])
        scores, _, _ = model(to_dense(X, r, device), sample=False)
        scores = scores.cpu().numpy()
        for j, u in enumerate(r):
            seen = X.indices[X.indptr[u]:X.indptr[u+1]]
            scores[j, seen] = -np.inf
            if np.isfinite(scores[j]).sum() < k:
                raise ValueError(f'User {u}: fewer than {k} unseen candidate items')
            inds = np.argpartition(-scores[j], k-1)[:k]
            inds = inds[np.argsort(-scores[j, inds], kind='stable')]
            result[begin+j] = inds
    return result


def metrics(recs, rows, truth):
    discounts = 1 / np.log2(np.arange(2, recs.shape[1] + 2))
    ndcg = recall = 0.
    for row, u in zip(recs, rows):
        positives = truth[int(u)]
        hits = np.fromiter((i in positives for i in row), dtype=np.float64)
        dcg = (hits * discounts).sum()
        ideal = discounts[:min(len(positives), len(row))].sum()
        ndcg += dcg / ideal if ideal else 0.
        recall += hits.sum() / len(positives) if positives else 0.
    return {'users': int(len(rows)), 'NDCG@20': ndcg / len(rows), 'Recall@20': recall / len(rows)}


def popularity(X, rows, k):
    counts = np.asarray(X.sum(axis=0)).ravel()
    out = np.empty((len(rows), k), np.int32)
    for j,u in enumerate(rows):
        s = counts.copy()
        s[X.indices[X.indptr[u]:X.indptr[u+1]]] = -np.inf
        ix = np.argpartition(-s, k-1)[:k]
        out[j] = ix[np.argsort(-s[ix])]
    return out


def itemknn(X, rows, k, neighbors=100, block=512):
    # Reference implementation: normalized co-occurrence, sparse top-neighbor rows.
    norms = np.sqrt(np.asarray(X.power(2).sum(axis=0)).ravel())
    norm_inv = np.zeros_like(norms)
    np.divide(1., norms, out=norm_inv, where=norms>0)
    normalized = (X @ sp.diags(norm_inv)).tocsr()
    scores = (normalized.T @ normalized).tolil()
    scores.setdiag(0)
    scores = scores.tocsr()
    indptr, indices, data = [0], [], []
    for i in range(scores.shape[0]):
        a,b = scores.indptr[i:i+2]
        cols,vals = scores.indices[a:b], scores.data[a:b]
        if len(vals)>neighbors:
            ix = np.argpartition(-vals, neighbors-1)[:neighbors]
            cols,vals = cols[ix],vals[ix]
        indices.extend(cols.tolist()); data.extend(vals.tolist()); indptr.append(len(indices))
    top = sp.csr_matrix((np.asarray(data,np.float32),np.asarray(indices,np.int32),np.asarray(indptr,np.int32)),shape=scores.shape)
    del scores,normalized
    out = np.empty((len(rows),k),np.int32)
    popular = np.asarray(X.sum(axis=0)).ravel()
    for a in range(0,len(rows),block):
        rr=rows[a:a+block]
        dense=(X[rr]@top).toarray()
        for j,u in enumerate(rr):
            dense[j,X.indices[X.indptr[u]:X.indptr[u+1]]]=-np.inf
            # Deterministic popularity tie-break for cold items
            valid = np.isfinite(dense[j])
            dense[j,valid] += 1e-8 * popular[valid]
            ix=np.argpartition(-dense[j],k-1)[:k]
            out[a+j] = ix[np.argsort(-dense[j,ix])]
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='/kaggle/input')
    ap.add_argument('--output',default='/kaggle/working')
    ap.add_argument('--mode',choices=['validate','submit','both'],default='both')
    ap.add_argument('--seed',type=int,default=20261220)
    ap.add_argument('--epochs',type=int,default=35)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--hidden',type=int,default=600)
    ap.add_argument('--latent',type=int,default=200)
    ap.add_argument('--dropout',type=float,default=.5)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--beta',type=float,default=.2)
    ap.add_argument('--anneal-epochs',type=int,default=25)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=ap.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(args.seed)
    root=find_data(args.data)
    X,users,items,targets,sample,listcol=load_data(root)
    output=Path(args.output);output.mkdir(exist_ok=True,parents=True)
    print(f'V001 independent MultVAE, device={device}, users={X.shape[0]} items={X.shape[1]} interactions={X.nnz}',flush=True)
    summary={'version':'V001','architecture':'MultVAE','seed':args.seed,'input_folder':str(root),'device':str(device)}
    if args.mode in ('validate','both'):
        train,truth,eligible=leave_out(X,args.seed)
        print(f'Validation users={len(eligible)}; holdout interactions={sum(map(len,truth.values()))}')
        # Two transparent non-neural references for interpreting VAE performance.
        results={}
        results['Popularity']=metrics(popularity(train,eligible,20),eligible,truth)
        print('Popularity',results['Popularity'],flush=True)
        results['ItemKNN']=metrics(itemknn(train,eligible,20),eligible,truth)
        print('ItemKNN',results['ItemKNN'],flush=True)
        model=train_vae(train,args,device,'VALIDATION')
        results['MultVAE']=metrics(recommend(model,train,eligible,device,20,args.batch),eligible,truth)
        print('MultVAE',results['MultVAE'],flush=True)
        summary['validation']=results
        (output/'v001_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        del model
        if device.type=='cuda': torch.cuda.empty_cache()
    if args.mode in ('submit','both'):
        model=train_vae(X,args,device,'FINAL')
        predictions=recommend(model,X,targets,device,20,args.batch)
        # Preserve official sample ordering and header.
        formatted=[' '.join(map(str,items.take(rec).tolist())) for rec in predictions]
        submission=sample.copy()
        submission[listcol]=formatted
        path=output/'submission_v001.csv'
        submission.to_csv(path,index=False,quoting=csv.QUOTE_MINIMAL)
        assert len(submission)==len(sample)
        assert all(len(s.split())==20 and len(set(s.split()))==20 for s in formatted)
        print(f'Submission saved: {path}',flush=True)
    print('V001 complete',flush=True)


if __name__=='__main__':
    main()
