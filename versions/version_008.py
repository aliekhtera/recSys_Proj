"""V008: learned graph and masked-history retrieval, local ridge, calibrated LTR.
Self-contained implementation. See README_V008.md for references and protocol.
"""
from __future__ import annotations
import argparse, csv, gc, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

VERSION = "V008"
PATCH = "full_ease_graph_evidence"
CHANNELS = ("bm25", "rp3", "userknn", "ridge", "slim", "ease", "ials", "masked_ae")
DISC = 1 / np.log2(np.arange(2, 22))
def log(s): print(s, flush=True)
def write_json(p, d):
    p = Path(p); tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x,np.generic) else str(x)))
    os.replace(tmp,p)
def digest(x):
    h = hashlib.sha256()
    for a in (np.asarray(x.shape), x.indptr, x.indices, x.data): h.update(a.tobytes())
    return h.hexdigest()
def row(x, u): return x.indices[x.indptr[u]:x.indptr[u+1]]
def degrees(x): return np.asarray(x.sum(axis=0)).ravel().astype(np.float32)
def load_data(p):
    p=Path(p)
    f=pd.read_csv(p/"data_train.csv",usecols=["UserID","ItemID"])
    t=pd.read_csv(p/"data_target_users_test.csv",usecols=["UserID"]).UserID
    s=pd.read_csv(p/"alg_sample_submission.csv",dtype={"UserID":str})
    assert not f.isna().any().any() and not t.isna().any()
    assert list(s.columns)==["UserID","item_list"] and not s.UserID.duplicated().any()
    assert not t.duplicated().any() and set(t.astype(str))==set(s.UserID)
    f=f.drop_duplicates()
    us=np.union1d(f.UserID,t); it=np.unique(f.ItemID)
    x=sp.csr_matrix((np.ones(len(f),np.float32),(np.searchsorted(us,f.UserID),np.searchsorted(it,f.ItemID))),shape=(len(us),len(it)))
    x.sort_indices()
    lookup={str(v):i for i,v in enumerate(us)}
    target=np.array([lookup[v] for v in s.UserID],dtype=np.int32)
    return x,us,it,target,s
def split(x, seed, fraction=.2):
    # Global edge permutation; no adjustment of the outer split.
    mask=np.zeros(x.nnz,bool); mask[np.random.default_rng(seed).permutation(x.nnz)[:round(x.nnz*fraction)]]=True
    rr=np.repeat(np.arange(x.shape[0]),np.diff(x.indptr))
    def make(m):
        z=sp.csr_matrix((x.data[m],(rr[m],x.indices[m])),shape=x.shape); z.sort_indices(); return z
    a,b=make(~mask),make(mask)
    assert a.multiply(b).nnz==0 and a.nnz+b.nnz==x.nnz
    return a,b
def eligible(v, users): return users[np.diff(v.indptr)[users]>0]
def sample_users(users,n,seed):
    return np.sort(np.random.default_rng(seed).choice(users,min(n,len(users)),replace=False))
def metric(recs, v, users):
    scores=[]; rs=[]; hits=total=0
    for u,r in zip(users,recs):
        p=row(v,int(u))
        if not len(p): continue
        r=np.asarray(r)[:20]; hit=np.isin(r,p)
        scores.append(float(hit@DISC[:len(r)]/DISC[:min(20,len(p))].sum()))
        rs.append(float(hit.sum()/len(p))); hits+=int(hit.sum()); total+=len(p)
    return {"NDCG@20":float(np.mean(scores)) if scores else 0.,"Recall@20":float(np.mean(rs)) if rs else 0.,"users":len(scores),"hits_at_20":hits,"positives":total}
def coverage(recs,v,users,k):
    total=hits=0; oracle=[]
    for u,r in zip(users,recs):
        p=row(v,int(u))
        if not len(p): continue
        h=int(np.isin(np.asarray(r)[:k],p).sum()); hits+=h; total+=len(p)
        oracle.append(float(DISC[:min(h,20)].sum()/DISC[:min(len(p),20)].sum()))
    return {"micro_recall":hits/max(1,total),"oracle_ndcg_at_20":float(np.mean(oracle)) if oracle else 0.,"hits":hits,"positives":total}
def top(a,k):
    k=min(k,len(a))
    if k==0:return np.empty(0,np.int32)
    idx=np.argpartition(a,-k)[-k:] if k<len(a) else np.arange(len(a))
    return idx[np.lexsort((idx,-a[idx]))].astype(np.int32)
def prune(m,k):
    m=m.tocsr(); ids=[]; vals=[]; ptr=[0]
    for i in range(m.shape[0]):
        a,b=m.indptr[i:i+2]; z=top(m.data[a:b],k)
        ids.append(m.indices[a:b][z]); vals.append(m.data[a:b][z]); ptr.append(ptr[-1]+len(z))
    z=sp.csr_matrix((np.concatenate(vals),np.concatenate(ids),np.asarray(ptr)),shape=m.shape); z.sort_indices();return z
def zero_diagonal_block(m,start):
    # Rectangular row slice of square matrix.
    m=m.tocsr()
    for r in range(m.shape[0]):
        a,b=m.indptr[r:r+2]; ix=np.flatnonzero(m.indices[a:b]==start+r)
        if len(ix): m.data[a+ix]=0
    m.eliminate_zeros();return m
def chunksim(left,right,k,block=256,row_norm=False,col_weight=None):
    blocks=[]
    for i in range(0,left.shape[0],block):
        m=zero_diagonal_block(left[i:i+block]@right,i)
        if col_weight is not None: m=m.multiply(col_weight[None,:]).tocsr()
        if row_norm:
            n=np.sqrt(np.maximum(np.asarray(m.power(2).sum(1)).ravel(),1e-12))
            m=sp.diags(1/n)@m
        blocks.append(prune(m,k))
    return sp.vstack(blocks,format="csr",dtype=np.float32)
def classic(x,name,c):
    deg=degrees(x); ud=np.diff(x.indptr).astype(np.float32)
    if name=="bm25":
        k1,b=1.2,c["b"]
        idf=np.log1p((x.shape[0]-deg+.5)/(deg+.5))
        w=sp.diags((k1+1)/(1+k1*(1-b+b*ud/max(ud.mean(),1))))@x@sp.diags(idf)
        w=w.tocsr()
        return chunksim(w.T.tocsr(),w,c["k"],row_norm=True)
    if name=="rp3":
        a,b=c["alpha"],c["beta"]
        ui=sp.diags(np.maximum(ud,1)**(-a))@x
        iu=sp.diags(np.maximum(deg,1)**(-a))@x.T
        return chunksim(iu.tocsr(),ui.tocsr(),c["k"],col_weight=np.maximum(deg,1)**(-b))
    if name=="userknn":
        z=(sp.diags(np.maximum(ud,1)**(-.5))@x).tocsr()
        return chunksim(z,z.T.tocsr(),c["k"])
    raise ValueError(name)
def solve_linear_cpu(system,rhs):
    """Exact batched linear solve on CPU, with one RHS per system."""
    if not (np.isfinite(system).all() and np.isfinite(rhs).all()):
        raise ValueError("Non-finite linear system")
    w=np.linalg.solve(np.ascontiguousarray(system),np.ascontiguousarray(rhs)[...,None]).squeeze(-1)
    if not np.isfinite(w).all():
        raise ValueError("Non-finite linear solution")
    return w
def local_ridge(x,c,device):
    """Per-target ridge on co-occurring neighbors; signed weights, zero self.
    Exact solution of the restricted regression, not full EASE or SLIM."""
    log("Local ridge: CPU LAPACK solver")
    deg=degrees(x); gram=(x.T@x).tocsr(); gram.sort_indices()
    k=min(c["k"],x.shape[1]-1); src=[]; dst=[]; val=[]
    for start in range(0,x.shape[1],128):
        stop=min(start+128,x.shape[1]); ns=[]; valid=[]
        for i in range(start,stop):
            a,b=gram.indptr[i:i+2]; j=gram.indices[a:b]; d=gram.data[a:b]
            ok=j!=i; j=j[ok]; d=d[ok]; choice=top(d/np.sqrt(np.maximum(deg[j],1)),k)
            n=j[choice]; ns.append(np.pad(n,(0,k-len(n)),constant_values=0)); valid.append(np.arange(k)<len(n))
        n=np.asarray(ns); ok=np.asarray(valid); target=np.arange(start,stop)
        if k==0: continue
        # Gather small Gram systems without creating a catalogue-sized dense matrix.
        aa=np.broadcast_to(n[:,:,None],(len(n),k,k)).ravel()
        bb=np.broadcast_to(n[:,None,:],(len(n),k,k)).ravel()
        g=np.asarray(gram[aa,bb]).reshape(len(n),k,k).astype(np.float32)
        rhs=np.asarray(gram[n.ravel(),np.repeat(target,k)]).reshape(len(n),k).astype(np.float32)
        g*=ok[:,:,None]*ok[:,None,:]; rhs*=ok
        g[:,np.arange(k),np.arange(k)]+=c["reg"]
        # Small regularized systems use CPU LAPACK. Avoid the CUDA linalg
        # solver, which raised an illegal-address error on the Kaggle runtime.
        ww=solve_linear_cpu(g,rhs)
        src.append(n[ok]); dst.append(np.broadcast_to(target[:,None],n.shape)[ok]); val.append(ww[ok])
        if start%4096==0: log(f"Local ridge: {stop}/{x.shape[1]} targets")
    return sp.csr_matrix((np.concatenate(val),(np.concatenate(src),np.concatenate(dst))),shape=(x.shape[1],x.shape[1]),dtype=np.float32)
_DISPLAYS = {}
def display_plot(path, draw, live=False):
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(10,4)); draw(fig); fig.tight_layout(); fig.savefig(path,dpi=130)
    if live:
        try:
            from IPython import get_ipython
            from IPython.display import display
            if get_ipython() is not None:
                key=str(path)
                if key in _DISPLAYS: _DISPLAYS[key].update(fig)
                else: _DISPLAYS[key]=display(fig,display_id=True)
        except Exception: pass
    plt.close(fig)
def plot_trace(out,name,trace,live):
    pd.DataFrame(trace).to_csv(out/f"v008_{name}_trace.csv",index=False)
    def draw(fig):
        ax=fig.add_subplot(121); ep=[r["epoch"] for r in trace]
        ax.plot(ep,[r["train_loss"] for r in trace],label="Train objective")
        if "val_loss" in trace[-1]: ax.plot(ep,[r["val_loss"] for r in trace],label="Held-out objective")
        ax.set(xlabel="Epoch",ylabel="Loss",title=name); ax.legend()
        ax=fig.add_subplot(122)
        if "ndcg" in trace[-1]:
            ax.plot(ep,[r["ndcg"] for r in trace],label="Validation NDCG@20")
            ax.plot(ep,[r["recall"] for r in trace],label="Validation Recall@20")
            ax.legend()
        else: ax.text(.5,.5,"Fixed-epoch refit (no validation labels)",ha="center",transform=ax.transAxes)
        ax.set(xlabel="Epoch",title="Ranking validation")
    display_plot(out/f"v008_{name}_training.png",draw,live)
def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def atomic_torch(path,obj):
    import torch
    tmp=path.with_suffix(".tmp");torch.save(obj,tmp);os.replace(tmp,path)
def adjacency(x,device):
    import torch
    u,i=x.nonzero(); n,m=x.shape
    d1=np.maximum(np.diff(x.indptr),1);d2=np.maximum(degrees(x),1)
    w=(1/np.sqrt(d1[u]*d2[i])).astype(np.float32)
    indices=np.vstack((np.r_[u,n+i],np.r_[n+i,u]))
    return torch.sparse_coo_tensor(torch.as_tensor(indices,device=device),torch.as_tensor(np.r_[w,w],device=device),(n+m,n+m)).coalesce()
def make_model(x,name,c,device):
    import torch
    from torch import nn
    import torch.nn.functional as F
    n,m=x.shape; d=c["dim"]
    if name=="lightgcn":
        class Graph(nn.Module):
            def __init__(self):
                super().__init__();self.e=nn.Parameter(torch.randn(n+m,d)*.05)
            def forward(self,adj):
                z=self.e; total=z
                for _ in range(c["layers"]):
                    z=torch.sparse.mm(adj,z);total=total+z
                return total/(c["layers"]+1)
        return Graph().to(device)
    class MaskedAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc=nn.Linear(m,d,bias=False);self.hidden=nn.Linear(d,d);self.dec=nn.Linear(d,m)
        def forward(self,x):
            h=self.enc(F.normalize(x,p=2,dim=1));h=h+F.gelu(self.hidden(h))
            return self.dec(h)
    return MaskedAE().to(device)
def negatives(x,us,rng,seen):
    # Negatives are unobserved, not known dislikes.
    j=rng.integers(x.shape[1],size=len(us))
    for ix,u in enumerate(us):
        while j[ix] in seen[int(u)]:j[ix]=rng.integers(x.shape[1])
    return j
def neural_scores(x,name,model,device,adj=None):
    import torch
    model.eval()
    if name=="lightgcn":
        with torch.no_grad(): e=model(adj if adj is not None else adjacency(x,device)); u,i=e[:x.shape[0]],e[x.shape[0]:]
        return lambda ids:(u[torch.as_tensor(ids,device=device)]@i.T).cpu().numpy()
    def f(ids):
        with torch.no_grad():return model(torch.as_tensor(x[ids].toarray(),device=device)).cpu().numpy()
    return f
def mask_scores(a,x,us):
    a=np.asarray(a,dtype=np.float32).copy()
    pop=degrees(x);a[:,pop==0]=-np.inf
    for j,u in enumerate(us):
        h=row(x,int(u))
        if len(h):a[j,h]=-np.inf
        else:a[j,pop>0]=np.log1p(pop[pop>0])
    return a
def score_top(f,x,us,k,batch):
    results=[]
    for start in range(0,len(us),batch):
        uu=us[start:start+batch]; a=mask_scores(f(uu),x,uu)
        for r in a:
            z=top(r,k);results.append(z[np.isfinite(r[z])])
    return results
def neural_train(x,name,c,args,device,stage,truth=None,users=None):
    import torch
    import torch.nn.functional as F
    from tqdm.auto import tqdm
    set_seed(args.seed); rng=np.random.default_rng(args.seed)
    model=make_model(x,name,c,device); opt=torch.optim.AdamW(model.parameters(),lr=c["lr"],weight_decay=c["reg"] if name=="masked_ae" else 0.)
    adj=adjacency(x,device) if name=="lightgcn" else None
    pu,pi=x.nonzero(); seen=[set(row(x,u)) for u in range(x.shape[0])]
    keep=np.diff(x.indptr)<x.shape[1]; ix=keep[pu];pu,pi=pu[ix],pi[ix]
    active=np.flatnonzero(np.diff(x.indptr)>=2)
    if name=="masked_ae" and not len(active): raise ValueError("No users with two visible interactions")
    trace=[]; best=-1.; best_epoch=0; bad=0; updates=0
    key=hashlib.sha256(json.dumps([VERSION,digest(x),name,c,stage,args.seed,digest(truth) if truth is not None else None,users.tolist() if users is not None else None,args.patience,args.min_epochs,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:24]
    ck=Path(args.checkpoint_dir)/key;ck.mkdir(parents=True,exist_ok=True)
    last=ck/"last.pt"; bp=ck/"best.pt"; start=1
    if not args.no_resume and args.resume_from!="none" and last.exists() and bp.exists():
        z=torch.load(last,map_location=device,weights_only=False);model.load_state_dict(z["model"]);opt.load_state_dict(z["opt"])
        trace=z["trace"];best=z["best"];best_epoch=z["best_epoch"];bad=z["bad"];updates=z["updates"];start=z["epoch"]+1
        rng.bit_generator.state=z["rng"];torch.set_rng_state(z["torch_rng"].cpu())
        if device.type=="cuda" and z["cuda_rng"] is not None:torch.cuda.set_rng_state_all([p.cpu() for p in z["cuda_rng"]])
        if z.get("finished"):start=c["epochs"]+1
        log(f"{stage}/{name}: resuming at epoch {start}")
    # Held-out objective uses fixed pairs/targets, never used for gradient updates.
    if truth is not None and name=="lightgcn":
        vu=[];vp=[];vn=[]; vr=np.random.default_rng(814)
        for u in users:
            pos=row(truth,int(u)); blocked=seen[int(u)]|set(pos)
            if len(blocked)>=x.shape[1]:continue
            for p in pos:
                j=int(vr.integers(x.shape[1]))
                while j in blocked:j=int(vr.integers(x.shape[1]))
                vu.append(u);vp.append(p);vn.append(j)
        vu,vp,vn=[torch.as_tensor(a,dtype=torch.long,device=device) for a in (vu,vp,vn)]
    for ep in range(start,c["epochs"]+1):
        model.train(); total=0.; count=0
        order=rng.permutation(len(pu)) if name=="lightgcn" else rng.permutation(active)
        batch=args.graph_batch if name=="lightgcn" else args.ae_batch
        bar=tqdm(range(0,len(order),batch),desc=f"{stage} {name} {ep}/{c['epochs']}",leave=False,disable=args.no_tqdm,mininterval=1.0)
        for a in bar:
            ids=order[a:a+batch];opt.zero_grad(set_to_none=True)
            if name=="lightgcn":
                u,p=pu[ids],pi[ids]; neg=negatives(x,u,rng,seen)
                u,p,neg=[torch.as_tensor(q,dtype=torch.long,device=device) for q in (u,p+x.shape[0],neg+x.shape[0])]
                e=model(adj); delta=(e[u]*(e[p]-e[neg])).sum(-1)
                objective=F.softplus(-delta).mean()
                reg=(model.e[u].square().sum(-1)+model.e[p].square().sum(-1)+model.e[neg].square().sum(-1)).mean()
                loss=objective+c["reg"]*reg; weight=len(ids)
            else:
                xb=x[ids].toarray(); target=np.zeros_like(xb)
                for j,u in enumerate(ids):
                    items=row(x,int(u)); m=min(len(items)-1,max(1,round(len(items)*c["mask"])))
                    hide=rng.choice(items,m,replace=False); xb[j,hide]=0;target[j,hide]=1
                inp=torch.as_tensor(xb,device=device); y=torch.as_tensor(target,device=device)
                logits=model(inp).masked_fill(inp.bool(),-1e9)
                objective=-(F.log_softmax(logits,dim=1)*y).sum()/y.sum().clamp_min(1)
                loss=objective;weight=int(target.sum())
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();updates+=1
            total+=float(objective.detach())*weight;count+=weight
            bar.set_postfix(loss=f"{total/max(1,count):.4f}",updates=updates)
        r={"epoch":ep,"train_loss":total/max(1,count),"optimizer_updates":updates}
        if truth is not None:
            f=neural_scores(x,name,model,device,adj)
            rec=score_top(f,x,users,20,args.infer_batch); m=metric(rec,truth,users)
            r.update(ndcg=m["NDCG@20"],recall=m["Recall@20"])
            with torch.no_grad():
                if name=="lightgcn":
                    e=model(adj);vl=F.softplus(-(e[vu]*(e[vp+x.shape[0]]-e[vn+x.shape[0]])).sum(-1)).mean().item() if len(vu) else 0.
                else:
                    vl=cnt=0.
                    for a in range(0,len(users),args.infer_batch):
                        u=users[a:a+args.infer_batch]; xx=torch.as_tensor(x[u].toarray(),device=device); yy=torch.as_tensor(truth[u].toarray(),device=device)
                        ll=F.log_softmax(model(xx).masked_fill(xx.bool(),-1e9),dim=1)
                        vl+=float(-(ll*yy).sum());cnt+=float(yy.sum())
                    vl/=max(1,cnt)
            r["val_loss"]=float(vl)
            better=r["ndcg"]>best+args.min_delta
        else:better=True
        trace.append(r)
        if better:
            best=r.get("ndcg",0.);best_epoch=ep;bad=0;atomic_torch(bp,{"model":model.state_dict()})
        else:bad+=1
        stop=ep>=c["epochs"] or (truth is not None and ep>=args.min_epochs and bad>=args.patience)
        atomic_torch(last,{"model":model.state_dict(),"opt":opt.state_dict(),"trace":trace,"best":best,"best_epoch":best_epoch,"bad":bad,"updates":updates,"epoch":ep,"rng":rng.bit_generator.state,"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None,"finished":stop})
        log(f"{stage}/{name} {r}")
        plot_trace(args.out,f"{stage}_{name}",trace,args.live and truth is not None)
        if stop:break
    if not bp.exists():raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(torch.load(bp,map_location=device,weights_only=False)["model"])
    if trace:plot_trace(args.out,f"{stage}_{name}",trace,False)
    return neural_scores(x,name,model,device,adj),best_epoch,trace
def fit_ials(x,c,args,device,stage,truth=None,users=None):
    """Implicit ALS: exact alternating regularized confidence-weighted solves."""
    import torch
    set_seed(args.seed)
    log(f"{stage}/ials: {device} Gram products, CPU LAPACK solves")
    n,m=x.shape; d=c["dim"]; alpha=c["alpha"]; reg=c["reg"]
    U=torch.zeros(n,d,device=device); V=torch.randn(m,d,device=device)*.01
    xt=x.T.tocsr(); pu,pi=x.nonzero()
    pu=torch.as_tensor(pu,device=device);pi=torch.as_tensor(pi,device=device)
    eye=torch.eye(d,device=device)
    trace=[]; best=-1.; best_epoch=0;bad=0;start=1
    key=hashlib.sha256(json.dumps([VERSION,"ials",digest(x),c,stage,args.seed,digest(truth) if truth is not None else None,users.tolist() if users is not None else None,args.patience,args.min_epochs,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:24]
    ck=Path(args.checkpoint_dir)/key;ck.mkdir(parents=True,exist_ok=True);last=ck/"last.pt";bp=ck/"best.pt"
    if not args.no_resume and args.resume_from!="none" and last.exists() and bp.exists():
        z=torch.load(last,map_location=device,weights_only=False)
        U,V=z["U"],z["V"];trace=z["trace"];best=z["best"];best_epoch=z["best_epoch"];bad=z["bad"]
        start=c["epochs"]+1 if z["finished"] else z["epoch"]+1
        log(f"{stage}/ials: resuming at epoch {start}")
    def update(mat,Y):
        out=torch.zeros((mat.shape[0],d),device=device); base=Y.T@Y+reg*eye
        counts=np.diff(mat.indptr); order=np.argsort(counts,kind="stable");order=order[counts[order]>0]
        for st in range(0,len(order),128):
            ids=order[st:st+128]; width=int(counts[ids].max())
            # Length-sorted batches cap temporary memory; large rows use smaller chunks.
            sub=max(1,min(128,2_000_000//max(1,width*d)))
            for a in range(0,len(ids),sub):
                ii=ids[a:a+sub]; w=int(counts[ii].max())
                ix=np.zeros((len(ii),w),np.int64); mask=np.zeros((len(ii),w),np.float32)
                for j,u in enumerate(ii):
                    z=row(mat,int(u));ix[j,:len(z)]=z;mask[j,:len(z)]=1
                yy=Y[torch.as_tensor(ix,device=device)]*torch.as_tensor(mask,device=device)[...,None]
                system=base[None]+alpha*torch.bmm(yy.transpose(1,2),yy)
                rhs=(1+alpha)*yy.sum(1)
                # Keep factor matrices and Gram products on the selected device,
                # but perform the small exact solves with CPU LAPACK.
                solution=solve_linear_cpu(system.detach().cpu().numpy(),rhs.detach().cpu().numpy())
                out[torch.as_tensor(ii,device=device)]=torch.as_tensor(solution,dtype=Y.dtype,device=device)
        return out
    def make_score(U,V):
        return lambda ids:(U[torch.as_tensor(ids,device=device)]@V.T).cpu().numpy()
    with torch.no_grad():
        for ep in range(start,c["epochs"]+1):
            U=update(x,V);V=update(xt,U)
            # All-pairs implicit objective, without materializing the score matrix.
            baseline=((U.T@U)*(V.T@V)).sum()
            pred=(U[pu]*V[pi]).sum(1)
            objective=baseline+((1+alpha)*(1-pred).square()-pred.square()).sum()+reg*(U.square().sum()+V.square().sum())
            r={"epoch":ep,"train_loss":float(objective/max(1,x.nnz))}
            if truth is not None:
                mm=metric(score_top(make_score(U,V),x,users,20,args.infer_batch),truth,users)
                r.update(ndcg=mm["NDCG@20"],recall=mm["Recall@20"])
                better=r["ndcg"]>best+args.min_delta
            else:better=True
            trace.append(r)
            if better:best=r.get("ndcg",0.);best_epoch=ep;bad=0;atomic_torch(bp,{"U":U,"V":V})
            else:bad+=1
            stop=ep>=c["epochs"] or (truth is not None and ep>=min(args.min_epochs,6) and bad>=args.patience)
            atomic_torch(last,{"U":U,"V":V,"epoch":ep,"trace":trace,"best":best,"best_epoch":best_epoch,"bad":bad,"finished":stop})
            log(f"{stage}/ials {r}");plot_trace(args.out,f"{stage}_ials",trace,args.live and truth is not None)
            if stop:break
        z=torch.load(bp,map_location=device,weights_only=False)
    if trace:plot_trace(args.out,f"{stage}_ials",trace,False)
    return make_score(z["U"],z["V"]),best_epoch,trace
def block_split(x, users, seed, fraction=.2):
    """Mask a random 20% within the query block; other users stay visible."""
    rng=np.random.default_rng(seed); mask=np.zeros(x.nnz,bool)
    for u in users:
        a,b=x.indptr[int(u):int(u)+2]; n=b-a
        if n>=2:
            k=min(n-1,max(1,int(round(n*fraction))))
            mask[a+rng.choice(n,k,replace=False)]=True
        elif n==1 and rng.random()<fraction: mask[a]=True
    rr=np.repeat(np.arange(x.shape[0]),np.diff(x.indptr))
    def make(m):
        a=sp.csr_matrix((x.data[m],(rr[m],x.indices[m])),shape=x.shape);a.sort_indices();return a
    tr,y=make(~mask),make(mask)
    assert tr.multiply(y).nnz==0 and tr.nnz+y.nnz==x.nnz
    return tr,y

def full_ease(x,reg):
    """Exact EASE unseen-item scores through the smaller user-space inverse.
    Q=(XX^T+lambda I)^-1; score unseen j for user u is
    -lambda*(Q X)[u,j]/(1-x_j^T Q x_j). No item-square dense matrix.
    """
    from scipy.linalg.lapack import spotrf,spotri
    n,m=x.shape
    log(f"Full EASE: {n} x {n} CPU inverse, lambda={reg}")
    q=np.empty((n,n),dtype=np.float32,order="F"); xt=x.T.tocsr()
    for st in range(0,n,256):
        q[st:st+256]=(x[st:st+256]@xt).toarray()
    q[np.diag_indices(n)]+=reg
    q,info=spotrf(q,lower=1,overwrite_a=1,clean=0)
    if info:raise RuntimeError(f"EASE Cholesky failed: {info}")
    q,info=spotri(q,lower=1,overwrite_c=1)
    if info:raise RuntimeError(f"EASE inverse failed: {info}")
    # Mirror the computed triangle without an n-by-n temporary.
    for st in range(0,n,128):
        end=min(n,st+128)
        q[st:end,st:end]=np.tril(q[st:end,st:end])+np.tril(q[st:end,st:end],-1).T
        if end<n:q[st:end,end:]=q[end:,st:end].T
    denom=np.ones(m,np.float32)
    for j in range(m):
        ids=row(xt,j); total=0.
        for st in range(0,len(ids),128):
            total+=float(q[np.ix_(ids[st:st+128],ids)].sum(dtype=np.float64))
        denom[j]=1.-total
    if not np.isfinite(denom).all() or np.min(denom)<=0:raise ValueError("Invalid EASE diagonal")
    log(f"Full EASE ready: denominator range {denom.min():.6g}..{denom.max():.6g}")
    def score(ids):
        # This expression is exact for unseen pairs; seen scores are masked downstream.
        return (-float(reg)*(xt@np.ascontiguousarray(q[ids].T)).T/denom).astype(np.float32)
    return score

def slim_local(x,c):
    """Nonnegative neighborhood-restricted SLIM via proximal FISTA.
    Solve .5||x_j-X_N w||^2 + l1||w||_1 + .5*l2||w||^2, w>=0.
    """
    gram=(x.T@x).tocsr();gram.sort_indices();deg=degrees(x)
    k=min(c["k"],x.shape[1]-1);src=[];dst=[];val=[]
    if k<=0:raise ValueError("SLIM requires two items")
    for start in range(0,x.shape[1],64):
        stop=min(start+64,x.shape[1]);ns=[];valid=[]
        for i in range(start,stop):
            a,b=gram.indptr[i:i+2]; j=gram.indices[a:b]; d=gram.data[a:b]
            ok=j!=i;j=j[ok];d=d[ok];n=j[top(d/np.sqrt(np.maximum(deg[j],1)),k)]
            ns.append(np.pad(n,(0,k-len(n))));valid.append(np.arange(k)<len(n))
        n=np.asarray(ns); ok=np.asarray(valid); target=np.arange(start,stop)
        aa=np.broadcast_to(n[:,:,None],(len(n),k,k)).ravel()
        bb=np.broadcast_to(n[:,None,:],(len(n),k,k)).ravel()
        g=np.asarray(gram[aa,bb]).reshape(len(n),k,k).astype(np.float32)
        rhs=np.asarray(gram[n.ravel(),np.repeat(target,k)]).reshape(len(n),k).astype(np.float32)
        g*=ok[:,:,None]*ok[:,None,:];rhs*=ok
        g[:,np.arange(k),np.arange(k)]+=c["reg"]
        L=np.maximum(np.abs(g).sum(2).max(1),1)[:,None]
        w=np.zeros_like(rhs); z=w.copy(); t=1.
        for _ in range(c["steps"]):
            nxt=np.maximum(0,z-((g@z[...,None]).squeeze(-1)-rhs+c["l1"])/L)*ok
            tt=(1+np.sqrt(1+4*t*t))/2;z=nxt+(t-1)/tt*(nxt-w);w=nxt;t=tt
        nz=ok&(w>1e-8)
        src.append(n[nz]);dst.append(np.broadcast_to(target[:,None],n.shape)[nz]);val.append(w[nz])
        if start%4096==0:log(f"Local SLIM: {stop}/{x.shape[1]} targets")
    return sp.csr_matrix((np.concatenate(val),(np.concatenate(src),np.concatenate(dst))),shape=(x.shape[1],x.shape[1]),dtype=np.float32)

GRAPH_FEATURES=[f"pair_{kind}_{stat}" for kind in ("count","cosine","conditional","lift") for stat in ("max","sum","top3_mean")]+["pair_fraction","pair_at_least2","neighbor_fraction","neighbor_top10","neighbor_weighted","neighbor_best","neighbor_hits","history_pop_std","graph_cos_rank","graph_cond_rank","graph_lift_rank","graph_user_rank"]
class GraphEvidence:
    def __init__(self,x):
        self.x=x;self.xt=x.T.tocsr();self.pop=degrees(x);self.ud=np.diff(x.indptr)
        self.co=(self.xt@x).tocsr();self.co.sort_indices()
        self.idf=np.log1p(x.shape[0]/(1+self.pop)).astype(np.float32)
    def prepare(self,u):
        h=row(self.x,u);pop=self.pop;m=len(pop)
        if len(h)>128:
            h=h[np.argsort(pop[h])[np.linspace(0,len(h)-1,128,dtype=int)]]
        C=self.co[h].tocsr(); rr=np.repeat(np.arange(len(h)),np.diff(C.indptr));cc=C.indices;v=C.data
        a=np.zeros(m,np.float32);b=a.copy();d=a.copy()
        if len(v):
            shrink=v/(v+3)
            np.add.at(a,cc,v/np.sqrt(np.maximum(pop[h[rr]]*pop[cc],1))*shrink)
            np.add.at(b,cc,v/(pop[h[rr]]+5)/(pop[cc]+5)**.25)
            np.add.at(d,cc,np.maximum(np.log((v+.25)*self.x.shape[0]/((pop[cc]+1)*(pop[h[rr]]+1))),0)*shrink)
        rare=np.asarray(self.xt[h].T@self.idf[h]).ravel() if len(h) else np.zeros(self.x.shape[0],np.float32)
        sim=rare/np.sqrt(np.maximum(self.ud,1));sim[u]=0
        nb=top(sim,160);nb=nb[sim[nb]>0];S=self.x[nb];w=sim[nb]
        e=np.asarray(S.T@w).ravel()
        return h,C,S,w,(a,b,d,e)
    def features(self,ev,items,valid):
        h,C,S,w,scores=ev;n=len(items);p=self.pop;cols=[]
        if len(h):
            v=C[:,items].toarray().T;sh=v/(v+3)
            q=p[items,None];ph=p[h][None,:]
            cos=v/np.sqrt(np.maximum(q*ph,1))*sh
            cond=v/(ph+5)
            lift=np.maximum(np.log((v+.25)*self.x.shape[0]/((q+1)*(ph+1))),0)*sh
            for z in (v,cos,cond,lift):
                k=min(3,len(h));cols.extend([np.log1p(z.max(1)),np.log1p(z.sum(1)),np.log1p(np.partition(z,-k,axis=1)[:,-k:].mean(1))])
            cols.extend([(v>0).mean(1),(v>=2).mean(1)])
        else:cols += [np.zeros(n)]*14
        if len(w):
            hit=S[:,items].toarray().T;weighted=hit*w[None,:]
            cols.extend([hit.mean(1),hit[:,:min(10,len(w))].mean(1),weighted.sum(1)/max(w.sum(),1e-8),weighted.max(1)/max(w.max(),1e-8),np.log1p(hit.sum(1))])
        else:cols += [np.zeros(n)]*5
        cols.append(np.full(n,np.log1p(p[h]).std() if len(h) else 0))
        for s in scores:
            z=np.sort(s[valid]);vals=s[items]
            r=1+len(z)-(np.searchsorted(z,vals,'left')+np.searchsorted(z,vals,'right'))/2
            cols.append(np.where(vals>0,1/np.log2(1+r),0))
        f=np.column_stack(cols).astype(np.float32)
        assert f.shape==(n,len(GRAPH_FEATURES))
        return f

def fit_channel(x,name,c,args,device,stage,truth=None,users=None):
    if name=="ease":return full_ease(x,c["reg"]),0,[]
    if name=="slim":
        w=slim_local(x,c);return lambda ids:(x[ids]@w).toarray(),0,[]
    if name=="ials":return fit_ials(x,c,args,device,stage,truth,users)
    if name in ("lightgcn","masked_ae"):return neural_train(x,name,c,args,device,stage,truth,users)
    if name=="ridge":w=local_ridge(x,c,device)
    else:w=classic(x,name,c)
    if name=="userknn":f=lambda ids:(w[ids]@x).toarray()
    else:f=lambda ids:(x[ids]@w).toarray()
    return f,0,[]

def grid(args):
    g={
      "bm25":[{"b":.65,"k":400},{"b":.35,"k":600}],
      "rp3":[{"alpha":.65,"beta":.25,"k":400},{"alpha":.5,"beta":.15,"k":600},{"alpha":.75,"beta":.15,"k":400}],
      "userknn":[{"k":100},{"k":60}],
      "ridge":[{"k":128,"reg":100.},{"k":256,"reg":160.}],
      "slim":[{"k":128,"reg":20.,"l1":.5,"steps":45},{"k":160,"reg":60.,"l1":1.,"steps":45}],
      "ease":[{"reg":100.},{"reg":400.}],
      "ials":[{"dim":64,"alpha":15.,"reg":.15,"epochs":min(args.epochs,14)}],
      "masked_ae":[{"dim":192,"mask":.45,"lr":.0015,"reg":.01,"epochs":min(args.epochs,20)}]
    }
    if args.quick:
        for name in g:
            g[name]=g[name][:1]
            if "epochs" in g[name][0]:g[name][0].update(epochs=min(args.epochs,3),dim=16)
            if name in ("ridge","slim"):g[name][0]["k"]=min(16,g[name][0]["k"])
            if name=="slim":g[name][0]["steps"]=8
    return g
def tune(x,target,args,device):
    chosen_users=sample_users(target,args.tune_users,args.seed+502); tr,v=block_split(x,chosen_users,args.seed+501); users=eligible(v,chosen_users)
    if len(users)<4:raise ValueError("Insufficient tuning users")
    tune_key=hashlib.sha256(json.dumps([digest(tr),digest(v),users.tolist(),grid(args),args.seed,args.channel_top,args.infer_batch,args.patience,args.min_epochs,args.min_delta,str(device),hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:24]
    tune_cache=Path(args.checkpoint_dir)/f"tuning_{tune_key}.json"
    tune_cache.parent.mkdir(parents=True,exist_ok=True)
    if not args.no_resume and args.resume_from!="none" and tune_cache.exists():
        saved=json.loads(tune_cache.read_text())
        pd.DataFrame(saved["trials"]).to_csv(args.out/"v008_tuning.csv",index=False)
        write_json(args.out/"v008_selected_parameters.json",saved)
        log("Restored completed inner tuning")
        return saved["models"],np.array(saved["weights"],np.float64),users,saved["trials"]
    result={}; metrics={}; trials=[]
    for name,configs in grid(args).items():
        best=-1
        for ix,c in enumerate(configs):
            stage=f"tune_{ix+1}"
            f,ep,trace=fit_channel(tr,name,c,args,device,stage,v if "epochs" in c else None,users if "epochs" in c else None)
            rec=score_top(f,tr,users,min(args.channel_top,500),args.infer_batch)
            m=metric(rec,v,users)
            m["candidate_recall"]=coverage(rec,v,users,args.channel_top)["micro_recall"]
            chosen=dict(c)
            if ep:chosen["epochs"]=ep
            rec_trial={"channel":name,"trial":ix+1,**c,"best_epoch":ep,**m}
            if trace:
                b=next(r for r in trace if r["epoch"]==ep);end=trace[-1]
                rec_trial.update(last_epoch=end["epoch"],best_train_loss=b["train_loss"],last_train_loss=end["train_loss"],best_val_ndcg=b.get("ndcg"),last_val_ndcg=end.get("ndcg"),ndcg_drop_from_best=b.get("ndcg",0)-end.get("ndcg",0),overfit_signal=bool(end["train_loss"]<b["train_loss"] and end.get("ndcg",0)<b.get("ndcg",0)-args.min_delta))
                if "val_loss" in b:rec_trial.update(best_val_loss=b["val_loss"],last_val_loss=end["val_loss"])
            trials.append(rec_trial)
            log(f"Tuning {name} #{ix+1}: {m}")
            if m["NDCG@20"]>best:
                best=m["NDCG@20"];result[name]=chosen;metrics[name]=m
            del f;gc.collect()
            if device.type=="cuda":
                import torch;torch.cuda.empty_cache()
            pd.DataFrame(trials).to_csv(args.out/"v008_tuning.csv",index=False)
    # Smaller weights for weak channels, but preserve their complementary candidates.
    w=np.array([max(.005,metrics[n]["NDCG@20"]) for n in CHANNELS])
    w=np.clip((w/max(w.max(),1e-9))**2,.12,1.)
    write_json(args.out/"v008_selected_parameters.json",{"models":result,"weights":dict(zip(CHANNELS,w)),"metrics":metrics,"tuning_users":len(users)})
    def draw(fig):
        ax=fig.add_subplot(111);ax.bar(CHANNELS,[metrics[n]["NDCG@20"] for n in CHANNELS]);ax.tick_params(axis="x",rotation=25);ax.set(ylabel="Inner NDCG@20",title="Selected configurations (not outer test)")
    display_plot(args.out/"v008_tuning.png",draw,args.live)
    write_json(tune_cache,{"models":result,"weights":w.tolist(),"metrics":metrics,"tuning_users":len(users),"trials":trials})
    return result,w,users,trials
def fit_all(x,params,args,device,stage):
    fs={}
    for name in CHANNELS:
        log(f"{stage}: fitting {name} {params[name]}")
        fs[name]=fit_channel(x,name,params[name],args,device,stage)[0]
    return fs
FEATURES=[f"{n}_{f}" for n in CHANNELS for f in ("zscore","union_rank","retrieval_rrf","relative_to_max")]+["weighted_rrf","mean_z","max_z","channels_retrieving","log_item_degree","log_user_degree","log_mean_history_popularity","log_max_history_popularity"]
RRF_COL=len(CHANNELS)*4
FEATURES += ["score_fusion"]+GRAPH_FEATURES
FUSION_COL=FEATURES.index("score_fusion")

def candidates(x,fs,users,weights,args):
    """Batch score the full catalogue, retain union and score every retained item
    with every channel. No user/item ID values are used as model features."""
    pop=degrees(x); ud=np.diff(x.indptr); valid_items=pop>0
    engine=GraphEvidence(x)
    pop_rank=np.lexsort((np.arange(len(pop)),-pop))
    for st in range(0,len(users),args.infer_batch):
        uu=users[st:st+args.infer_batch]
        matrices=[mask_scores(fs[n](uu),x,uu) for n in CHANNELS]
        for j,u in enumerate(uu):
            history=row(x,int(u));valid=valid_items.copy();valid[history]=False
            available=int(valid.sum())
            if available<20:raise ValueError(f"User {u} has fewer than 20 unseen visible-catalogue items")
            lists=[]
            raw=[mat[j] for mat in matrices]
            # Tiny popularity term is only a deterministic tie breaker for equal scores.
            for scores in raw:
                z=top(scores+np.where(valid,1e-10*np.log1p(pop),0),args.channel_top)
                lists.append(z[np.isfinite(scores[z])])
            fallback=pop_rank[valid[pop_rank]][:min(args.channel_top,available)]
            ev=engine.prepare(int(u))
            graph_lists=[top(np.where(valid,g,-np.inf),min(120,available)) for g in ev[-1]]
            union=np.unique(np.concatenate(lists+graph_lists+[fallback]))
            rr=np.zeros((len(union),len(CHANNELS)),np.float32)
            for i,l in enumerate(lists):
                rr[np.searchsorted(union,l),i]=1/(args.rrf_k+np.arange(1,len(l)+1))
            rf=rr@weights.astype(np.float32)
            # Reserve at least a shortlist from every channel before filling by weighted RRF.
            quota=max(1,min(100,args.pool_size//(2*len(CHANNELS))))
            mandatory=np.unique(np.concatenate([l[:quota] for l in lists]+[l[:min(30,quota)] for l in graph_lists]))
            order=top(rf+1e-10*np.log1p(pop[union]),len(union))
            mand=np.searchsorted(union,mandatory)
            picked=np.r_[mand,order[~np.isin(order,mand)]][:args.pool_size]
            pool=union[picked]; rr=rr[picked]; rf=rf[picked]
            # Store pool in RRF relevance order; curve cutoffs now have a consistent meaning.
            o=top(rf+1e-10*np.log1p(pop[pool]),len(pool));pool=pool[o];rr=rr[o];rf=rf[o]
            cols=[];zs=[];norms=[]
            for i,scores in enumerate(raw):
                allv=scores[valid]; sv=scores[pool]
                mean=float(allv.mean()); std=max(float(allv.std()),1e-6); mx=float(allv.max())
                zz=np.clip((sv-mean)/std,-30,30); zs.append(zz)
                ordered=np.sort(allv)
                rank=1+len(ordered)-(np.searchsorted(ordered,sv,"left")+np.searchsorted(ordered,sv,"right"))/2
                cut=ordered[max(0,len(ordered)-min(args.channel_top,len(ordered)))]
                norms.append(np.clip((sv-cut)/max(mx-cut,1e-7),0,1))
                cols.extend([zz,1/(args.rrf_k+rank),rr[:,i],np.clip((sv-mx)/std,-30,0)])
            zz=np.stack(zs,axis=1); hpop=pop[history]
            cols.extend([rf,zz.mean(1),zz.max(1),(rr>0).sum(1),np.log1p(pop[pool]),np.full(len(pool),np.log1p(ud[u])),np.full(len(pool),np.log1p(hpop.mean()) if len(hpop) else 0.),np.full(len(pool),np.log1p(hpop.max()) if len(hpop) else 0.)])
            cols.append(np.stack(norms,axis=1)@weights.astype(np.float32)/weights.sum())
            feat=np.column_stack(cols+[engine.features(ev,pool,valid)]).astype(np.float32)
            if not np.isfinite(feat).all():raise ValueError("Non-finite ranker features")
            compact=feat.astype(np.float16).astype(np.float32)
            if not np.isfinite(compact).all():raise ValueError("Non-finite compressed features")
            yield int(u),pool,compact,lists,rr

def oof(x,target,exclude,params,weights,args,device,stage):
    allowed=np.setdiff1d(target,exclude)
    selected=sample_users(allowed,args.oof_users,args.seed+601)
    selected=np.random.default_rng(args.seed+602).permutation(selected)
    queries=[]
    for fold,part in enumerate(np.array_split(selected,args.oof_folds)):
        tr,v=block_split(x,part,args.seed+701+fold)
        us=eligible(v,part)
        if not len(us):continue
        fingerprint=hashlib.sha256(json.dumps([digest(tr),digest(v),us.tolist(),params,weights.tolist(),args.channel_top,args.pool_size,args.rrf_k,args.seed,args.infer_batch,str(device),hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:24]
        cache=Path(args.checkpoint_dir)/f"oof_{stage}_{fold+1}_{fingerprint}.npz"
        cache.parent.mkdir(parents=True,exist_ok=True)
        if not args.no_resume and args.resume_from!="none" and cache.exists():
            log(f"{stage} OOF fold {fold+1}: restoring cached queries")
            with np.load(cache,allow_pickle=False) as z:
                ptr=z["ptr"];ids=z["items"];feat=z["features"];lab=z["labels"];rel=z["relevant"];uids=z["users"]
                fold_queries=[(int(u),ids[ptr[i]:ptr[i+1]],feat[ptr[i]:ptr[i+1]],lab[ptr[i]:ptr[i+1]],int(rel[i])) for i,u in enumerate(uids)]
            if not np.array_equal(uids,us):raise ValueError("OOF cache user identity mismatch")
        else:
            log(f"{stage} OOF fold {fold+1}: {len(us)} eligible query users")
            fs=fit_all(tr,params,args,device,f"{stage}_fold{fold+1}")
            fold_queries=[]
            for u,p,f,_,_ in candidates(tr,fs,us,weights,args):
                truth=row(v,u);lab=np.isin(p,truth).astype(np.float32)
                fold_queries.append((u,p,f.astype(np.float16),lab,len(truth)))
            del fs;gc.collect()
            if device.type=="cuda":
                import torch;torch.cuda.empty_cache()
            tmp=cache.with_suffix(".tmp")
            with open(tmp,"wb") as stream:
                np.savez(stream,ptr=np.r_[0,np.cumsum([len(q[1]) for q in fold_queries])],items=np.concatenate([q[1] for q in fold_queries]),features=np.concatenate([q[2] for q in fold_queries]),labels=np.concatenate([q[3] for q in fold_queries]),relevant=np.array([q[4] for q in fold_queries]),users=np.array([q[0] for q in fold_queries]))
            os.replace(tmp,cache);log(f"Saved OOF fold: {cache.name}")
        queries.extend(fold_queries)
    if len(queries)<10:raise ValueError("Too few OOF queries for ranker")
    return queries
def dm(queries,positive_only=True):
    import xgboost as xgb
    q=[x for x in queries if not positive_only or (x[3].any() and not x[3].all())]
    if not q:raise ValueError("No mixed-label OOF queries")
    mat=xgb.DMatrix(np.concatenate([x[2] for x in q]).astype(np.float32),label=np.concatenate([x[3] for x in q]),feature_names=FEATURES)
    mat.set_group(np.array([len(x[1]) for x in q],dtype=np.uint32))
    if positive_only:
        # Candidate-normalized LambdaRank gradients are downweighted for queries
        # whose candidate sets miss held-out positives.
        mat.set_weight(np.array([DISC[:min(20,int(x[3].sum()))].sum()/DISC[:min(20,x[4])].sum() for x in q],np.float32))
    return mat

def rank_scores(model, features,rounds):
    import xgboost as xgb
    return model.predict(xgb.DMatrix(np.asarray(features,np.float32),feature_names=FEATURES),iteration_range=(0,rounds))

def reciprocal(s):
    r=np.empty(len(s),np.float32);r[top(s,len(s))]=np.arange(1,len(s)+1)
    return 1/(20+r)

def baseline_scores(f,name):
    if name=="rrf":return f[:,RRF_COL]
    if name=="score":return f[:,FUSION_COL]
    if name=="hybrid":return .5*reciprocal(f[:,RRF_COL])+.5*reciprocal(f[:,FUSION_COL])
    raise ValueError(name)

def rankblend(scores,base,alpha,k):
    if alpha==0:return top(base,k)
    if alpha==1:return top(scores,k)
    return top(alpha*reciprocal(scores)+(1-alpha)*reciprocal(base),k)

def oof_score(queries,scores,alpha,baseline):
    out=[]
    for q,s in zip(queries,scores):
        ix=rankblend(s,baseline_scores(q[2],baseline),alpha,20)
        out.append(float(q[3][ix]@DISC[:len(ix)]/DISC[:min(q[4],20)].sum()))
    return float(np.mean(out))

def full_ndcg_flat(pred,queries):
    """Evaluate every query against full held-out IDCG, including zero-hit pools."""
    sizes=np.array([len(q[1]) for q in queries]);den=np.array([DISC[:min(20,q[4])].sum() for q in queries])
    if len(set(sizes))==1:
        k=min(20,int(sizes[0]));p=np.asarray(pred).reshape(len(queries),-1)
        labels=np.stack([q[3] for q in queries])
        ids=np.argpartition(p,-k,axis=1)[:,-k:]
        scores=np.take_along_axis(p,ids,axis=1)
        ix=np.take_along_axis(ids,np.lexsort((ids,-scores),axis=1),axis=1)
        return float(np.mean((np.take_along_axis(labels,ix,axis=1)@DISC[:k])/den))
    out=[];st=0
    for q,n,d in zip(queries,sizes,den):
        ix=top(pred[st:st+n],20);out.append(float(q[3][ix]@DISC[:len(ix)]/d));st+=n
    return float(np.mean(out))

def train_ranker(queries,args,fixed=None):
    import xgboost as xgb
    params_base={"objective":"rank:ndcg","eval_metric":"ndcg@20","tree_method":"hist","eta":.04,"min_child_weight":15,"subsample":.85,"colsample_bytree":.85,"lambda":20.,"alpha":.3,"max_bin":64,"seed":args.seed,"nthread":args.threads,"lambdarank_pair_method":"topk","lambdarank_num_pair_per_sample":20}
    if fixed is not None:
        p,rounds,alpha,base=fixed
        model=xgb.train(p,dm(queries),num_boost_round=rounds,verbose_eval=False)
        return model,fixed,{"refit_queries":len(queries)}
    rng=np.random.default_rng(args.seed+801)
    order=rng.permutation(len(queries)); nval=max(2,round(.2*len(order)))
    val=[queries[i] for i in order[:nval]];tr=[queries[i] for i in order[nval:]]
    assert not set(x[0] for x in val)&set(x[0] for x in tr)
    tr=[q for q in tr if q[3].any() and not q[3].all()]
    dtr,dval=dm(tr),dm(val,False)
    bases=("rrf","score","hybrid")
    base_metrics={b:oof_score(val,[None]*len(val),0,b) for b in bases}
    best_base=max(base_metrics,key=base_metrics.get);best=base_metrics[best_base];choice=None;trials=[]
    configs=[{"max_depth":4,"eta":.045,"lambda":15.},
             {"max_depth":6,"eta":.035,"lambda":30.},
             {"max_depth":5,"eta":.04,"lambda":20.,"lambdarank_pair_method":"mean","lambdarank_num_pair_per_sample":12}]
    if args.quick:configs=configs[:1]
    def custom_metric(pred,mat):
        return "full_ndcg20",full_ndcg_flat(pred,val if mat is dval else tr)
    class LiveRank(xgb.callback.TrainingCallback):
        def __init__(self,trial):self.trial=trial
        def after_iteration(self,model,epoch,evals_log):
            if (epoch+1)%10==0 or epoch==0:
                rows={k:vv["full_ndcg20"] for k,vv in evals_log.items()}
                pd.DataFrame(rows).to_csv(args.out/f"v008_ranker_trial{self.trial}_trace.csv",index_label="round")
                def draw(fig):
                    ax=fig.add_subplot(111)
                    for k,v in rows.items():ax.plot(np.arange(1,len(v)+1),v,label=k)
                    ax.set(xlabel="Boosting round",ylabel="Full-truth NDCG@20",title=f"Ranker trial {self.trial}");ax.legend()
                display_plot(args.out/f"v008_ranker_trial{self.trial}.png",draw,args.live)
            return False
    for i,c in enumerate(configs,1):
        p={**params_base,**c};history={}
        m=xgb.train(p,dtr,num_boost_round=args.ranker_rounds,evals=[(dtr,"train"),(dval,"validation")],evals_result=history,custom_metric=custom_metric,maximize=True,early_stopping_rounds=args.ranker_patience,verbose_eval=25,callbacks=[LiveRank(i)])
        rounds=int(m.best_iteration)+1
        rows={k:vv["full_ndcg20"] for k,vv in history.items()}
        pd.DataFrame(rows).to_csv(args.out/f"v008_ranker_trial{i}_trace.csv",index_label="round")
        def draw(fig):
            ax=fig.add_subplot(111)
            for k,v in rows.items():ax.plot(np.arange(1,len(v)+1),v,label=k)
            ax.axvline(rounds,ls="--",color="black",label="Best round");ax.legend();ax.set(xlabel="Boosting round",ylabel="Full-truth NDCG@20")
        display_plot(args.out/f"v008_ranker_trial{i}.png",draw,False)
        pred=rank_scores(m,np.concatenate([q[2] for q in val]),rounds)
        scores=np.split(pred,np.cumsum([len(q[1]) for q in val])[:-1])
        for b in bases:
            for a in (.25,.5,.75,1.):
                sc=oof_score(val,scores,a,b)
                trials.append({"trial":i,"params":p,"rounds":rounds,"blend":a,"baseline":b,"full_truth_ndcg":sc,"best_train_ndcg":float(rows["train"][rounds-1]),"best_val_ndcg":float(rows["validation"][rounds-1]),"last_train_ndcg":float(rows["train"][-1]),"last_val_ndcg":float(rows["validation"][-1])})
                if sc>best+args.min_delta:best=sc;choice=(p,rounds,a,b)
    if choice is None:choice=({**params_base,**configs[0]},min(50,args.ranker_rounds),0.,best_base)
    del dtr,dval;gc.collect()
    model=xgb.train(choice[0],dm(queries),num_boost_round=choice[1],verbose_eval=False)
    info={"train_queries":len(tr),"tuning_queries":len(val),"baselines":base_metrics,"selected_ndcg":best,"trials":trials,"selected":{"parameters":choice[0],"rounds":choice[1],"blend":choice[2],"baseline":choice[3]},"note":"Full held-out IDCG and missed candidates included in validation early stopping."}
    write_json(args.out/"v008_ranker_selection.json",info)
    model.save_model(str(args.out/"v008_ranker_outer.json"))
    imp=model.get_score(importance_type="gain");pd.DataFrame(sorted(imp.items(),key=lambda z:-z[1]),columns=["feature","gain"]).to_csv(args.out/"v008_feature_importance.csv",index=False)
    if imp:
        def draw_importance(fig):
            ax=fig.add_subplot(111); pairs=sorted(imp.items(),key=lambda z:z[1])[-20:]
            ax.barh([v[0] for v in pairs],[v[1] for v in pairs]);ax.set(title="Ranker feature importance",xlabel="Gain")
        display_plot(args.out/"v008_feature_importance.png",draw_importance,args.live)
    return model,choice,info

def predict(x,fs,users,weights,args,model,choice,truth=None):
    per={n:[] for n in CHANNELS}; loo={n:[] for n in CHANNELS}
    ranked=[];rrfs=[];ltr=[];score_fused=[];hybrid=[];pools=[]; pending=[]
    def flush():
        if not pending:return
        ff=np.concatenate([p[2] for p in pending]);ss=rank_scores(model,ff,choice[1])
        for (u,p,f,lists,rr),s in zip(pending,np.split(ss,np.cumsum([len(p[1]) for p in pending])[:-1])):
            rf=f[:,RRF_COL]
            ranked.append(p[rankblend(s,baseline_scores(f,choice[3]),choice[2],20)])
            if truth is not None:
                pools.append(p);rrfs.append(p[top(rf,20)]);ltr.append(p[top(s,20)]);score_fused.append(p[top(baseline_scores(f,"score"),20)]);hybrid.append(p[top(baseline_scores(f,"hybrid"),20)])
                for i,n in enumerate(CHANNELS):
                    per[n].append(lists[i]);loo[n].append(p[top(rf-rr[:,i]*weights[i],20)])
        pending.clear()
    for q in candidates(x,fs,users,weights,args):
        pending.append(q)
        if len(pending)>=args.infer_batch:flush()
    flush()
    if truth is None:return ranked,None
    m={"selected":metric(ranked,truth,users),"rrf":metric(rrfs,truth,users),"ltr_only":metric(ltr,truth,users),"score_fusion":metric(score_fused,truth,users),"hybrid_fusion":metric(hybrid,truth,users),
       "channel_ablation":{n:{**metric(v,truth,users),**coverage(v,truth,users,args.channel_top)} for n,v in per.items()},
       "rrf_leave_one_out_fixed_pool":{n:metric(v,truth,users) for n,v in loo.items()},
       "candidate_coverage":{str(k):coverage(pools,truth,users,k) for k in sorted(set([20,100,250,500,args.pool_size])) if k<=args.pool_size},
       "mean_pool_size":float(np.mean([len(p) for p in pools]))}
    hist=np.diff(x.indptr)[users];m["segments"]={}
    for name,mask in [("0_4",hist<5),("5_14",(hist>=5)&(hist<15)),("15_plus",hist>=15)]:
        m["segments"][name]=metric([r for r,z in zip(ranked,mask) if z],truth,users[mask])
    def draw(fig):
        ax=fig.add_subplot(121);names=list(CHANNELS)+["RRF","LTR","Selected"]
        yy=[m["channel_ablation"][n]["NDCG@20"] for n in CHANNELS]+[m[k]["NDCG@20"] for k in ("rrf","ltr_only","selected")]
        ax.bar(names,yy);ax.tick_params(axis="x",rotation=45);ax.set(ylabel="NDCG@20",title="Outer validation")
        ax=fig.add_subplot(122);xx=[int(k) for k in m["candidate_coverage"]];v=list(m["candidate_coverage"].values())
        ax.plot(xx,[a["micro_recall"] for a in v],marker="o",label="Candidate recall");ax.plot(xx,[a["oracle_ndcg_at_20"] for a in v],marker="o",label="Oracle NDCG@20");ax.set(xlabel="Pool cutoff",title="Retrieval ceiling");ax.legend()
    display_plot(args.out/"v008_outer_ablation.png",draw,args.live)
    def draw2(fig):
        ax=fig.add_subplot(121);d=m["rrf_leave_one_out_fixed_pool"];ax.bar(list(d),[v["NDCG@20"]-m["rrf"]["NDCG@20"] for v in d.values()]);ax.tick_params(axis="x",rotation=40);ax.axhline(0,color="black");ax.set(title="Leave-one-channel-out RRF",ylabel="Delta NDCG@20")
        ax=fig.add_subplot(122);d=m["segments"];ax.bar(list(d),[v["NDCG@20"] for v in d.values()]);ax.set(title="History segments",ylabel="NDCG@20")
    display_plot(args.out/"v008_outer_segments.png",draw2,args.live)
    return ranked,m

def submit(path, rec, x, us, it, target, sample):
    assert len(rec)==len(target)
    items=[]
    for u,r in zip(target,rec):
        r=np.asarray(r);assert len(r)==20 and len(np.unique(r))==20 and np.all((r>=0)&(r<len(it))) and not np.isin(r,row(x,int(u))).any()
        items.append(" ".join(str(it[i]) for i in r))
    pd.DataFrame({"UserID":sample.UserID,"item_list":items}).to_csv(path,index=False)
    check=pd.read_csv(path,dtype=str,keep_default_na=False)
    assert list(check.columns)==["UserID","item_list"] and check.UserID.tolist()==sample.UserID.tolist()
    assert check.item_list.tolist()==items
    return {"path":str(path),"users":len(target),"items_per_user":20}
def run(args):
    import torch
    start=time.time();args.out=Path(args.output);args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    device=torch.device("cpu" if args.device=="cpu" else "cuda" if torch.cuda.is_available() else "cpu")
    if args.device=="cuda" and device.type!="cuda":raise RuntimeError("CUDA requested but unavailable")
    if device.type=="cpu":log("WARNING: GPU strongly recommended for neural training.")
    set_seed(args.seed)
    x,us,it,target,sample=load_data(args.data)
    log(f"{VERSION} ({PATCH}): {x.shape[0]} users, {x.shape[1]} items, {x.nnz} interactions, {len(target)} targets, {device}")
    # Submit-only still selects parameters without observing competition test labels.
    outer,truth=split(x,args.validation_seed)
    log(f"Outer edges: {outer.nnz} train / {truth.nnz} holdout")
    result={"version":VERSION,"patch":PATCH,"linear_solver":"CPU NumPy LAPACK","architecture":"Full EASE + local SLIM + local ridge + BM25 + RP3 + UserKNN + iALS + masked AE + graph evidence + OOF LambdaMART","users":x.shape[0],"items":x.shape[1],"interactions":x.nnz,"targets":len(target),"device":str(device),"seed":args.seed,"validation_seed":args.validation_seed,"data_sha256":digest(x),"outer_train_sha256":digest(outer),"outer_truth_sha256":digest(truth),"protocol":"Global 20% outer holdout; query-block inner tuning and OOF; no outer selection","hyperparameters":vars(args)}
    with threadpool_limits(limits=args.threads):
        params,weights,tune_users,trials=tune(outer,target,args,device)
        result["selected_models"]=params;result["tuning"]=trials
        result["historical_reference"]={"V007_outer_ndcg":0.14266952112818454,"V007_public_reported_approx":0.14,"R21_public_reported_approx":0.16,"R21_historical_outer_ndcg":0.15609,"note":"Historical scores are context, not paired comparisons."}
        queries=oof(outer,target,tune_users,params,weights,args,device,"outer")
        ranker,choice,info=train_ranker(queries,args); result["ranker"]=info
        del queries;gc.collect()
        if args.mode in ("validate","both"):
            fs=fit_all(outer,params,args,device,"outer_refit")
            uu=eligible(truth,target)
            _,result["validation"]=predict(outer,fs,uu,weights,args,ranker,choice,truth)
            result["validation"]["eligible_users"]=len(uu)
            write_json(args.out/"v008_metrics.json",result)
            log(f"Outer validation: {result['validation']['selected']}")
            del fs;gc.collect()
        if args.mode in ("submit","both"):
            if args.refit_ranker:
                qs=oof(x,target,tune_users,params,weights,args,device,"final")
                ranker,_,result["final_ranker"]=train_ranker(qs,args,fixed=choice)
                del qs;gc.collect()
            ranker.save_model(str(args.out/"v008_ranker_final.json"))
            fs=fit_all(x,params,args,device,"full_refit")
            rec,_=predict(x,fs,target,weights,args,ranker,choice)
            result["submission"]=submit(args.out/"submission_v008.csv",rec,x,us,it,target,sample)
    result["elapsed_seconds"]=round(time.time()-start,2)
    write_json(args.out/"v008_metrics.json",result)
    log(f"{VERSION} finished in {result['elapsed_seconds']}s")
    return result

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True);p.add_argument("--output",required=True)
    p.add_argument("--mode",choices=["validate","submit","both"],default="both")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--validation-seed",type=int,default=106139)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");p.add_argument("--force-cpu",action="store_true");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--epochs",type=int,default=55);p.add_argument("--min-epochs",type=int,default=12);p.add_argument("--patience",type=int,default=8);p.add_argument("--min-delta",type=float,default=.0001)
    p.add_argument("--graph-batch",type=int,default=8192);p.add_argument("--ae-batch",type=int,default=192);p.add_argument("--infer-batch",type=int,default=64)
    p.add_argument("--tune-users",type=int,default=2500);p.add_argument("--oof-users",type=int,default=8500);p.add_argument("--oof-folds",type=int,default=2)
    p.add_argument("--channel-top",type=int,default=350);p.add_argument("--pool-size",type=int,default=800);p.add_argument("--rrf-k",type=int,default=30)
    p.add_argument("--ranker-rounds",type=int,default=280);p.add_argument("--ranker-patience",type=int,default=30)
    p.add_argument("--checkpoint-dir",default="/kaggle/working/recsys_checkpoints/v008");p.add_argument("--resume-from",choices=["auto","none"],default="auto")
    p.add_argument("--checkpoint-every",type=int,default=1,help="Compatibility argument; V008 saves every epoch.")
    p.add_argument("--no-resume",action="store_true");p.add_argument("--no-tqdm",action="store_true")
    p.add_argument("--no-live",dest="live",action="store_false");p.set_defaults(live=True)
    p.add_argument("--reuse-outer-ranker",dest="refit_ranker",action="store_false");p.set_defaults(refit_ranker=True)
    p.add_argument("--quick",action="store_true",help="Smoke mode with reduced search, not competition quality.")
    a=p.parse_args(argv)
    if a.force_cpu:a.device="cpu"
    if min(a.epochs,a.min_epochs,a.patience,a.graph_batch,a.ae_batch,a.infer_batch,a.tune_users,a.oof_users,a.oof_folds,a.ranker_rounds,a.ranker_patience,a.threads)<1 or a.channel_top<20 or a.pool_size<20 or a.rrf_k<1:p.error("Invalid size/epoch argument")
    if a.quick:
        a.epochs=min(a.epochs,3);a.tune_users=min(a.tune_users,80);a.oof_users=min(a.oof_users,120);a.ranker_rounds=min(a.ranker_rounds,12);a.ranker_patience=min(a.ranker_patience,3);a.pool_size=min(a.pool_size,100);a.channel_top=min(a.channel_top,40)
    return a
def main(argv=None):return run(parse_args(argv))
if __name__=="__main__":main()
