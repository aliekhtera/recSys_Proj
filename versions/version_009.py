"""V009: adaptive spectral filtering, uncertainty-aware contrastive retrieval and calibrated listwise fusion.
Self-contained implementation. See README_V009.md for references and protocol.
"""
from __future__ import annotations
import argparse, csv, gc, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

VERSION = "V009"
PATCH = "adaptive_spectral_contrastive"
CHANNELS = ("bm25", "rp3", "userknn", "slim", "ease", "ials", "spectral", "contrastive")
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
    pd.DataFrame(trace).to_csv(out/f"v009_{name}_trace.csv",index=False)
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
    display_plot(out/f"v009_{name}_training.png",draw,live)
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
    """Neighborhood-restricted SLIM via proximal FISTA.
    Solve .5||x_j-X_N w||^2 + l1||w||_1 + .5*l2||w||^2; signed or nonnegative.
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
            v=z-((g@z[...,None]).squeeze(-1)-rhs)/L
            nxt=(np.sign(v)*np.maximum(0,np.abs(v)-c["l1"]/L) if c.get("signed",False) else np.maximum(0,v-c["l1"]/L))*ok
            tt=(1+np.sqrt(1+4*t*t))/2;z=nxt+(t-1)/tt*(nxt-w);w=nxt;t=tt
        nz=ok&(np.abs(w)>1e-8)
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

# NumPy checkpoints are data-only and keyed to the exact fit matrix, settings and code.
def cache_key(x,name,c,args,stage,truth=None,users=None):
    z=[VERSION,name,digest(x),c,args.seed,stage,args.patience,args.min_epochs,args.min_delta,
       digest(truth) if truth is not None else None,users.tolist() if users is not None else None,
       hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    return hashlib.sha256(json.dumps(z,sort_keys=True).encode()).hexdigest()[:24]

def atomic_npz(path, **values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with open(tmp,'wb') as f:np.savez(f,**values)
    os.replace(tmp,path)

def sync_diagnostics(out,cache,prefix,restore=False):
    import shutil
    out=Path(out);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    source,dest=(cache,out) if restore else (out,cache)
    for path in source.glob(prefix+'*'):
        if path.is_file() and path.suffix in {'.csv','.png','.json'}:shutil.copy2(path,dest/path.name)

def checkpoint_path(x,name,c,args,stage,truth,users):
    return Path(args.checkpoint_dir)/(name+'_'+cache_key(x,name,c,args,stage,truth,users)+'.npz')

def monitor(trace,ep,loss,score,x,truth,users,args):
    r={'epoch':ep,'train_loss':float(loss)}
    if truth is not None:
        m=metric(score_top(score,x,users,20,args.infer_batch),truth,users)
        r.update(ndcg=m['NDCG@20'],recall=m['Recall@20'])
    trace.append(r);return r

def fit_ials(x,c,args,device,stage,truth=None,users=None):
    """Hu-Koren-Volinsky confidence-weighted ALS, exact CPU solves."""
    rng=np.random.default_rng(args.seed); n,m=x.shape;d=min(c['dim'],n,m)
    U=np.zeros((n,d),np.float32);V=rng.normal(0,.01,(m,d)).astype(np.float32)
    alpha,reg=c['alpha'],c['reg'];eye=np.eye(d,dtype=np.float32);xt=x.T.tocsr()
    pu,pi=x.nonzero();trace=[];best=-1.;best_ep=0;bad=0;start=1;BU=U.copy();BV=V.copy()
    ck=checkpoint_path(x,'ials',c,args,stage,truth,users)
    if not args.no_resume and args.resume_from!='none' and ck.exists():
        with np.load(ck,allow_pickle=False) as z:
            U,V,BU,BV=[z[k] for k in ('U','V','BU','BV')]; meta=json.loads(str(z['meta']))
        trace,best,best_ep,bad=meta['trace'],meta['best'],meta['best_ep'],meta['bad'];start=c['epochs']+1 if meta['finished'] else meta['epoch']+1
        log(f'{stage}/ials: restored epoch {start-1}')
    def update(mat,Y):
        out=np.zeros((mat.shape[0],d),np.float32);base=Y.T@Y+reg*eye
        counts=np.diff(mat.indptr);order=np.argsort(counts,kind='stable');order=order[counts[order]>0]
        for st in range(0,len(order),128):
            ids=order[st:st+128];width=int(counts[ids].max());sub=max(1,min(128,2_000_000//max(1,width*d)))
            for a in range(0,len(ids),sub):
                ii=ids[a:a+sub];w=int(counts[ii].max());ix=np.zeros((len(ii),w),np.int32);mask=np.zeros((len(ii),w),np.float32)
                for j,u in enumerate(ii):
                    h=row(mat,int(u));ix[j,:len(h)]=h;mask[j,:len(h)]=1
                yy=Y[ix]*mask[...,None];system=base[None]+alpha*(yy.transpose(0,2,1)@yy);rhs=(1+alpha)*yy.sum(1)
                out[ii]=solve_linear_cpu(system,rhs)
        return out
    for ep in range(start,c['epochs']+1):
        U=update(x,V);V=update(xt,U);pred=(U[pu]*V[pi]).sum(1)
        loss=(((U.T@U)*(V.T@V)).sum()+((1+alpha)*(1-pred)**2-pred**2).sum()+reg*((U*U).sum()+(V*V).sum()))/max(1,x.nnz)
        r=monitor(trace,ep,loss,lambda ids:U[ids]@V.T,x,truth,users,args)
        if truth is None or r['ndcg']>best+args.min_delta:
            best=r.get('ndcg',0.);best_ep=ep;bad=0;BU=U.copy();BV=V.copy()
        else:bad+=1
        stop=ep==c['epochs'] or (truth is not None and ep>=args.min_epochs and bad>=args.patience)
        atomic_npz(ck,U=U,V=V,BU=BU,BV=BV,meta=json.dumps(dict(trace=trace,best=best,best_ep=best_ep,bad=bad,epoch=ep,finished=stop)))
        log(f'{stage}/ials {r}');plot_trace(args.out,f'{stage}_ials',trace,args.live and truth is not None)
        if stop:break
    if trace:plot_trace(args.out,f'{stage}_ials',trace,False)
    return lambda ids:BU[ids]@BV.T,best_ep,trace

def normalized(a):
    norm=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
    return a/norm,norm

def spectral_basis(x,c,seed):
    """Normalized bipartite graph, low-frequency projection and short diffusion."""
    from sklearn.utils.extmath import randomized_svd
    du=np.maximum(np.diff(x.indptr),1).astype(np.float32);di=np.maximum(degrees(x),1)
    Z=(sp.diags(du**-.5)@x@sp.diags(di**-.5)).tocsr().astype(np.float32)
    _,sig,vt=randomized_svd(Z,n_components=min(c['dim'],min(x.shape)-1),n_iter=5,random_state=seed)
    vt=vt.astype(np.float32);sig=sig.astype(np.float32)
    H=(x@sp.diags(di**-.5)).tocsr();projection=np.asarray(H@vt.T,np.float32)
    edges=np.linspace(0,len(sig),4,dtype=int)
    def bands(ids):
        uu=projection[ids];parts=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            parts.append(((uu[:,lo:hi]*sig[lo:hi]**2)@vt[lo:hi])*di**-.25)
        parts.append(((H[ids]@Z.T)@Z).toarray()*di**-.25)
        ans=np.stack(parts,axis=2).astype(np.float32)
        # Per-query scale normalization across unseen, visible catalogue only.
        for j,u in enumerate(ids):
            valid=degrees_visible.copy();valid[row(x,int(u))]=False
            if valid.any():
                scale=np.maximum(np.sqrt(np.mean(ans[j,valid]**2,axis=0)),1e-7)
                ans[j]=np.clip(ans[j]/scale,-30,30)
        return ans
    degrees_visible=degrees(x)>0
    return bands

def degree_group(x,ids):return np.digitize(np.diff(x.indptr)[ids],[5,15])

def fit_spectral(x,c,args,stage):
    """Fit degree-segment gates using only an internal masked calibration split."""
    from scipy.optimize import minimize
    candidates_users=np.flatnonzero(np.diff(x.indptr)>=2)
    uu=sample_users(candidates_users,min(900,args.tune_users),args.seed+171)
    gate=np.full((3,4),.25,np.float64);info=[]
    if len(uu)>=10:
        tr,y=block_split(x,uu,args.seed+172);bands=spectral_basis(tr,c,args.seed)
        groups=degree_group(tr,uu);samples=[[] for _ in range(3)]
        rng=np.random.default_rng(args.seed+173);active=degrees(tr)>0
        for st in range(0,len(uu),args.infer_batch):
            ids=uu[st:st+args.infer_batch];a=bands(ids)
            for j,u in enumerate(ids):
                p=row(y,int(u));valid=active.copy();valid[row(tr,int(u))]=False
                p=p[valid[p]]
                if not len(p):continue
                pool=np.unique(np.r_[p,*[top(np.where(valid,a[j,:,k],-np.inf),min(64,int(valid.sum()))) for k in range(4)],rng.choice(np.flatnonzero(valid),min(32,int(valid.sum())),replace=False)])
                f=a[j,pool].astype(np.float64);labels=np.isin(pool,p).astype(float);labels/=labels.sum()
                samples[groups[st+j]].append((f,labels))
        for g,ss in enumerate(samples):
            if len(ss)<8:continue
            # Convex regularized listwise objective on a probability simplex.
            def objective(w):
                loss=0.;grad=np.zeros(4)
                for f,y0 in ss:
                    z=f@w;z-=z.max();ex=np.exp(z);pr=ex/ex.sum()
                    loss+=np.log(ex.sum())-y0@z;grad+=f.T@(pr-y0)
                return loss/len(ss)+c['gate_reg']*np.sum((w-.25)**2),grad/len(ss)+2*c['gate_reg']*(w-.25)
            opt=minimize(objective,gate[g],jac=True,method='SLSQP',bounds=[(0,1)]*4,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(4)}],options={'maxiter':50,'ftol':1e-7})
            if opt.success and np.isfinite(opt.x).all():gate[g]=opt.x
            info.append({'group':g,'queries':len(ss),'weights':gate[g].tolist(),'converged':bool(opt.success)})
        del bands
    write_json(args.out/f'v009_{stage}_spectral_gates.json',{'bands':['low','mid','high','diffusion'],'groups':info,'weights':gate.tolist()})
    log(f'{stage}/spectral gates: {gate.round(3).tolist()}')
    bands=spectral_basis(x,c,args.seed)
    return lambda ids:np.einsum('bik,bk->bi',bands(ids),gate[degree_group(x,ids)].astype(np.float32),optimize=True)

def sample_unknown(rng,active,prob,seen,k):
    # Sample unknowns, never observed positives. Unknown does not imply dislike.
    available=active[~np.isin(active,seen)] if len(seen)>len(active)//3 else None
    if available is not None and not len(available):return np.empty(0,np.int32)
    if available is not None:return rng.choice(available,k,replace=True)
    out=[];count=0
    while count<k:
        size=max(8,2*(k-count))
        zz=active[rng.integers(len(active),size=size)] if prob is None else active[np.searchsorted(prob,rng.random(size),side="right")]
        zz=zz[~np.isin(zz,seen)];out.append(zz);count+=len(zz)
    return np.concatenate(out)[:k]

def fit_contrastive(x,c,args,stage,truth=None,users=None):
    """Masked-history cosine contrastive training with explicit analytical gradients.
    Each positive is removed from the profile. Unknowns receive a soft margin,
    optionally downweighted by graph-supported affinity; never label them certain negatives.
    """
    rng=np.random.default_rng(args.seed);n,m=x.shape;d=c['dim'];p=degrees(x);active=np.flatnonzero(p>0).astype(np.int32)
    pop_prob=(p[active]**.5);pop_prob/=pop_prob.sum();prob=np.cumsum(.75/len(active)+.25*pop_prob,dtype=np.float64) if c['sampling']!='uniform' else None
    if prob is not None:prob/=prob[-1];prob[-1]=1.
    E=rng.normal(0,1/np.sqrt(d),(m,d)).astype(np.float32);U=rng.normal(0,1/np.sqrt(d),(n,d)).astype(np.float32)
    AE=np.ones(m,np.float32)*.1;AU=np.ones(n,np.float32)*.1
    train_users=np.flatnonzero((np.diff(x.indptr)>=2)&(np.diff(x.indptr)<len(active)));trace=[];best=-1.;best_ep=0;bad=0;start=1;BE=E.copy();BU=U.copy();mix=c['id_mix']
    ck=checkpoint_path(x,'contrastive',c,args,stage,truth,users)
    if not args.no_resume and args.resume_from!='none' and ck.exists():
        with np.load(ck,allow_pickle=False) as z:
            E,U,AE,AU,BE,BU=[z[k] for k in ('E','U','AE','AU','BE','BU')];meta=json.loads(str(z['meta']))
        rng.bit_generator.state=meta['rng'];trace,best,best_ep,bad=meta['trace'],meta['best'],meta['best_ep'],meta['bad'];start=c['epochs']+1 if meta['finished'] else meta['epoch']+1
        log(f'{stage}/contrastive: restored epoch {start-1}')
    def scorer(E,U):
        en,_=normalized(E); counts=np.maximum(np.diff(x.indptr),1).astype(np.float32); profiles=(x@E)/counts[:,None]
        q,_=normalized(mix*U+(1-mix)*profiles)
        return lambda ids:q[ids]@en.T
    def update(table,acc,ids,grads):
        unique,inv=np.unique(ids,return_inverse=True);g=np.zeros((len(unique),d),np.float32);np.add.at(g,inv,grads)
        g+=c['reg']*table[unique];acc[unique]+=(g*g).sum(1)
        table[unique]-=c['lr']*g/(np.sqrt(acc[unique,None])+1e-8)
    if not len(train_users):raise ValueError('Contrastive training requires users with >=2 interactions and available unknowns')
    for ep in range(start,c['epochs']+1):
        total=0.;number=0
        # Multiple independently masked queries per user per epoch; the target is never in its own history.
        ordered=np.concatenate([rng.permutation(train_users) for _ in range(c.get("passes",1))])
        for st in range(0,len(ordered),128):
            ids=ordered[st:st+128];hs=[];positive=[];neg=[]
            for u in ids:
                h=row(x,int(u));perm=rng.permutation(h);positive.append(perm[0]);k=max(1,round((len(h)-1)*(1-c['mask'])))
                hs.append(perm[1:1+k]);neg.append(sample_unknown(rng,active,prob,h,c['negatives']))
            pos=np.asarray(positive,np.int32);neg=np.asarray(neg,np.int32);cand=np.column_stack([pos,neg]);profile=np.stack([E[h].mean(0) for h in hs])
            q,qn=normalized(mix*U[ids]+(1-mix)*profile);v,vn=normalized(E[cand]);s=np.einsum('bd,bkd->bk',q,v)
            # In the uncertainty variant, highly similar unknown items exert less negative pressure.
            confidence=np.ones_like(s[:,1:]);
            if c['sampling']=='uncertainty':confidence=np.where(s[:,1:]>.75,.25,1.).astype(np.float32)
            hinge=np.maximum(s[:,1:]-c['margin'],0);loss=1-s[:,0]+c['neg_weight']*(hinge*confidence).mean(1)
            ds=np.column_stack([-np.ones(len(ids),np.float32),c['neg_weight']*confidence*(hinge>0)/c['negatives']]).astype(np.float32)
            dq=np.einsum('bk,bkd->bd',ds,v);dq=(dq-q*(dq*q).sum(1,keepdims=True))/qn
            dv=ds[...,None]*q[:,None,:];dv=(dv-v*(dv*v).sum(2,keepdims=True))/vn
            profile_ids=np.concatenate(hs);pg=np.concatenate([np.repeat(((1-mix)*dq[j]/len(h))[None,:],len(h),axis=0) for j,h in enumerate(hs)])
            update(E,AE,np.r_[cand.ravel(),profile_ids],np.vstack([dv.reshape(-1,d),pg]));update(U,AU,ids,mix*dq)
            total+=float(loss.sum());number+=len(ids)
        r=monitor(trace,ep,total/number,scorer(E,U),x,truth,users,args)
        if truth is None or r['ndcg']>best+args.min_delta:best=r.get('ndcg',0.);best_ep=ep;bad=0;BE=E.copy();BU=U.copy()
        else:bad+=1
        stop=ep==c['epochs'] or (truth is not None and ep>=args.min_epochs and bad>=args.patience)
        atomic_npz(ck,E=E,U=U,AE=AE,AU=AU,BE=BE,BU=BU,meta=json.dumps(dict(trace=trace,best=best,best_ep=best_ep,bad=bad,epoch=ep,finished=stop,rng=rng.bit_generator.state)))
        log(f'{stage}/contrastive {r}');plot_trace(args.out,f'{stage}_contrastive',trace,args.live and truth is not None)
        if stop:break
    if trace:plot_trace(args.out,f'{stage}_contrastive',trace,False)
    return scorer(BE,BU),best_ep,trace

def fit_channel(x,name,c,args,device,stage,truth=None,users=None):
    if name=='ease':return full_ease(x,c['reg']),0,[]
    if name=='slim':
        w=slim_local(x,c);return lambda ids:(x[ids]@w).toarray(),0,[]
    if name=='ials':return fit_ials(x,c,args,device,stage,truth,users)
    if name=='spectral':return fit_spectral(x,c,args,stage),0,[]
    if name=='contrastive':return fit_contrastive(x,c,args,stage,truth,users)
    w=classic(x,name,c)
    return (lambda ids:(w[ids]@x).toarray()) if name=='userknn' else (lambda ids:(x[ids]@w).toarray()),0,[]

def grid(args):
    ep=args.epochs
    base=dict(dim=96,mask=.35,id_mix=.45,lr=.08,reg=.002,negatives=48,margin=.35,neg_weight=3.,sampling='uncertainty',passes=3,epochs=ep)
    g={
      'bm25':[dict(b=.65,k=400),dict(b=.35,k=600)],
      'rp3':[dict(alpha=.65,beta=.25,k=400),dict(alpha=.5,beta=.15,k=600)],
      'userknn':[dict(k=100),dict(k=60)],
      'slim':[dict(k=128,reg=8.,l1=.15,steps=80,signed=True),dict(k=128,reg=20.,l1=.5,steps=45,signed=False)],
      'ease':[dict(reg=100.),dict(reg=400.)],
      'ials':[dict(dim=64,alpha=15.,reg=.15,epochs=min(ep,14)),dict(dim=96,alpha=32.,reg=12.,epochs=min(ep,18)),dict(dim=64,alpha=40.,reg=3.,epochs=min(ep,16))],
      'spectral':[dict(dim=160,gate_reg=.5),dict(dim=320,gate_reg=1.5)],
      'contrastive':[base,{**base,'sampling':'uniform','reg':.008,'margin':.25},{**base,'sampling':'mixed','id_mix':.7,'neg_weight':5.,'dim':64},{**base,'id_mix':.15,'mask':.5,'reg':.005,'dim':128}]
    }
    if args.quick:
        for n in g:
            g[n]=g[n][:1];c=g[n][0]
            if 'epochs' in c:c.update(epochs=min(ep,3),dim=16)
            if n=='spectral':c['dim']=12
            if n=='slim':c.update(k=16,steps=8)
            if n=='contrastive':c.update(negatives=12,passes=1)
    return g

def tune(x,target,args,device):
    chosen_users=sample_users(target,args.tune_users,args.seed+502); tr,v=block_split(x,chosen_users,args.seed+501); users=eligible(v,chosen_users)
    if len(users)<4:raise ValueError("Insufficient tuning users")
    tune_key=hashlib.sha256(json.dumps([digest(tr),digest(v),users.tolist(),grid(args),args.seed,args.channel_top,args.infer_batch,args.patience,args.min_epochs,args.min_delta,str(device),hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:24]
    tune_cache=Path(args.checkpoint_dir)/f"tuning_{tune_key}.json"
    tune_cache.parent.mkdir(parents=True,exist_ok=True)
    if not args.no_resume and args.resume_from!="none" and tune_cache.exists():
        saved=json.loads(tune_cache.read_text())
        pd.DataFrame(saved["trials"]).to_csv(args.out/"v009_tuning.csv",index=False)
        write_json(args.out/"v009_selected_parameters.json",{**saved,"weights":dict(zip(CHANNELS,saved["weights"]))})
        sync_diagnostics(args.out, tune_cache.with_suffix(".reports"),"v009_",restore=True)
        log("Restored completed inner tuning")
        return saved["models"],np.array(saved["weights"],np.float64),users,saved["trials"]
    result={}; metrics={}; trials=[]
    for name,configs in grid(args).items():
        best=-1
        for ix,c in enumerate(configs):
            stage=f"tune_{ix+1}"
            f,ep,trace=fit_channel(tr,name,c,args,device,stage,v if "epochs" in c else None,users if "epochs" in c else None)
            rec=score_top(f,tr,users,args.channel_top,args.infer_batch)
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
            pd.DataFrame(trials).to_csv(args.out/"v009_tuning.csv",index=False)
    # Smaller weights for weak channels, but preserve their complementary candidates.
    w=np.array([max(.005,metrics[n]["NDCG@20"]) for n in CHANNELS])
    w=np.clip(w/max(w.max(),1e-9),.20,1.)
    write_json(args.out/"v009_selected_parameters.json",{"models":result,"weights":dict(zip(CHANNELS,w)),"metrics":metrics,"tuning_users":len(users)})
    def draw(fig):
        ax=fig.add_subplot(111);ax.bar(CHANNELS,[metrics[n]["NDCG@20"] for n in CHANNELS]);ax.tick_params(axis="x",rotation=25);ax.set(ylabel="Inner NDCG@20",title="Selected configurations (not outer test)")
    display_plot(args.out/"v009_tuning.png",draw,args.live)
    write_json(tune_cache,{"models":result,"weights":w.tolist(),"metrics":metrics,"tuning_users":len(users),"trials":trials})
    for prefix in ("v009_tune_","v009_tuning","v009_selected_parameters"):
        sync_diagnostics(args.out,tune_cache.with_suffix(".reports"),prefix)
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
        if st%max(args.infer_batch,((2048//args.infer_batch)*args.infer_batch))==0:log(f"Candidate scoring: {st}/{len(users)} users")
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
            priority=rf.copy()
            for gl in graph_lists:priority[np.searchsorted(union,gl)]+=.25/(args.rrf_k+np.arange(1,len(gl)+1))
            order=top(priority+1e-10*np.log1p(pop[union]),len(union))
            mand=np.searchsorted(union,mandatory)
            picked=np.r_[mand,order[~np.isin(order,mand)]][:args.pool_size]
            pool=union[picked]; rr=rr[picked]; rf=rf[picked]
            # Store pool in retrieval-priority order; curve cutoffs now have a consistent meaning.
            o=top(priority[picked]+1e-10*np.log1p(pop[pool]),len(pool));pool=pool[o];rr=rr[o];rf=rf[o]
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
            sync_diagnostics(args.out,cache.with_suffix(".reports"),f"v009_{stage}_fold{fold+1}_",restore=True)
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
            tmp=cache.with_suffix(".tmp")
            with open(tmp,"wb") as stream:
                np.savez(stream,ptr=np.r_[0,np.cumsum([len(q[1]) for q in fold_queries])],items=np.concatenate([q[1] for q in fold_queries]),features=np.concatenate([q[2] for q in fold_queries]),labels=np.concatenate([q[3] for q in fold_queries]),relevant=np.array([q[4] for q in fold_queries]),users=np.array([q[0] for q in fold_queries]))
            os.replace(tmp,cache);sync_diagnostics(args.out,cache.with_suffix(".reports"),f"v009_{stage}_fold{fold+1}_");log(f"Saved OOF fold: {cache.name}")
        queries.extend(fold_queries)
    if len(queries)<10:raise ValueError("Too few OOF queries for ranker")
    return queries
def reciprocal(s):
    r=np.empty(len(s),np.float32);r[top(s,len(s))]=np.arange(1,len(s)+1);return 1/(20+r)

def baseline_scores(f,name):
    if name=='rrf':return f[:,RRF_COL]
    if name=='score':return f[:,FUSION_COL]
    if name=='hybrid':return .5*reciprocal(f[:,RRF_COL])+.5*reciprocal(f[:,FUSION_COL])
    raise ValueError(name)

def mean_ndcg(queries,lists):
    vals=[]
    for q,s in zip(queries,lists):
        ix=top(s,20);vals.append(float(q[3][ix]@DISC[:len(ix)]/DISC[:min(q[4],20)].sum()))
    return float(np.mean(vals)) if vals else 0.

def standardize(f,stats):return np.clip((np.asarray(f,np.float32)-stats[0])/stats[1],-8,8)

def model_score(model,f):
    z=standardize(f,model['stats']);p=model['params'];s=z@p['w']
    if 'a' in p:s+=np.tanh(z@p['a']+p['b'])@p['v']
    return s

def listwise_fit(train,valid,args,tag,c,fixed=None):
    """Regularized listwise softmax over retrieved candidates; gradients in NumPy.
    Hard and random unknown candidates are low-confidence competitors, not certified dislikes.
    The loss distribution is normalized over retrieved positives only. Queries with no
    candidate positive are excluded from updates but included in validation NDCG.
    """
    rng=np.random.default_rng(args.seed+914);d=len(FEATURES)
    train=[q for q in train if q[3].any() and not q[3].all()]
    if not train:raise ValueError('No mixed-label training queries')
    sample=np.concatenate([q[2][::max(1,len(q[2])//24)] for q in train[:min(2500,len(train))]]).astype(np.float32)
    stats=np.stack([sample.mean(0),np.maximum(sample.std(0),.005)]);del sample
    p={'w':np.zeros(d,np.float32)}
    if c['width']:
        h=c['width'];p.update(a=rng.normal(0,.15/np.sqrt(d),(d,h)).astype(np.float32),b=np.zeros(h,np.float32),v=np.zeros(h,np.float32))
    m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(z) for k,z in p.items()};t=0;trace=[];best=-1.;best_ep=0;best_p={k:z.copy() for k,z in p.items()};bad=0
    maxep=fixed if fixed is not None else args.listwise_epochs
    probe=[train[i] for i in rng.choice(len(train),min(400,len(train)),replace=False)]
    hkey=hashlib.sha256(json.dumps([VERSION,tag,c,maxep,args.seed,args.patience,args.min_delta,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode())
    for collection in (train,valid):
        for q in collection:
            hkey.update(np.asarray([q[0],q[4]],np.int64).tobytes());hkey.update(q[1].tobytes());hkey.update(q[2].tobytes());hkey.update(q[3].tobytes())
    ck=Path(args.checkpoint_dir)/('listwise_'+hkey.hexdigest()[:24]+'.npz');start=1
    if not args.no_resume and args.resume_from!='none' and ck.exists():
        with np.load(ck,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']));stats=z['stats'];p={k:z['p_'+k] for k in p};m={k:z['m_'+k] for k in p};v={k:z['v_'+k] for k in p};best_p={k:z['best_'+k] for k in p}
        t=meta['t'];trace=meta['trace'];best=meta['best'];best_ep=meta['best_ep'];bad=meta['bad'];rng.bit_generator.state=meta['rng'];start=maxep+1 if meta['finished'] else meta['epoch']+1
        log(f'{tag}: restored epoch {start-1}')
    for ep in range(start,maxep+1):
        loss=0.;nq=0
        order=rng.permutation(len(train))
        for st in range(0,len(order),24):
            gg={k:np.zeros_like(z) for k,z in p.items()};count=0
            # Variable candidate count: select all retrieved positives, hard negatives
            # from top base ranks, and random remaining unknown candidates.
            for i in order[st:st+24]:
                q=train[i];f=q[2];y=q[3];pos=np.flatnonzero(y);neg=np.flatnonzero(y==0)
                hard=neg[top(f[neg,FUSION_COL],min(72,len(neg)))];other=np.setdiff1d(neg,hard)
                random_negs=rng.choice(other,min(72,len(other)),replace=False)
                ix=np.r_[pos,hard,random_negs];z=standardize(f[ix],stats);target=np.r_[np.full(len(pos),1/len(pos)),np.zeros(len(ix)-len(pos))].astype(np.float32)
                score=z@p['w'];hidden=None
                if c['width']:
                    hidden=np.tanh(z@p['a']+p['b']);score+=hidden@p['v']
                # Conservative competitor weights: random unknowns are not hard negatives.
                offset=np.r_[np.zeros(len(pos)+len(hard)),np.full(len(random_negs),np.log(.5))]
                logits=score+offset;logits-=logits.max();ex=np.exp(logits);pr=ex/ex.sum()
                g=(pr-target).astype(np.float32);weight=float(DISC[:min(20,len(pos))].sum()/DISC[:min(20,q[4])].sum());g*=weight
                loss+=weight*float(np.log(ex.sum())-target@logits);count+=1
                gg['w']+=z.T@g
                if hidden is not None:
                    gg['v']+=hidden.T@g;dh=(g[:,None]*p['v'])*(1-hidden*hidden);gg['a']+=z.T@dh;gg['b']+=dh.sum(0)
            if not count:continue
            nq+=count;t+=1
            for k in p:
                g=gg[k]/count+c['reg']*p[k];m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
                p[k]-=c['lr']*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
        model={'stats':stats,'params':p};r={'epoch':ep,'train_loss':loss/max(1,nq),'train_probe_ndcg':mean_ndcg(probe,[model_score(model,q[2]) for q in probe])}
        if valid:
            r['ndcg']=mean_ndcg(valid,[model_score(model,q[2]) for q in valid]);r['recall']=float(np.mean([q[3][top(model_score(model,q[2]),20)].sum()/q[4] for q in valid]))
        trace.append(r);log(f'{tag} {r}')
        if not valid or r['ndcg']>best+args.min_delta:best=r.get('ndcg',0.);best_ep=ep;best_p={k:z.copy() for k,z in p.items()};bad=0
        else:bad+=1
        # Live two-panel curves: training loss and both ranking diagnostics.
        pd.DataFrame(trace).to_csv(args.out/f'v009_{tag}_trace.csv',index=False)
        def draw(fig):
            ax=fig.add_subplot(121);ax.plot([z['epoch'] for z in trace],[z['train_loss'] for z in trace]);ax.set(title=tag,xlabel='Epoch',ylabel='Listwise objective')
            ax=fig.add_subplot(122);ax.plot([z['epoch'] for z in trace],[z['train_probe_ndcg'] for z in trace],label='Training probe (optimistic)')
            if valid:ax.plot([z['epoch'] for z in trace],[z['ndcg'] for z in trace],label='Held-out OOF users');ax.axvline(best_ep,ls='--',color='black',label='Best epoch')
            ax.set(xlabel='Epoch',ylabel='NDCG@20');ax.legend()
        display_plot(args.out/f'v009_{tag}.png',draw,args.live and bool(valid))
        stop=ep==maxep or (bool(valid) and ep>=min(5,maxep) and bad>=args.patience)
        state={'stats':stats,'meta':json.dumps(dict(epoch=ep,finished=stop,t=t,trace=trace,best=best,best_ep=best_ep,bad=bad,rng=rng.bit_generator.state))}
        for prefix,values in [('p_',p),('m_',m),('v_',v),('best_',best_p)]:state.update({prefix+k:z for k,z in values.items()})
        atomic_npz(ck,**state)
        if stop:break
    if trace:
        pd.DataFrame(trace).to_csv(args.out/f'v009_{tag}_trace.csv',index=False)
        def draw_final(fig):
            ax=fig.add_subplot(121);ax.plot([z['epoch'] for z in trace],[z['train_loss'] for z in trace]);ax.set(title=tag,xlabel='Epoch',ylabel='Listwise objective')
            ax=fig.add_subplot(122);ax.plot([z['epoch'] for z in trace],[z['train_probe_ndcg'] for z in trace],label='Training probe (optimistic)')
            if valid:ax.plot([z['epoch'] for z in trace],[z['ndcg'] for z in trace],label='Held-out OOF users');ax.axvline(best_ep,ls='--',color='black',label='Best epoch')
            ax.set(xlabel='Epoch',ylabel='NDCG@20');ax.legend()
        display_plot(args.out/f'v009_{tag}.png',draw_final,False)
    return {'stats':stats,'params':best_p},best_ep,trace

def xgb_matrix(queries,train=False):
    import xgboost as xgb
    q=[z for z in queries if not train or (z[3].any() and not z[3].all())]
    if not q:raise ValueError('No ranker queries')
    mat=xgb.DMatrix(np.concatenate([z[2] for z in q]).astype(np.float32),label=np.concatenate([z[3] for z in q]),feature_names=FEATURES)
    mat.set_group(np.array([len(z[1]) for z in q],dtype=np.uint32))
    if train:mat.set_weight(np.array([DISC[:min(20,int(z[3].sum()))].sum()/DISC[:min(20,z[4])].sum() for z in q],np.float32))
    return mat,q

def xgb_fit(train,valid,args,tag,fixed=None):
    import xgboost as xgb
    params={'objective':'rank:ndcg','eval_metric':'ndcg@20','tree_method':'hist','eta':.045,'max_depth':4,'min_child_weight':15,'subsample':.85,'colsample_bytree':.85,'lambda':25.,'alpha':.4,'max_bin':64,'seed':args.seed,'nthread':args.threads,'lambdarank_pair_method':'topk','lambdarank_num_pair_per_sample':20}
    dtr,tr=xgb_matrix(train,True)
    if fixed is not None:return xgb.train(params,dtr,num_boost_round=fixed,verbose_eval=False),fixed,[]
    dval,va=xgb_matrix(valid);history={}
    def custom_metric(pred,mat):
        qs=va if mat is dval else tr;parts=np.split(pred,np.cumsum([len(q[1]) for q in qs])[:-1]);return 'full_ndcg20',mean_ndcg(qs,parts)
    class Live(xgb.callback.TrainingCallback):
        def after_iteration(self,model,epoch,evals_log):
            if epoch%10==0:
                rows={k:vv['full_ndcg20'] for k,vv in evals_log.items()};pd.DataFrame(rows).to_csv(args.out/f'v009_{tag}_trace.csv',index_label='round_zero_based')
                def draw(fig):
                    ax=fig.add_subplot(111)
                    for k,v in rows.items():ax.plot(np.arange(1,len(v)+1),v,label=k)
                    ax.set(xlabel='Boosting round',ylabel='Full-truth NDCG@20',title=tag);ax.legend()
                display_plot(args.out/f'v009_{tag}.png',draw,args.live)
            return False
    model=xgb.train(params,dtr,num_boost_round=args.ranker_rounds,evals=[(dtr,'train'),(dval,'validation')],custom_metric=custom_metric,maximize=True,early_stopping_rounds=args.ranker_patience,evals_result=history,verbose_eval=25,callbacks=[Live()]);rounds=int(model.best_iteration)+1
    rows={k:vv['full_ndcg20'] for k,vv in history.items()};pd.DataFrame(rows).to_csv(args.out/f'v009_{tag}_trace.csv',index_label='round_zero_based')
    def draw(fig):
        ax=fig.add_subplot(111)
        for k,v in rows.items():ax.plot(np.arange(1,len(v)+1),v,label=k)
        ax.axvline(rounds,ls='--',color='black',label='Best round');ax.set(xlabel='Boosting round',ylabel='Full-truth NDCG@20',title=tag);ax.legend()
    display_plot(args.out/f'v009_{tag}.png',draw,args.live)
    return model,rounds,rows

def rank_scores(model,features,choice):
    pred=[model_score(model['linear'],features),model_score(model['mlp'],features)]
    if 'xgb' in model:
        import xgboost as xgb
        pred.append(model['xgb'].predict(xgb.DMatrix(np.asarray(features,np.float32),feature_names=FEATURES),iteration_range=(0,choice['xgb_rounds'])))
    else:pred.append(np.zeros(len(features),np.float32))
    return np.column_stack(pred)

def recipe_scores(f,s,choice):
    w=choice['weights'];basis=[baseline_scores(f,choice['baseline']),s[:,0],s[:,1],s[:,2]]
    return sum(a*reciprocal(z) for a,z in zip(w,basis) if a>0)

def save_ranker(model,path):
    values={}
    for name in ('linear','mlp'):
        values[name+'_stats']=model[name]['stats']
        values.update({name+'_'+k:v for k,v in model[name]['params'].items()})
    atomic_npz(path,**values)
    if 'xgb' in model:model['xgb'].save_model(str(Path(path).with_suffix('.ubj')))

def train_ranker(queries,args,fixed=None):
    # No held-out outer labels are passed here. Train, early stopping and fusion
    # selection use disjoint user identities within cross-fitted OOF queries.
    import importlib.util
    use_xgb=not args.no_xgb and importlib.util.find_spec('xgboost') is not None
    if not use_xgb:log('LambdaMART disabled/unavailable; using NumPy listwise models.')
    configs={'linear':dict(width=0,lr=.006,reg=.04),'mlp':dict(width=32,lr=.003,reg=.015)}
    if fixed is not None:
        choice=fixed;model={}
        for name,c in configs.items():model[name]=listwise_fit(queries,[],args,'final_'+name,c,fixed=choice[name+'_epochs'])[0]
        if choice['xgb_rounds']>0:model['xgb']=xgb_fit(queries,[],args,'final_xgb',fixed=choice['xgb_rounds'])[0]
        return model,choice,{'refit_queries':len(queries),'choice':choice}
    rng=np.random.default_rng(args.seed+801);order=rng.permutation(len(queries));nv=max(2,round(.15*len(order)))
    val=[queries[i] for i in order[:nv]];sel=[queries[i] for i in order[nv:2*nv]];tr=[queries[i] for i in order[2*nv:]]
    assert len({q[0] for q in tr+val+sel})==len(tr)+len(val)+len(sel)
    model={};choice={};traces={}
    for name,c in configs.items():
        model[name],choice[name+'_epochs'],traces[name]=listwise_fit(tr,val,args,name,c)
    choice['xgb_rounds']=0
    if use_xgb:model['xgb'],choice['xgb_rounds'],traces['xgb']=xgb_fit(tr,val,args,'xgb')
    allpred=rank_scores(model,np.concatenate([q[2] for q in sel]),choice);pred=np.split(allpred,np.cumsum([len(q[1]) for q in sel])[:-1]);del allpred
    trials=[];best=-1.;selected=None;trial_values=[]
    # Choose only a compact set of recipes, with a conservative tie preference.
    mixtures=[(1,0,0,0),(.75,.25,0,0),(.5,.5,0,0),(.75,0,.25,0),(.5,0,.5,0),(.5,.25,.25,0),(.25,.375,.375,0),(0,1,0,0),(0,0,1,0),(0,.5,.5,0)]
    if use_xgb:mixtures += [(.75,0,0,.25),(.5,0,0,.5),(.5,.125,.125,.25),(.25,.25,.25,.25),(0,0,0,1),(0,.25,.25,.5)]
    for b in ('score','rrf','hybrid'):
        for w in mixtures:
            rc={**choice,'weights':w,'baseline':b};vals=[recipe_scores(q[2],p,rc) for q,p in zip(sel,pred)]
            per=np.array([float(q[3][top(z,20)]@DISC[:min(20,len(z))]/DISC[:min(q[4],20)].sum()) for q,z in zip(sel,vals)])
            score=float(per.mean());trials.append({'baseline':b,'weights':list(w),'selection_ndcg':score});trial_values.append(per)
    base_ids=[i for i,t in enumerate(trials) if t['weights']==[1,0,0,0]]
    ref=max(base_ids,key=lambda i:trials[i]['selection_ndcg']);baseline=trial_values[ref];best=trials[ref]['selection_ndcg'];winner=ref
    # Guard against selecting a complex reranker on a noisy apparent gain.
    # Require at least one paired standard error of improvement over the best fixed fusion.
    # This is a conservative selection heuristic, not a significance test.
    for i,(trial,per) in enumerate(zip(trials,trial_values)):
        differences=per-baseline;delta=float(differences.mean());se=float(differences.std(ddof=1)/np.sqrt(len(differences))) if len(differences)>1 else 0.
        threshold=max(.0005,args.min_delta,se);passes=(i in base_ids) or delta>threshold
        trial.update(delta_vs_best_base=delta,paired_standard_error=se,required_gain=threshold,passes_guard=bool(passes))
        if passes and trial['selection_ndcg']>best+args.min_delta:best=trial['selection_ndcg'];winner=i
    selected={**choice,'weights':trials[winner]['weights'],'baseline':trials[winner]['baseline']}
    # Refit with frozen best epochs; selection data are not used to select again.
    info={'train_queries':len(tr),'early_stop_queries':len(val),'fusion_selection_queries':len(sel),'selected_ndcg':best,'selected':selected,'trials':trials,'traces':traces,'note':'OOF full-truth NDCG; zero-hit pools included; separate early-stop and recipe selection users. Non-baseline recipes must exceed one paired standard error and a minimum 0.0005 gain over best fixed fusion.'}
    write_json(args.out/'v009_ranker_selection.json',info)
    pd.DataFrame(trials).to_csv(args.out/'v009_fusion_trials.csv',index=False)
    pd.DataFrame({'feature':FEATURES,'linear_weight':model['linear']['params']['w']}).to_csv(args.out/'v009_linear_weights.csv',index=False)
    def draw(fig):
        ax=fig.add_subplot(111);best_trials=sorted(trials,key=lambda t:t['selection_ndcg'])[-10:];ax.barh([t['baseline']+' '+str(t['weights']) for t in best_trials],[t['selection_ndcg'] for t in best_trials]);ax.set(title='OOF fusion selection (top 10)',xlabel='NDCG@20')
    display_plot(args.out/'v009_fusion_selection.png',draw,args.live)
    # Train same configurations on all OOF queries with frozen lengths.
    del model;gc.collect()
    model={name:listwise_fit(queries,[],args,'outer_refit_'+name,c,fixed=selected[name+'_epochs'])[0] for name,c in configs.items()}
    if selected['xgb_rounds']>0:model['xgb']=xgb_fit(queries,[],args,'outer_refit_xgb',fixed=selected['xgb_rounds'])[0]
    save_ranker(model,args.out/'v009_ranker_outer.npz')
    return model,selected,info

def predict(x,fs,users,weights,args,model,choice,truth=None):
    per={n:[] for n in CHANNELS}; loo={n:[] for n in CHANNELS}
    ranked=[];rrfs=[];ltr=[];mlps=[];xgbs=[];score_fused=[];hybrid=[];pools=[]; pending=[]
    def flush():
        if not pending:return
        ff=np.concatenate([p[2] for p in pending]); ss=rank_scores(model,ff,choice)
        for (u,p,f,lists,rr),s in zip(pending,np.split(ss,np.cumsum([len(p[1]) for p in pending])[:-1])):
            rf=f[:,RRF_COL]
            ranked.append(p[top(recipe_scores(f,s,choice),20)])
            if truth is not None:
                pools.append(p);rrfs.append(p[top(rf,20)]);ltr.append(p[top(s[:,0],20)]);mlps.append(p[top(s[:,1],20)]);xgbs.append(p[top(s[:,2],20)]);score_fused.append(p[top(baseline_scores(f,"score"),20)]);hybrid.append(p[top(baseline_scores(f,"hybrid"),20)])
                for i,n in enumerate(CHANNELS):
                    per[n].append(lists[i]);loo[n].append(p[top(rf-rr[:,i]*weights[i],20)])
        pending.clear()
    for q in candidates(x,fs,users,weights,args):
        pending.append(q)
        if len(pending)>=args.infer_batch:flush()
    flush()
    if truth is None:return ranked,None
    m={"selected":metric(ranked,truth,users),"rrf":metric(rrfs,truth,users),"listwise_only":metric(ltr,truth,users),"mlp_only":metric(mlps,truth,users),"score_fusion":metric(score_fused,truth,users),"hybrid_fusion":metric(hybrid,truth,users),
       "channel_ablation":{n:{**metric(v,truth,users),**coverage(v,truth,users,args.channel_top)} for n,v in per.items()},
       "rrf_leave_one_out_fixed_pool":{n:metric(v,truth,users) for n,v in loo.items()},
       "candidate_coverage":{str(k):coverage(pools,truth,users,k) for k in sorted(set([20,100,250,500,args.pool_size])) if k<=args.pool_size},
       "mean_pool_size":float(np.mean([len(p) for p in pools]))}
    if 'xgb' in model:m['xgb_only']=metric(xgbs,truth,users)
    # True unique positives from each channel's untruncated candidate list.
    unique={n:0 for n in CHANNELS};union_hits=0
    rows=[]
    for j,u in enumerate(users):
        truth_u=row(truth,int(u));sets=[set(np.intersect1d(per[n][j],truth_u).tolist()) for n in CHANNELS]
        union_hits+=len(set.union(*sets))
        for i,n in enumerate(CHANNELS):unique[n]+=len(sets[i]-set.union(*(sets[k] for k in range(len(sets)) if k!=i)))
        r={'user_index':int(u),'history':int(x.indptr[u+1]-x.indptr[u]),'positives':len(truth_u),'pool_hits':int(np.isin(pools[j],truth_u).sum())}
        for name,recs in [('selected',ranked),('rrf',rrfs),('score',score_fused),('linear',ltr),('mlp',mlps)]+([('xgb',xgbs)] if 'xgb' in model else []):
            hit=np.isin(recs[j],truth_u);r[name+'_ndcg']=float(hit@DISC[:len(hit)]/DISC[:min(20,len(truth_u))].sum())
        rows.append(r)
    m['unique_retrieved_positives']=unique;m['channel_union_hits']=union_hits
    df=pd.DataFrame(rows);df.to_csv(args.out/'v009_outer_per_user.csv',index=False)
    delta=(df.selected_ndcg-df.score_ndcg).to_numpy();rng=np.random.default_rng(args.seed+179)
    boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(300)])
    m['paired_selected_minus_score']={'delta':float(delta.mean()),'user_bootstrap_95pct':np.quantile(boot,[.025,.975]).tolist(),'note':'Conditional on this fitted model and one split; not a private leaderboard interval.'}
    hist=np.diff(x.indptr)[users];m["segments"]={}
    for name,mask in [("0_4",hist<5),("5_14",(hist>=5)&(hist<15)),("15_plus",hist>=15)]:
        m["segments"][name]=metric([r for r,z in zip(ranked,mask) if z],truth,users[mask])
    def draw(fig):
        ax=fig.add_subplot(121);names=list(CHANNELS)+["RRF","Score","Linear","MLP","Selected"]
        yy=[m["channel_ablation"][n]["NDCG@20"] for n in CHANNELS]+[m[k]["NDCG@20"] for k in ("rrf","score_fusion","listwise_only","mlp_only","selected")]
        ax.bar(names,yy);ax.tick_params(axis="x",rotation=45);ax.set(ylabel="NDCG@20",title="Outer validation")
        ax=fig.add_subplot(122);xx=[int(k) for k in m["candidate_coverage"]];v=list(m["candidate_coverage"].values())
        ax.plot(xx,[a["micro_recall"] for a in v],marker="o",label="Candidate recall");ax.plot(xx,[a["oracle_ndcg_at_20"] for a in v],marker="o",label="Oracle NDCG@20");ax.set(xlabel="Pool cutoff",title="Retrieval ceiling");ax.legend()
    display_plot(args.out/"v009_outer_ablation.png",draw,args.live)
    def draw2(fig):
        ax=fig.add_subplot(121);d=m["rrf_leave_one_out_fixed_pool"];ax.bar(list(d),[v["NDCG@20"]-m["rrf"]["NDCG@20"] for v in d.values()]);ax.tick_params(axis="x",rotation=40);ax.axhline(0,color="black");ax.set(title="Leave-one-channel-out RRF",ylabel="Delta NDCG@20")
        ax=fig.add_subplot(122);d=m["segments"];ax.bar(list(d),[v["NDCG@20"] for v in d.values()]);ax.set(title="History segments",ylabel="NDCG@20")
    display_plot(args.out/"v009_outer_segments.png",draw2,args.live)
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
    start=time.time();args.out=Path(args.output);args.out.mkdir(parents=True,exist_ok=True)
    device="cpu"
    if args.device=="cuda":log("V009 uses CPU BLAS by design; CUDA is not used.")
    log(f"CPU thread limit: {args.threads}; checkpoint root: {args.checkpoint_dir}")
    random.seed(args.seed); np.random.seed(args.seed)
    x,us,it,target,sample=load_data(args.data)
    log(f"{VERSION} ({PATCH}): {x.shape[0]} users, {x.shape[1]} items, {x.nnz} interactions, {len(target)} targets, {device}")
    # Submit-only still selects parameters without observing competition test labels.
    outer,truth=split(x,args.validation_seed)
    log(f"Outer edges: {outer.nnz} train / {truth.nnz} holdout")
    result={"version":VERSION,"patch":PATCH,"linear_solver":"CPU NumPy LAPACK","architecture":"Full EASE + signed SLIM + BM25 + RP3 + UserKNN + iALS + adaptive spectral + masked contrastive + cross-fitted listwise fusion","users":x.shape[0],"items":x.shape[1],"interactions":x.nnz,"targets":len(target),"device":str(device),"seed":args.seed,"validation_seed":args.validation_seed,"data_sha256":digest(x),"outer_train_sha256":digest(outer),"outer_truth_sha256":digest(truth),"protocol":"Global 20% outer holdout; query-block inner tuning and OOF; no outer selection","hyperparameters":vars(args)}
    with threadpool_limits(limits=args.threads):
        params,weights,tune_users,trials=tune(outer,target,args,device)
        result["selected_models"]=params;result["tuning"]=trials
        result["historical_reference"]={"V008_outer_ndcg":0.139612,"V007_outer_ndcg":0.14266952112818454,"V007_public_reported_approx":0.14,"R21_public_reported_approx":0.16,"R21_historical_outer_ndcg":0.15609,"note":"Historical scores are context, not paired comparisons."}
        queries=oof(outer,target,tune_users,params,weights,args,device,"outer")
        ranker,choice,info=train_ranker(queries,args); result["ranker"]=info
        del queries;gc.collect()
        write_json(args.out/"v009_metrics.json",result)
        if args.mode in ("validate","both"):
            fs=fit_all(outer,params,args,device,"outer_refit")
            uu=eligible(truth,target)
            _,result["validation"]=predict(outer,fs,uu,weights,args,ranker,choice,truth)
            result["validation"]["eligible_users"]=len(uu)
            write_json(args.out/"v009_metrics.json",result)
            log(f"Outer validation: {result['validation']['selected']}")
            del fs;gc.collect()
        if args.mode in ("submit","both"):
            if args.refit_ranker:
                qs=oof(x,target,tune_users,params,weights,args,device,"final")
                ranker,_,result["final_ranker"]=train_ranker(qs,args,fixed=choice)
                del qs;gc.collect()
            save_ranker(ranker,args.out/"v009_ranker_final.npz")
            fs=fit_all(x,params,args,device,"full_refit")
            rec,_=predict(x,fs,target,weights,args,ranker,choice)
            result["submission"]=submit(args.out/"submission_v009.csv",rec,x,us,it,target,sample)
    result["elapsed_seconds"]=round(time.time()-start,2)
    write_json(args.out/"v009_metrics.json",result)
    log(f"{VERSION} finished in {result['elapsed_seconds']}s")
    return result

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True);p.add_argument("--output",required=True)
    p.add_argument("--mode",choices=["validate","submit","both"],default="both")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--validation-seed",type=int,default=106139)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");p.add_argument("--force-cpu",action="store_true");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--epochs",type=int,default=24);p.add_argument("--min-epochs",type=int,default=6);p.add_argument("--patience",type=int,default=5);p.add_argument("--min-delta",type=float,default=.0001)
    p.add_argument("--graph-batch",type=int,default=8192);p.add_argument("--ae-batch",type=int,default=192);p.add_argument("--infer-batch",type=int,default=64)
    p.add_argument("--tune-users",type=int,default=2500);p.add_argument("--oof-users",type=int,default=9500);p.add_argument("--oof-folds",type=int,default=3)
    p.add_argument("--channel-top",type=int,default=420);p.add_argument("--pool-size",type=int,default=800);p.add_argument("--rrf-k",type=int,default=30)
    p.add_argument("--ranker-rounds",type=int,default=180);p.add_argument("--ranker-patience",type=int,default=30)
    p.add_argument("--checkpoint-dir",default="/kaggle/working/recsys_checkpoints/v009");p.add_argument("--resume-from",choices=["auto","none"],default="auto")
    p.add_argument("--checkpoint-every",type=int,default=1,help="Compatibility argument; V009 saves every epoch.")
    p.add_argument("--no-resume",action="store_true");p.add_argument("--no-tqdm",action="store_true")
    p.add_argument("--no-live",dest="live",action="store_false");p.set_defaults(live=True)
    p.add_argument("--reuse-outer-ranker",dest="refit_ranker",action="store_false");p.set_defaults(refit_ranker=True)
    p.add_argument("--listwise-epochs",type=int,default=20);p.add_argument("--no-xgb",action="store_true",help="Skip optional LambdaMART channel.")
    p.add_argument("--quick",action="store_true",help="Smoke mode with reduced search, not competition quality.")
    a=p.parse_args(argv)
    if a.force_cpu:a.device="cpu"
    if min(a.epochs,a.min_epochs,a.patience,a.graph_batch,a.ae_batch,a.listwise_epochs,a.infer_batch,a.tune_users,a.oof_users,a.oof_folds,a.ranker_rounds,a.ranker_patience,a.threads)<1 or a.channel_top<20 or a.pool_size<20 or a.rrf_k<1:p.error("Invalid size/epoch argument")
    if a.quick:
        a.listwise_epochs=min(a.listwise_epochs,3);a.epochs=min(a.epochs,3);a.tune_users=min(a.tune_users,80);a.oof_users=min(a.oof_users,120);a.ranker_rounds=min(a.ranker_rounds,12);a.ranker_patience=min(a.ranker_patience,3);a.pool_size=min(a.pool_size,100);a.channel_top=min(a.channel_top,40)
    return a
def review_zip(out):
    import zipfile
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dest=out/"V009_FULL_REVIEW.zip";tmp=out/".review.tmp"
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.write(Path(__file__),"source/version_009.py")
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix.lower() in {".json",".csv",".png",".txt"} and not p.name.endswith("_model.json"):
                z.write(p,"outputs/"+p.name)
    os.replace(tmp,dest);log(f"Review package: {dest}")
    return dest

def main(argv=None):
    args=parse_args(argv)
    try:
        result=run(args)
    except BaseException as e:
        try:
            import traceback
            out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
            (out/"v009_failure.txt").write_text(traceback.format_exc())
            review_zip(out)
        except Exception: pass
        raise
    review_zip(args.output)
    return result
if __name__=="__main__":main()
