"""Coordinates z in which each source has a nearly Gaussian posterior, from earlier samples: principal components of the parameters,
minus a polynomial of the wider components before them (cubic). Triangular, so always one-to-one, with a constant Jacobian.
python pn_map.py FILES -> pn_maps.pkl   (the samples only shape the proposals)"""
import sys,glob
AV=sys.argv; sys.argv=["x","none"]
from pn_run import *
class Tri:
    def __init__(s,M,k,X):
        nm=M.S[k].names; ii=[i for i,n in enumerate(nm) if n not in EXT4]; am=np.column_stack([X[:,ii],amp(*X[:,[nm.index(j) for j in EXT4]].T).T]); vc=X[np.argmin(np.sum(np.linalg.solve(np.linalg.cholesky(np.cov(am.T)),(am-am.mean(0)).T)**2,0))]
        s.g=g=Surrogate(M,k,vc,np.diag(X[:,ii].std(0))); U=np.array([g.toU(v) for v in X]); s.n=n=U.shape[1]; s.m,s.s=U.mean(0),U.std(0); w,V=np.linalg.eigh(np.corrcoef(U.T)); s.V=V[:,::-1]; c=(U-s.m)/s.s@s.V; s.csd=c.std(0); s.co=[]; s.sd=np.empty(n); s.lin=np.empty(n)
        for j in range(n):
            p=j; F=s.feat(c[:,:p]/s.csd[:p]) if p else np.ones((len(c),1)); q=np.linalg.lstsq(F,c[:,j],rcond=None)[0]; s.co.append(q); s.sd[j]=(c[:,j]-F@q).std(); F1=np.column_stack([np.ones(len(c)),c[:,:p]]); s.lin[j]=(c[:,j]-F1@np.linalg.lstsq(F1,c[:,j],rcond=None)[0]).std()
        s.Za=np.array([s.zof(u) for u in U]); s.C=np.cov(s.Za.T)
    def feat(s,x):
        x=np.clip(np.atleast_2d(x),-4,4); p=x.shape[1]; i,j=np.triu_indices(p); o=[np.ones((len(x),1)),x,x[:,i]*x[:,j]]; p3=p; t3=np.array([(a,b,c) for a in range(p3) for b in range(a,p3) for c in range(b,p3)]).T; o.append(x[:,t3[0]]*x[:,t3[1]]*x[:,t3[2]]); return np.concatenate(o,1)
    def f1(s,x):
        """the same features for one point, with cached indices"""
        p=len(x)
        if not hasattr(s,"ix"): s.ix={}
        if p not in s.ix: i,j=np.triu_indices(p); p3=p; s.ix[p]=(i,j,*np.array([(a,b,c) for a in range(p3) for b in range(a,p3) for c in range(b,p3)]).T)
        i,j,a,b,c=s.ix[p]; x=np.minimum(np.maximum(x,-4),4); return np.concatenate([[1.],x,x[i]*x[j],x[a]*x[b]*x[c]])
    def zof(s,U):
        c=(U-s.m)/s.s@s.V; z=np.empty(s.n)
        for j in range(s.n): p=j; z[j]=(c[j]-(s.f1(c[:p]/s.csd[:p]) if p else np.ones(1))@s.co[j])/s.sd[j]
        return z
    def fj(s,z):
        c=np.empty(s.n)
        for j in range(s.n): p=j; c[j]=z[j]*s.sd[j]+(s.f1(c[:p]/s.csd[:p]) if p else np.ones(1))@s.co[j]
        return s.m+s.s*(s.V@c),0.
def one(a):
    k,files=a; M=Model(); X=np.concatenate([pickle.load(open(f,"rb"))["v"][k] for f in files]); X=np.unique(X,axis=0); X=X[np.random.default_rng(k).permutation(len(X))[:6000]]; m=Tri(M,k,X); e=max(np.abs(m.fj(z)[0]-m.g.toU(v)).max() for z,v in zip(m.Za[:50],X[:50])); m.g.S=None; print(M.S[k].kind,M.S[k].snr,"round trip %.0e; width after removing a linear / cubic trend:"%e,np.round(m.lin/m.sd,1),flush=True); return m
if __name__=="__main__":
    from multiprocessing import get_context
    with get_context("fork").Pool(4) as p: maps=p.map(one,[(k,AV[1:]) for k in range(8)],chunksize=1)
    pickle.dump(maps,open("pn_maps.pkl","wb"))
