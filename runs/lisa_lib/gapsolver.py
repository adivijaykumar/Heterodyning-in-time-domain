"""Exact C_oo^-1 for realistic LISA gaps (long and short).
Long gaps split the data into chunks. In a chunk the noise is Toeplitz with short gaps: Gohberg-Semencul + Gating.py (exact).
Chunks are coupled only through noise correlated across a long gap: conjugate gradients on the full C_oo, preconditioned with
the chunkwise inverse, removes that error in a few iterations."""
import numpy as np
from scipy import fft as sfft
from GS_product import GohbergSemenculProduct
from Gating import GatedInverseCovariance
def runs(m):
    e=np.flatnonzero(np.diff(np.r_[0,m.astype(int),0])); return list(zip(e[::2],e[1::2]))
def gap_mask(N,dt,rng,loss=.157,t0=0.):
    """repointing 3.5 h every 14 d, 100 s three times a day, unplanned: long (mean 1 d) until the loss is reached"""
    t=np.arange(N)*dt; D=t[-1]/86400; m=np.zeros(N,bool)
    for k in range(int(3*D)+1): s=(k+rng.uniform(.1,.9))/3*86400; m|=(t>=s)&(t<s+100)
    for k in range(int(D/14)+1): s=(5+14*k)*86400; m|=(t>=s)&(t<s+3.5*3600)
    while m.mean()<loss: s=rng.uniform(0,D)*86400; L=min(max(rng.exponential(1.),.05),3.)*86400; L=min(L,(loss-m.mean()+.005)*D*86400); m|=(t>=s)&(t<s+L)
    return m
class ChunkSolver:
    def __init__(s,x,acf,missing,longest=2000):
        s.N=N=len(missing); s.o=~missing; m=missing; cut=[r for r in runs(m) if r[1]-r[0]>longest]
        e=[0]+[i for r in cut for i in r]+[N]; s.ch=[]
        for a,b in zip(e[::2],e[1::2]):
            if b<=a or not s.o[a:b].any(): continue
            while m[a]: a+=1
            while m[b-1]: b-=1
            gs=GohbergSemenculProduct(x[:b-a],x[:b-a][::-1].copy()); sl=[slice(i,j) for i,j in runs(m[a:b])]
            s.ch.append((a,b,GatedInverseCovariance(gs,sl) if sl else gs))
        s.nf=sfft.next_fast_len(2*N,real=True); s.lam=sfft.rfft(np.concatenate([acf[:N],np.zeros(s.nf-2*N+1),acf[1:N][::-1]])).real
    def approx(s,v):
        """chunkwise inverse, exact within each chunk; only touches chunks where v is nonzero"""
        u=np.zeros_like(v,dtype=float)
        for a,b,g in s.ch:
            if v[a:b].any(): u[a:b]=g.C_inv_times(v[a:b])
        return u
    def C(s,v): return sfft.irfft(sfft.rfft(v*s.o,s.nf)*s.lam,s.nf)[:s.N]*s.o
    def solve(s,v,tol=1e-10,maxit=50):
        b=v*s.o; nb=np.linalg.norm(b); u=np.zeros(s.N); r=b.copy(); z=s.approx(r); q=z.copy(); rz=r@z; s.it=0; s.hist=[1.]
        while s.hist[-1]>tol and s.it<maxit:
            a=s.C(q); al=rz/(q@a); u+=al*q; r-=al*a; z=s.approx(r); n=r@z; q=z+n/rz*q; rz=n; s.it+=1; s.hist.append(np.linalg.norm(r)/nb)
        return u
