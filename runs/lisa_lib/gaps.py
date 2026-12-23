"""Exact inverse covariance of the samples that survive gaps, from the Gohberg-Semencul vectors of the full segment.
M = C^-1 (full). C_oo^-1 v = M v - M_og M_gg^-1 M_go v, i.e. two GS products per vector after one Cholesky of the missing block."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
class GappedCinv:
    def __init__(s,gs,x,missing):
        s.gs=gs; s.m=missing; g=np.flatnonzero(missing); s.g=g; n=len(g); N=len(x)
        z=np.concatenate(([0.],x[::-1][:-1])); start=np.r_[True,np.diff(g)>1]; st=np.flatnonzero(start)
        cols=np.empty((n,len(st)))                         # M[g, start of each gap]
        for k,i in enumerate(st):
            e=np.zeros(N); e[g[i]]=1; cols[:,k]=gs.C_inv_times(e)[g]
        G=np.empty((n,n)); G[:,st]=cols; inner=np.flatnonzero(~start); xi,zi=x[g],z[g]; which=np.cumsum(start)-1
        for r in range(n):
            if start[r]: G[r]=cols[:,which[r]]             # symmetry: row of a gap start
            else: G[r,inner]=G[r-1,inner-1]+(xi[r]*xi[inner]-zi[r]*zi[inner])/x[0]   # Trench recursion down the diagonals
        s.asym=np.abs(G-G.T).max()/np.abs(G).max(); s.ch=cho_factor((G+G.T)/2)
    def __call__(s,v):
        v=np.array(v,float); one=v.ndim==1; v=v.reshape(len(v),-1); v[s.m]=0
        u=s.gs.C_inv_times(v); p=np.zeros_like(v); p[s.g]=cho_solve(s.ch,u[s.g]); u-=s.gs.C_inv_times(p); u[s.m]=0
        return u[:,0] if one else u
