"""Is the scatter of the best fit right? chi^2 of the signal parameters from the noise projected on their derivatives at the truth, for fresh noise with the true spectrum"""
import sys; i0=int(sys.argv[1]); sys.argv=["x","none"]
from pn_run import *
M=Model(); g=M.g; o=~M.m; rng=np.random.default_rng(900+i0); S=M.S; cols=[];co=[]
for s,f in zip(S,M.fid): e=s.edges(f); h=s.h0(f,t[:e[-1]+1]); b,cc=get_spline_basis(e,e[-1]+1,3); V=sp.hstack([b.multiply(h.real[:,None]),b.multiply(-h.imag[:,None])]).tocsc(); V.resize((N,V.shape[1])); cols.append(V); co+=[cc,cc]
V=sp.hstack(cols).tocsr(); R=sp.block_diag(co).tocsr(); L=[M.at(c,M.to_dl(c,np.array(TRUE[c])@parts(g.f)))[0] for c in range(2)]; P=[np.array(TRUE[c])@parts(g.f) for c in range(2)]; G=[g.solver(p,M.m) for p in P]; J=[];F=[]
for k,s in enumerate(S):
    sf=Surrogate(M,k,s.v,np.diag(s.steps[[i for i,n in enumerate(s.names) if n not in EXT4]])*1.); J.append(sf.J); F.append(np.linalg.inv(sum(sf.J[:,c]@L[c][M.sl[k],M.sl[k]]@sf.J[:,c].T for c in range(2))))
out=[]
if i0==0: zs=[[M.q["data"][c]-(M.d["hs"].sum(0)[c]*o) for c in range(2)]]
else: zs=[[np.fft.irfft(np.sqrt(.5/dt*P[c])*np.fft.rfft(rng.standard_normal(g.Lg)),n=g.Lg)[:N]*o for c in range(2)] for _ in range(12)]
for z in zs:
    a=[R.T@(V.T@G[c].solve(z[c])) for c in range(2)]; r=[sum(J[k][:,c]@a[c][M.sl[k]] for c in range(2)) for k in range(len(S))]; out.append([x@C@x for x,C in zip(r,F)])
out=np.array(out); np.save(f"pn_calib_{i0}.npy",out); print(("this data set" if i0==0 else "fresh noise: mean over 12"),np.round(out.mean(0),1),"+-",np.round(out.std(0)/np.sqrt(len(out)),1))
