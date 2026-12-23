"""R-hat, effective sample size, recovery of the truth, widths and shifts between noise treatments"""
from pn_run import *
import glob
M=pickle.load(open("poc.pkl","rb")); S=M["S"]
for s in S[:2]: s.v[6]=0.          # true phase, see Model
L={m:[pickle.load(open(p,"rb")) for p in sorted(glob.glob(f"pn_{m}_*.pkl"))] for m in ("free","true","design") if glob.glob(f"pn_{m}_*.pkl")}; g=Grid(N); q=pickle.load(open("pn_data.pkl","rb"))
def conv(k,X):
    """phase and polarization wrap around: use the 4 amplitudes instead; keep distance and inclination as extra columns"""
    nm=S[k].names; X=np.atleast_2d(X); ie=[nm.index(n) for n in EXT4]; ii=[j for j in range(len(nm)) if j not in ie]; return np.column_stack([X[:,ii],amp(*X[:,ie].T).T,X[:,ie[:2]]])
for C in L.values():
    for c in C: c["v"]=[conv(k,v) for k,v in enumerate(c["v"])]
TR=[conv(k,s.v)[0] for k,s in enumerate(S)]
def rhat(C): n=min(map(len,C))//2; h=np.array([c[i*n:(i+1)*n] for c in C for i in (0,1)]); w=h.var(1,ddof=1).mean(0); return np.sqrt(((n-1)/n*w+h.mean(1).var(0,ddof=1))/w)
def ess(C):
    n=min(map(len,C)); o=[]
    for j in range(C[0].shape[1]):
        r=0
        for c in C: y=c[:n,j]-c[:n,j].mean(); a=np.correlate(y,y,"full")[n-1:]/(y@y+1e-300); k=np.argmax(a<.05) or n; r+=n/(1+2*a[1:k].sum())
        o.append(r)
    return np.array(o)
P={}
for m,C in L.items():
    R=[rhat([c["v"][k] for c in C]) for k in range(8)]; E=[ess([c["v"][k] for c in C]) for k in range(8)]; print(m,len(C),"chains; max R-hat per source",[float(round(r.max(),3)) for r in R],"min ESS",[int(e.min()) for e in E]); P[m]=[np.concatenate([c["v"][k] for c in C]) for k in range(8)]
D=[c["dl"].reshape(len(c["dl"]),-1) for c in L["free"]]; print("noise: max R-hat",rhat(D).max().round(3),"min ESS",int(ess(D).min())); D=np.concatenate(D)
lin=np.array([np.linalg.lstsq(g.B*np.sqrt(g.w)[:,None],q["P"][c]/(np.array(TRUE[c])@parts(g.f))*np.sqrt(g.w),rcond=None)[0]-1 for c in range(2)]).ravel(); z=(D.mean(0)-lin)/D.std(0); print("noise coefficients - truth [sigma]",np.round(z,1)); Ci=np.linalg.inv(np.cov(D.T)); print("chi2 of the 32 noise coefficients at the truth %.1f"%((D.mean(0)-lin)@Ci@(D.mean(0)-lin)))
for m in P:
    c2=[(p.mean(0)-u)[:-2]@np.linalg.inv(np.cov(p[:,:-2].T))@(p.mean(0)-u)[:-2] for p,u in zip(P[m],TR)]; print(m,"chi2 at the truth per source (11,11,7x6 parameters)",np.round(c2,1),"sum %.1f"%sum(c2),"max |z| %.1f"%max(np.abs((p.mean(0)-u)/p.std(0)).max() for p,u in zip(P[m],TR)))
for a in [m for m in ("free","design") if m in P and "true" in P]: print(a,"/ known noise: width ratio per source (median, min, max)",[tuple(np.round([np.median(r),r.min(),r.max()],2).tolist()) for r in (p.std(0)/t_.std(0) for p,t_ in zip(P[a],P["true"]))],"max shift [sigma] %.2f"%max(np.abs((p.mean(0)-t_.mean(0))/t_.std(0)).max() for p,t_ in zip(P[a],P["true"])))
