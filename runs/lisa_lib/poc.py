"""Joint heterodyned likelihood of overlapping LISA sources through realistic gaps.
s(t) = sum over sources of Re[z_k(t) h0_k(t)]; ln L = D.w - w.S.w/2 with w the ratios of ALL sources at their own bin edges.
S has the cross terms between sources, so changing one source never needs the time series again.
poc.py build | exact SEED | sample SEED"""
import sys,time,pickle
import lisamodel
from het import *
from gapsolver import *
from Spline_summary_data import get_spline_basis
import scipy.sparse as sp
D=30; dt=10.; N=int(D*day/dt); t=np.arange(N)*dt; TREF=.2*YR
GBK=["df","lnd","ci","phase","psi","lam","sinb"]
_h22=lisamodel.h22
def gb22(p,x,fmin=None): return np.exp(-p["lnd"])*np.exp(-1j*(2*np.pi*(p["f0"]+p["df"]*1e-8)*x+2*p["phase"]))
class Source:
    def __init__(s,kind,v,snr,**k): s.kind=kind; s.v=np.array(v,float); s.snr=snr; s.k=k; s.names=NAMES if kind=="MBHB" else GBK
    def p(s,v):
        if s.kind=="MBHB": return pdict(v)
        d=dict(zip(GBK,v)); return dict(d,theta_jn=np.arccos(d["ci"]),tc=0.,f0=s.k["f0"])
    def __enter__(s): lisamodel.h22=_h22 if s.kind=="MBHB" else gb22
    def __exit__(s,*a): lisamodel.h22=_h22
    def h0(s,v,x):
        with s:
            h=lisamodel.h22(s.p(v),x-s.p(v)["tc"]); return set_amplitude_floor(h,1e-10) if s.kind=="MBHB" else h
    def z(s,v,x,h0):
        with s: return channels(s.p(v),x,h0,1,Tref=TREF)
    def strain(s,v):
        """exact, on the full grid"""
        a,b=(0,min(N,int((v[-1]+400*s.k["M"]*MT)/dt))) if s.kind=="MBHB" else (0,N); h=s.h0(v,t[a:b]); o=np.zeros((2,N)); o[:,a:b]=np.real(s.z(v,t[a:b],h)*h); return o
    def edges(s,v):
        if s.kind=="GB": return np.unique(np.linspace(0,N-1,18).astype(int))
        x=t-v[-1]; n=min(N,int((v[-1]+200*s.k["M"]*MT)/dt)); return edges_for(x[:n],s.k["M"],150,1.5,40.)
    def ok(s,v):
        if s.kind=="MBHB": return .1<v[1]<=1 and abs(v[2])<.95 and abs(v[3])<.95 and abs(v[5])<1 and abs(v[9])<1 and 0<v[7]<np.pi
        return abs(v[2])<1 and abs(v[6])<1 and 0<v[4]<np.pi
    prior=property(lambda s: np.array([s.v[0]*.1,.3,.6,.6,2,.6,2,1,2,.6,1e4]) if s.kind=="MBHB" else np.array([30.,2,.6,2,1,2,.6]))
    steps=property(lambda s: np.array([s.v[0]*1e-7,1e-5,1e-5,1e-5,1e-4,1e-5,1e-4,1e-4,1e-5,1e-5,1e-3]) if s.kind=="MBHB" else np.array([1e-3]+[1e-4]*6))
def mb(M,q,c1,c2,ci,ph,ps,lam,sb,tc): m1=M/(1+q); return [mc(m1,q*m1),q,c1,c2,10.,ci,ph,ps,lam,sb,tc*day]
def sources():
    S=[Source("MBHB",mb(2e6,.5,.3,.1,.62,0.,.7,1.1,.4,21.3),1000,M=2e6),Source("MBHB",mb(9e5,.7,-.2,.4,-.5,0.,1.9,3.8,-.3,27.6),600,M=9e5)]
    r=np.random.default_rng(11)
    for f,q in zip((1.6e-3,2.1e-3,2.7e-3,3.3e-3,4.2e-3,5.6e-3),(25,30,40,50,60,40)): S.append(Source("GB",[0.,45.,r.uniform(-.9,.9),r.uniform(0,3),r.uniform(.3,2.8),r.uniform(0,6),r.uniform(-.8,.8)],q,f0=f))
    return S
def noise_model():
    Lg=2*sfft.next_fast_len(2*N,real=True); P=psd_A(np.arange(Lg//2+1)/(Lg*dt),1); acf=sfft.irfft(.5/dt*P,n=Lg); return x_and_y_from_psd_cepstrum(P,1/dt,N)[0],acf,Lg
def gram(g,V):
    """V^T C_oo^-1 V for sparse columns V in one chunk, with one product with Q = C^-1 per column: V^T Q V - R^T R, R = chol(Q_GG)^-1 (Q V)_G"""
    from scipy.linalg import solve_triangular
    t0=time.time(); gated=isinstance(g,GatedInverseCovariance); Q=g.product if gated else g
    if gated: V=sp.diags((~g.gated).astype(float))@V
    V=V.tocsc(); M=np.empty((V.shape[1],)*2); R=[]
    for i in range(0,V.shape[1],64):
        q=Q.C_inv_times(V[:,i:i+64].toarray()); M[:,i:i+64]=V.T@q
        if gated: R.append(q[g.gated])
    if gated: R=solve_triangular(g.Q_GG_cholesky[0],np.hstack(R),lower=True); M-=R.T@R
    return M,time.time()-t0
def W(z): return np.concatenate([z.real,z.imag],1)
if __name__=="__main__" and sys.argv[1]=="build":
    x,acf,Lg=noise_model(); S=sources(); seed=0
    m=gap_mask(N,dt,np.random.default_rng(seed))
    for q in S[:2]: m&=~((t>q.v[-1]-.25*day)&(t<q.v[-1]+.25*day))      # protected period: no gap within 6 h of a merger
    G=ChunkSolver(x,acf,m); rng=np.random.default_rng(5); lam=np.fft.rfft(acf).real
    data=np.array([np.fft.irfft(np.sqrt(lam)*np.fft.rfft(rng.standard_normal(Lg)),n=Lg)[:N] for _ in range(2)]); hs=[]
    for s in S:
        h=s.strain(s.v); q=np.sqrt(sum(a@G.approx(a*~m) for a in h)); j=4 if s.kind=="MBHB" else 1; s.v[j]+=np.log(q/s.snr); hs.append(h*s.snr/q); data+=hs[-1]
    print(f"gaps: seed {seed}, {m.mean():.1%} lost, {len(runs(m))} gaps, {len(G.ch)} chunks")
    data*=~m; fid=[s.v.copy() for s in S]
    def summary(fid):
        cols=[];co=[];meta=[]
        for s,f in zip(S,fid):
            e=s.edges(f); h=s.h0(f,t[:e[-1]+1]); b,c=get_spline_basis(e,e[-1]+1,3); V=sp.hstack([b.multiply(h.real[:,None]),b.multiply(-h.imag[:,None])]).tocsc(); V.resize((N,V.shape[1])); cols.append(V); co+= [c,c]; meta.append((e,h[e]))
        V=sp.hstack(cols).tocsr(); n=V.shape[1]; B=np.zeros((n,n)); t0=time.time()
        def one(c):
            a,b,g=c; Vc=V[a:b].tocsc(); k=np.flatnonzero(np.diff(Vc.indptr)); return (a,b,k,*gram(g,Vc[:,k]))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            for a,b,k,M,sec in ex.map(one,G.ch): B[np.ix_(k,k)]+=M; print(f'   chunk {b-a} samples, {len(k)} columns, {sec:.0f} s',flush=True)
        Cd=np.array([G.solve(d) for d in data]); A=np.array([V.T@c for c in Cd]); K=sp.block_diag(co).tocsr(); B=K.T@(K.T@B.T).T; print(f"summary data: {n} real weights, {time.time()-t0:.0f} s"); return A@K,(B+B.T)/2,meta,Cd
    for it in range(2):
        A,B,meta,Cd=summary(fid); off=np.r_[0,np.cumsum([2*len(e) for e,_ in meta])]; sl=[slice(a,b) for a,b in zip(off[:-1],off[1:])]; Cs=[]
        for s,f,(e,h0e),q in zip(S,fid,meta,sl):
            w=lambda v: W(s.z(v,t[e],h0e)); J=np.array([(w(f+h*np.eye(len(f))[i])-w(f-h*np.eye(len(f))[i]))/(2*h) for i,h in enumerate(s.steps)]); F=sum(J[:,c]@B[q,q]@J[:,c].T for c in range(2)); C=np.linalg.inv(F+np.diag(1/s.prior**2)); Cs.append((C+C.T)/2)
        if it==0:                                 # fiducials ~3 sigma from the truth, as after a search
            for i,(s,C) in enumerate(zip(S,Cs)):
                while True:
                    u=rng.standard_normal(len(C)); c=s.v+np.linalg.cholesky(C)@(3*u/np.linalg.norm(u))
                    if s.ok(c): fid[i]=c; break
    pickle.dump(dict(S=S,m=m,data=data,A=A,B=B,meta=meta,sl=sl,C=Cs,fid=fid,hs=np.array(hs),Cd=Cd),open("poc.pkl","wb"))
    for s,C in zip(S,Cs): print(s.kind,s.snr,{n:float("%.2g"%a) for n,a in zip(s.names,np.sqrt(np.diag(C)))})
    w=np.concatenate([W(s.z(s.v,t[e],h)) for s,(e,h) in zip(S,meta)],1); r=sum(A[c]@w[c]-.5*w[c]@B@w[c] for c in range(2)); tot=sum(hs)*~m; ex=sum(tot[c]@Cd[c]-.5*tot[c]@G.solve(tot[c]) for c in range(2)); print(f"at the truth: relative {r:.3f}, exact {ex:.3f}")
    c=np.array([[sum(hs[i][k]@G.approx(hs[j][k]*~m) for k in range(2)) for j in range(len(S))] for i in range(len(S))]); print("<s_i|s_j>/sigma-scale:\n",np.round(c/np.sqrt(np.outer(np.diag(c),np.diag(c))),3))
