"""Galactic binary, 1 yr, f = 3 mHz: relative vs exact lnL for uniform bins, points drawn from the Fisher Gaussian."""
import lisamodel, het
from het import *
f0=3e-3; fd=2e-16
def gb(p,t,fmin=None): return np.exp(-p["lnd"])*np.exp(-1j*(2*np.pi*(p["f"]*t+.5*p["fd"]*t*t)+2*p["phase"]))
lisamodel.h22=gb
K=["f","fd","lnd","ci","phase","psi","lam","sinb"]
P=lambda v: (lambda d: dict(d,theta_jn=np.arccos(d["ci"]),tc=0.))(dict(zip(K,v)))
def centre(p,t):
    k=geometry(p)[0]; T=.5*YR; kc=k@orbits(np.array([T]))[1]; return gb(p,t-(np.tensordot(k,orbits(t+T)[1],1)-kc))
dt=100.; t=np.arange(-.5*YR,.5*YR,dt); N=len(t); gs,_=make_gs(N,dt,1); Ci=gs.C_inv_times
v=np.array([f0,fd,45.,.6,.4,.7,1.1,.4]); S=lambda p:(lambda h:np.real(channels(p,t,h,1)*h))(centre(p,t))
s=S(P(v)); v[2]+=np.log(np.sqrt(sum(x@Ci(x) for x in s))/50); s=S(P(v)); rng=np.random.default_rng(2)
d=s+0; out={}
st=np.array([1e-10,1e-18,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4]); pr=np.array([1e-6,1e-14,2,.6,2,1,2,.6]); Y=None
for n in (400,200,100,50,25):
    e=np.unique(np.linspace(0,N-1,n).astype(int)); h0=centre(P(v),t); t0=time.time(); Dd=[];SS=None
    for c in range(2):
        Cd=Ci(d[c])
        if c==0: D,SS=compute_spline_summary_data_modes(h0[None],Cd,Ci,e,3)
        else: D=compute_D(h0,Cd,e,3)
        Dd.append(D)
    su=time.time()-t0
    w=lambda p:(lambda z:np.concatenate([z.real,z.imag],1))(channels(p,t[e],h0[e],1)); L=lambda p:(lambda W:sum(Dd[c]@W[c]-.5*W[c]@SS@W[c] for c in range(2)))(w(p))
    if Y is None:
        J=np.array([(w(P(v+h*np.eye(8)[i]))-w(P(v-h*np.eye(8)[i])))/(2*h) for i,h in enumerate(st)]); F=sum(J[:,c]@SS@J[:,c].T for c in range(2)); C=np.linalg.inv(F+np.diag(1/pr**2)); Y=v+(np.linalg.cholesky((C+C.T)/2)@rng.standard_normal((8,25))).T*np.repeat([1,3,6],[13,6,6])[:,None]; Y=np.array([y for y in Y if abs(y[3])<1])
        Hs=[S(P(y)) for y in Y]; ex=np.array([sum(d[c]@Ci(h[c])-.5*h[c]@Ci(h[c]) for c in range(2)) for h in Hs]); print("sigma f %.1e Hz, sky %.1f deg"%(np.sqrt(C[0,0]),np.degrees(np.sqrt(C[6,6]))),"exact depth",np.round(1250-ex,1))
    r=np.array([L(P(y)) for y in Y]); t0=time.time(); [L(P(v)) for _ in range(50)]; tr=(time.time()-t0)/50
    print(f"N={N} edges {n}: max|rel-exact| {np.abs(r-ex).max():.1e}, per call {tr*1e3:.2f} ms, set-up {su:.0f} s",flush=True); out[n]=np.abs(r-ex)
np.savez("res_gb.npz",n=list(out),d=np.array(list(out.values())),depth=1250-ex)
