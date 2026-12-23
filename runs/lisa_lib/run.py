"""One LISA MBHB test. key=value arguments. Writes res_TAG.npz with relative and exact lnL at posterior and far points."""
from het import *
from cepstral_x import x_and_y_checked
from gaps import GappedCinv
import sys
a=dict(M=2e6,D=30,dt=10,gen=1,snr=2000,nin=150,dm=1.5,off=0,ns=300,npost=40,nfar=40,gaps=0,filt=0,pad=0.,end=1e9,tag="x",tdeg=3); a.update((k,type(a[k])(float(x)) if not isinstance(a[k],str) else x) for k,x in (s.split("=") for s in sys.argv[1:]))
M,D,dt,gen,SNR=a["M"],a["D"],a["dt"],a["gen"],a["snr"]; rng=np.random.default_rng(3); q=.5; m1=M/1.5; fref=max(1e-4,3e-5) if M<5e6 else 6e-5
P=lambda v: pdict(v,fref)
t=np.arange(-D*day,min(a["end"],max(3600.,150*M*MT)),dt); N=len(t)
Lg=sfft.next_fast_len(max(4*N,int(60*day/dt)),real=True); Lg+=Lg%2; S=psd_A(np.arange(Lg//2+1)/(Lg*dt),gen); acf=sfft.irfft(.5/dt*S,n=Lg)
t0=time.time(); x,y,info=x_and_y_checked(S,1/dt,N); gs=GohbergSemenculProduct(x,y); print("GS:",info,"%.1f s"%(time.time()-t0)); full=gs.C_inv_times
miss=np.zeros(N,bool)
if a["gaps"]:
    for d0,h in ((-26.,3.5),(-12.,3.5),(-5.,12.),(-3/24.,1.)): miss|=(t>=d0*day)&(t<d0*day+h*3600)           # repointings, unplanned, near merger
    for k in range(int(3*D)): s0=(-D+(k+rng.uniform(.2,.8))/3)*day; miss|=(t>=s0)&(t<s0+100)      # PAAM-like, 3 per day
t0=time.time(); Cinv=GappedCinv(gs,x,miss) if a["gaps"] else full; tg=time.time()-t0
if a["gaps"]:
    from scipy.linalg import matmul_toeplitz
    b=np.random.default_rng(0).standard_normal(N)*~miss; r=matmul_toeplitz((acf[:N],acf[:N]),Cinv(b))[~miss]-b[~miss]; print(f"gaps: {miss.sum()} of {N} samples in {np.sum(np.diff(miss.astype(int))==1)} gaps, set-up {tg:.1f} s, |C_oo C_oo^-1 v - v|/|v| = {np.linalg.norm(r)/np.linalg.norm(b):.1e}")
v=np.array([mc(m1,q*m1),q,.3,.1,np.log(2e4),np.cos(.9),.4,.7,1.1,.4,0.])
s=strain(P(v),t,gen); snr=np.sqrt(sum(h@full(h) for h in s)); v[4]+=np.log(snr/SNR); s*=SNR/snr
lam=np.fft.rfft(acf).real; noise=np.array([np.fft.irfft(np.sqrt(np.maximum(lam,0))*np.fft.rfft(rng.standard_normal(Lg)),n=Lg)[:N] for _ in range(2)])
data=(s+noise)*~miss; sg=np.sqrt(sum(h@Cinv(h) for h in s)); print(f"M={M:.0e} {D} d dt={dt} TDI{gen} N={N} SNR {SNR} ({sg:.0f} after gaps) at {np.exp(v[4])/1e3:.2f} Gpc")
PAD=40
class Filtered:
    """T = 1 - D^4 (delay 4L) from a grid extended by PAD samples on both sides to the data grid; C'^-1 = T^T C^-1 T"""
    def __init__(s):
        d=4*TL/dt; k=np.arange(-32,33)+int(round(d)); s.f=-np.sinc(k-d)*np.kaiser(65,9.); s.k=k; s.n=2*sfft.next_fast_len(N+4*PAD)
        h=np.zeros(s.n); h[k%s.n]+=s.f; h[0]+=1; s.H=sfft.rfft(h)
    def T(s,v): return sfft.irfft((sfft.rfft(v,s.n,axis=0).T*s.H).T,s.n,axis=0)[PAD:PAD+N]
    def Tt(s,u):
        p=np.zeros((N+2*PAD,)+u.shape[1:]); p[PAD:PAD+N]=u; return sfft.irfft((sfft.rfft(p,s.n,axis=0).T*np.conj(s.H)).T,s.n,axis=0)[:N+2*PAD]
    def __call__(s,v): return s.Tt(Cinv(s.T(v)))
def make(fid):
    if not a["filt"]: return Het(t,data,Cinv,fid,edges_for(t,M,a["nin"],a["dm"],a["pad"]),gen)
    F=Filtered(); tx=t[0]+dt*np.arange(-PAD,N+PAD); like=Het.__new__(Het); ed=edges_for(tx,M,a["nin"],a["dm"],a["pad"]); t0=time.time()
    h0=set_amplitude_floor(mode_at_centre(fid,tx),1e-8); like.t,like.gen,like.fid,like.e,like.h0e=tx,1,fid,ed,h0[ed]; like.D=[];like.S=[]
    for c in range(2):
        Cd=F.Tt(Cinv(data[c]))
        if c==0: D_,S_=compute_spline_summary_data_modes(h0[None],Cd,F,ed,3)
        else: D_=compute_D(h0,Cd,ed,3)
        like.D.append(D_); like.S.append(S_)
    like.setup=time.time()-t0; return like
like=make(P(v)); e=like.e
import het; het.pdict=P
F=fisher(like,v,np.array([v[0]*1e-7,1e-5,1e-5,1e-5,1e-4,1e-5,1e-4,1e-4,1e-5,1e-5,1e-3])); pr=np.array([v[0]*.1,.3,.6,.6,2,.6,2,1,2,.6,1e4]); C=np.linalg.inv(F+np.diag(1/pr**2)); C=(C+C.T)/2; Lc=np.linalg.cholesky(C); fid=v.copy()
if a["off"]:
    u=rng.standard_normal(11); u*=a["off"]/np.linalg.norm(u); fid=v+Lc@u; print("fiducial: lnL - lnL(true) = %.1f"%(like.lnl(P(fid))-like.lnl(P(v)))); like=make(P(fid))
print(f"edges {len(e)}, summary data {like.setup:.1f} s; sigma lnMc {np.sqrt(C[0,0])/v[0]:.1e}, sky {np.degrees(np.sqrt(C[8,8])):.2f} deg, tc {np.sqrt(C[10,10]):.2f} s")
def exact(p):
    h=strain(p,t,gen); return sum(data[c]@Cinv(h[c])-.5*(h[c]*~miss)@Cinv(h[c]) for c in range(2))
t0=time.time(); [like.lnl(P(v)) for _ in range(100)]; tr=(time.time()-t0)/100; t0=time.time(); top=exact(P(v)); te=time.time()-t0; print(f"per call: relative {tr*1e3:.2f} ms, exact {te*1e3:.0f} ms")
ok=lambda x: 0.1<x[1]<=1 and abs(x[2])<.95 and abs(x[3])<.95 and abs(x[5])<1 and abs(x[9])<1 and 0<x[7]<np.pi and abs(x[6]-v[6])<np.pi and abs(x[8]-v[8])<np.pi
lp=lambda x: like.lnl(P(x))+3*x[4] if ok(x) else -np.inf
nw=44; X=[]
while len(X)<nw:
    c=v+.3*Lc@rng.standard_normal(11)
    if ok(c): X.append(c)
X=np.array(X); L=np.array([lp(c) for c in X]); ch=[]; ns=a["ns"]
for k in range(ns):
    for i in range(nw):
        i1,i2=rng.choice(nw,2,replace=False); g=1. if k%10==0 else .5*rng.uniform(.3,1); c=X[i]+g*(X[i1]-X[i2])+1e-4*Lc@rng.standard_normal(11); l=lp(c)
        if np.log(rng.uniform())<l-L[i]: X[i],L[i]=c,l
    if k>=ns//2 and k%10==0: ch.append(X.copy())
ch=np.concatenate(ch); ip=rng.choice(len(ch),a["npost"],replace=False)
far=np.array([c for c in v+(Lc@rng.standard_normal((11,a["nfar"]))).T*rng.uniform(1,8,a["nfar"])[:,None] if ok(c)])
ev=lambda Y:(np.array([like.lnl(P(c)) for c in Y]),np.array([exact(P(c)) for c in Y])); rp,ep=ev(ch[ip]); rf,ef=ev(far)
d=rp-ep; w=np.exp(-(d-d.mean())); print(f"posterior: rel-exact mean {d.mean():+.1e}, scatter {d.std():.1e}, reweighting efficiency {w.sum()**2/(w**2).sum()/len(w):.6f}; far: max|rel-exact| {np.abs(rf-ef).max():.2g} down to {top-ef.min():.0f} below the peak")
np.savez(f"res_{a['tag']}.npz",rp=rp,ep=ep,rf=rf,ef=ef,top=top,ch=ch,v=v,C=C,edges=e,t=t,miss=miss,data=data if N<3e5 else 0,s=s if N<3e5 else 0,tr=tr,te=te,setup=like.setup,N=N,snr=SNR,post=ch[ip],**{"a_"+k:x for k,x in a.items()})
