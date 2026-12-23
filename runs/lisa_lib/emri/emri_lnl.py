"""EMRI, 1 yr, dt = 20 s: relative (one ratio per voice) vs exact ln L. emri_lnl.py setup | bins NB"""
import sys,time,pickle,numpy as np
from emrimodel import *
from scipy import fft as sfft
from scipy.interpolate import BSpline,make_interp_spline
from lisanoise import psd_A
from cepstral_x import x_and_y_from_psd_cepstrum
import os; DOP=int(os.environ.get('DOP','1')); from lisaresp import orbits,geometry,YR
dt=20.; N=int(1.0*365.25*DAY/dt); t=np.arange(N)*dt; T=t[-1]+dt; SNR=50.
def noise(): 
    Lg=2*sfft.next_fast_len(int(120*DAY/dt),real=True); P=psd_A(np.arange(Lg//2+1)/(Lg*dt),1); return x_and_y_from_psd_cepstrum(P,1/dt,Lg//5)[0]
KEEP=12000                                         # samples of whitening-filter memory kept (2.8 d)
def whiten_fft(x,n): return np.conj(sfft.fft(x[:KEEP],n))/np.sqrt(x[0])   # anticausal filter L_x^T / sqrt(x0)
def fine_nodes(): return np.unique(np.concatenate([np.linspace(0,T-dt,2500),T-dt-np.geomspace(dt,20*DAY,500)]))
def exact_strain(v,V):
    """each voice: slow amplitude from 3000 nodes, times its own phase on the full grid"""
    tn=fine_nodes(); S,_=traj(v,T); f=(S[2](tn),S[3](tn)); z=z_voices(v,tn,V,f,T); u=np.exp(-1j*S[2](t)); w=np.exp(-1j*S[3](t)); o=np.zeros((2,N))
    for i,(m,n) in enumerate(V):
        c=CubicSpline(tn,z[:,i],axis=1)(t); e=u**m*(w**n if n>=0 else np.conj(w)**(-n)); o+=np.real(c*e)
    return o
def inner(W1,a,b):
    n=sfft.next_fast_len(N+KEEP); return sum((sfft.ifft(sfft.fft(p,n)*W1[n])[:N].real)@(sfft.ifft(sfft.fft(q,n)*W1[n])[:N].real) for p,q in zip(a,b))
class WC(dict):
    def __init__(s,x): s.x=x
    def __missing__(s,n): s[n]=whiten_fft(s.x,n); return s[n]
def select(v,nmax=40,frac=.9999):
    """voices ranked by approximate SNR^2"""
    tn=np.linspace(0,T-dt,60); cand=[(m,n) for m in range(1,6) for n in range(-3,9)]+[(0,n) for n in range(1,6)]; S,_=traj(v,T); z=z_voices(v,tn,cand,(S[2](tn),S[3](tn)),T)
    f=np.array([np.abs(m*S[2](tn,1)+n*S[3](tn,1))/2/np.pi for m,n in cand]); r=np.sum(np.abs(z)**2,0)/psd_A(f,1); r=np.trapezoid(r,tn,axis=1); o=np.argsort(-r); c=np.cumsum(r[o])/r.sum(); k=min(nmax,np.searchsorted(c,frac)+1); return [cand[i] for i in o[:k]],c[k-1]
class Summary:
    """voices on common bins. basis functions B_b(t) exp(-i Phi_V0(t)); only neighbouring bins couple (noise memory << bin)"""
    def __init__(s,v0,V,e,x,data):
        s.V=V; s.e=e; s.te=t[e]; S,_=traj(v0,T)
        k=geometry(dict(lam=v0[10],sinb=v0[11],psi=v0[9]))[0]; dop=lambda t: np.minimum(t-k@orbits(t+.3*YR)[1],T+1500) if DOP else t   # fiducial phases at the fiducial's arrival time
        s.fid=(S[2](dop(s.te)),S[3](dop(s.te))); tc=dop(t); u=np.exp(-1j*S[2](tc)); w=np.exp(-1j*S[3](tc))
        sp=make_interp_spline(e.astype(float),np.eye(len(e)),k=3); s.co=sp.c; kn=sp.t; nb=len(e); nv=len(V); wc=WC(x); t0=time.time()
        P=np.zeros((4,nb,nv,nv),complex); Q=np.zeros_like(P); s.A=np.zeros((2,nb,nv),complex); buf={}
        n=sfft.next_fast_len(N+KEEP); dw=[sfft.ifft(sfft.fft(d,n)*wc[n])[:N].real for d in data]
        for b in range(nb):
            i0=max(0,int(np.ceil(kn[b]))-KEEP); i1=min(N,int(kn[b+4])+1); g=np.arange(max(0,int(np.ceil(kn[b]))),i1); B=np.nan_to_num(BSpline.basis_element(kn[b:b+5],extrapolate=False)(np.minimum(g,kn[b+4]-1e-9)))
            n=sfft.next_fast_len(i1-i0+KEEP); X=np.zeros((nv,i1-i0),complex)
            for i,(m,q) in enumerate(V): X[i,g[0]-i0:]=B*u[g]**m*(w[g]**q if q>=0 else np.conj(w[g])**(-q))
            Y=sfft.ifft(sfft.fft(X,n,axis=1,workers=1)*wc[n],axis=1,workers=1)[:,:i1-i0]; buf[b]=(i0,i1,Y)
            for c in range(2): s.A[c,b]=Y@dw[c][i0:i1]
            for k in range(4):
                if b-k in buf:
                    j0,j1,Z=buf[b-k]; a,z=max(i0,j0),min(i1,j1)
                    if z>a: L=Z[:,a-j0:z-j0]; R=Y[:,a-i0:z-i0]; P[k,b-k]=L@R.T; Q[k,b-k]=L.conj()@R.T
            buf.pop(b-3,None)
        s.P,s.Q=P,Q; s.setup=time.time()-t0; s.diag=np.einsum('bii->bi',Q[0]).real; s.off=[np.abs(Q[k]) for k in range(4)]
    def lnl(s,v,cross=True):
        z=z_voices(v,s.te,s.V,s.fid,T); r=0
        for c in range(2):
            y=(s.co@z[c].T); r+=np.sum(s.A[c]*y).real                         # B-spline coefficients (bin, voice)
            for k in range(4):
                l,m=y[:len(y)-k],y[k:]; f=1. if k==0 else 2.
                if cross: qq=np.einsum('bi,bij,bj->',l.conj(),s.Q[k,:len(l)],m,optimize=True)+np.einsum('bi,bij,bj->',l,s.P[k,:len(l)],m,optimize=True)
                else: qq=np.sum(l.conj()*np.einsum('bii->bi',s.Q[k,:len(l)])*m)
                r-=.5*f*.5*qq.real
        return r
if __name__=="__main__":
    x=noise(); wc=WC(x); V0=np.array([np.log(1e6),np.log(20.),0.,9.,.4,1.,2.,0.,.5,.7,1.1,.4])
    if sys.argv[1]=="setup":
        lo,hi=7.5,13.                                                          # plunge 3 d after the end of the data
        for _ in range(25):
            p=(lo+hi)/2; r=TR(1e6,20.,0.,p,.4,1.,T=4.,dt=10.); lo,hi=(p,hi) if r[0][-1]<T+3*DAY else (lo,p)
        V0[3]=(lo+hi)/2; V,fr=select(V0); s=exact_strain(V0,V); q=np.sqrt(inner(wc,s,s)); V0[7]+=np.log(q/SNR); s*=SNR/q
        S,_=traj(V0,T); print(f"p0 {V0[3]:.4f} -> p, e at the end {S[0](t[-1]):.3f}, {S[1](t[-1]):.3f}; phases {S[2](t[-1]):.0f}, {S[3](t[-1]):.0f} rad; {len(V)} voices hold {fr:.5f} of SNR^2: {V[:12]}")
        te=np.linspace(0,T-dt,400); F=(S[2](te),S[3](te)); nm=np.array([1e-7,1e-6,1e-6,1e-6,1e-6,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4])
        f=np.array([np.abs(m*S[2](te,1)+n*S[3](te,1))/2/np.pi for m,n in V]); sg=np.sqrt(psd_A(f,1))
        J=np.array([(z_voices(V0+h*np.eye(12)[i],te,V,F,T)-z_voices(V0-h*np.eye(12)[i],te,V,F,T))/(2*h) if i!=2 else 0j*z_voices(V0,te,V,F,T) for i,h in enumerate(nm)])/sg   # orthogonal voices: <a|b> = sum_V int 2 Re a* b / S / 2
        G=np.trapezoid(np.einsum('icvt,jcvt->ijt',J.conj(),J).real,te,axis=2); C=np.linalg.inv(G+np.diag(1/np.array([1,1,1e-12,3,.3,3,3,1,.6,1,2,.6])**2)); print("1-sigma:",{n:float("%.2g"%a) for n,a in zip(NAMES,np.sqrt(np.diag(C)))})
        rng=np.random.default_rng(1); L=np.linalg.cholesky((C+C.T)/2); Y=np.array([V0]+[V0+k*L@rng.standard_normal(12) for k in [1]*8+[3]*4+[6]*3]); Y[:,2]=0.; Lg=2*sfft.next_fast_len(N,real=True); nz=[np.fft.irfft(np.sqrt(.5/dt*psd_A(np.arange(Lg//2+1)/(Lg*dt),1))*np.fft.rfft(rng.standard_normal(Lg)),n=Lg)[:N] for _ in range(2)]
        pickle.dump(dict(V0=V0,V=V,Y=Y,C=C,data=s+np.array(nz)),open("emri.pkl","wb"))
    if sys.argv[1]=="exact":
        d=pickle.load(open("emri.pkl","rb")); k,n=int(sys.argv[2]),int(sys.argv[3]); out=[]
        for y in d["Y"][k::n]: h=exact_strain(y,d["V"]); out.append(inner(wc,d["data"],h)-.5*inner(wc,h,h))
        np.save(f"ex_{k}.npy",out)
    if sys.argv[1]=="bins":
        d=pickle.load(open("emri.pkl","rb")); nb=int(sys.argv[2]); nend=nb//3; tb=np.concatenate([np.linspace(0,.93,nb-nend,endpoint=False),1-np.geomspace(.07,1e-3,nend)[:],[1.]]); e=np.unique((tb*(N-1)).astype(int)); s=Summary(d["V0"],d["V"],e,x,d["data"])
        r=np.array([s.lnl(y) for y in d["Y"]]); r0=np.array([s.lnl(y,False) for y in d["Y"]]); t0=time.time(); [s.lnl(y) for y in d["Y"][:8]]; tc=(time.time()-t0)/8; t0=time.time(); [traj(y,T) for y in d["Y"][:8]]; tt=(time.time()-t0)/8
        np.savez(f"rel{'d' if DOP else ''}_{nb}.npz",r=r,r0=r0,tc=tc,tt=tt,setup=s.setup,n=len(e),off=np.array([o.max(0) for o in s.off]),diag=s.diag); print(f"bins {len(e)}: set-up {s.setup:.0f} s, per call {tc*1e3:.1f} ms (trajectory {tt*1e3:.1f} ms)",flush=True)
