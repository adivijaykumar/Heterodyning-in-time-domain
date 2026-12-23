"""Schwarzschild eccentric EMRI (FastEMRIWaveforms trajectory and amplitudes), full TDI 1.5 A/E response, voice by voice:
s_ch(t) = Re sum_V z_V(t) exp(-i Phi_V0(t)),  V = (m, n),  Phi_V = m Phi_phi + n Phi_r,  Phi_V0: fiducial."""
import numpy as np
from lisaresp import orbits,geometry,TL,YR
from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode import SchwarzEccFlux
from few.amplitude.ampinterp2d import AmpInterpSchwarzEcc
from few.utils.ylm import GetYlms
from scipy.interpolate import CubicSpline
TR=EMRIInspiral(func=SchwarzEccFlux); AMP=AmpInterpSchwarzEcc(); YLM=GetYlms(include_minus_m=False)
NAMES=["lnM","lnmu","a","p0","e0","phi0","r0","lnd","ci","psi","lam","sinb"]; DAY=86400.
EXT=2000.   # s of trajectory beyond the data, for the TDI delays and the Doppler shift
def traj(v,T):
    """Trajectory on its own few nodes, as splines in t (dense enough: geometric towards plunge)"""
    T=T+EXT; t=T*(1-np.concatenate([np.linspace(1,.02,120),np.geomspace(.02,1e-6,60)[1:],[0.]]))
    r=TR(np.exp(v[0]),np.exp(v[1]),v[2],v[3],v[4],1.,T=T/YR*1.0001,new_t=t,upsample=True,fix_t=True)
    k=len(r[0]); return [CubicSpline(r[0],q) for q in (r[1],r[2],r[4]+v[5],r[6]+v[6])],r[0][-1]
def sylm(l,m,th,s=-2):
    from math import factorial as F, comb
    o=sum(comb(l-s,r)*comb(l+s,r+s-m)*(-1)**(l-r-s)*np.cos(th/2)**(2*r+s-m)*np.sin(th/2)**(2*l-2*r-s+m) for r in range(max(0,m-s),l-s+1) if 0<=r+s-m<=l+s)
    return (-1)**(s+m)*np.sqrt(F(l+m)*F(l-m)*(2*l+1)/(4*np.pi*F(l+s)*F(l-s)))*o
def voices_amp(v,p,e,V,lmax=6):
    """H+_V(t), H-_V(t) at the given p, e"""
    th=np.arccos(v[8]); modes=[(l,m,0,n) for m,n in V for l in range(max(2,m),lmax+1)]
    A=AMP(v[2],p,e,np.ones_like(p),specific_modes=modes); g=np.exp(-v[7])
    Hp=np.zeros((len(V),len(p)),complex); Hm=Hp.copy(); ix={x:i for i,x in enumerate(V)}
    for l,m,_,n in modes:
        a=np.asarray(A[(l,m,0,n)]); i=ix[(m,n)]; Hp[i]+=g*a*sylm(l,m,th); Hm[i]+=g*(-1)**l*np.conj(a)*sylm(l,-m,th)
    return Hp,Hm
def z_voices(v,t,V,fid,T,Tref=.3*YR):
    """z of shape (2 channels, voices, nt). fid = (Phi_phi0, Phi_r0) at t"""
    S,_=traj(v,T); d=dict(lam=v[10],sinb=v[11],psi=v[9]); k,Xp,Yp=geometry(d); ot=t+Tref
    pos=orbits(ot)[0]; vel=(orbits(ot+50)[0]-orbits(ot-50)[0])/100
    tt=np.array([[t-n*TL-np.tensordot(k,pos[s]-n*TL*vel[s],1) for n in range(5)] for s in range(3)]); tt=np.clip(tt,-600.,T+1500)
    E1=np.exp(-1j*(S[2](tt)-fid[0])); E2=np.exp(-1j*(S[3](tt)-fid[1])); Hp,Hm=voices_amp(v,S[0](t),S[1](t),V)
    C={}
    for s in range(3):
        for r in range(3):
            if s!=r:
                n=pos[r]-pos[s]; n=n/np.linalg.norm(n,axis=0); kn=np.tensordot(k,n,1); X,Y=np.tensordot(Xp,n,1),np.tensordot(Yp,n,1); C[s,r]=.5*(X*X-Y*Y+2j*X*Y)/(1-kn)
    m=np.array([x[0] for x in V]); q=np.array([x[1] for x in V])
    pw=lambda E,ks: {k:(E**k if k>=0 else np.conj(E)**(-k)) for k in set(ks)}
    P1,P2=pw(E1,m),pw(E2,q); out=np.empty((2,len(V),len(t)),complex)
    for i in range(len(V)):
        E=P1[m[i]]*P2[q[i]]; G={sr:c*Hp[i]+np.conj(c*Hm[i]) for sr,c in C.items()}; y=lambda s,r,n: G[s,r]*(E[s,n+1]-E[r,n])
        X=lambda i,j,l:(y(j,i,0)+y(i,j,1)+y(l,i,2)+y(i,l,3))-(y(l,i,0)+y(i,l,1)+y(j,i,2)+y(i,j,3))
        a,b,c=X(0,1,2),X(1,2,0),X(2,0,1); out[0,i]=(c-a)/np.sqrt(2); out[1,i]=(a-2*b+c)/np.sqrt(6)
    return out
