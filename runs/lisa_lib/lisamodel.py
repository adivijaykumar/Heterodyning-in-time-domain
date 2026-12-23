"""Full time-domain LISA response (equal-arm rigid constellation, TDI A/E, gen 1.5 or 2) for a (2,2)-mode signal,
written as  s_ch(t) = Re[ z_ch(t) h0(t) ],  h0 = fiducial 22 mode at the constellation centre."""
import os; os.environ["NUMBA_USE_PARALLEL"]="0"
import numpy as np
from Waveform_backends import PhenomxpyBackend
AU=499.00478; YR=31558149.8; TL=2.5e9/299792458.; ECC=2.5e9/(2*np.sqrt(3)*1.495978707e11)
B=PhenomxpyBackend()
def orbits(t):
    """positions [s] of the 3 spacecraft, shape (3 sc, 3 xyz, nt), and guiding centre"""
    a=2*np.pi*t/YR; ca,sa=np.cos(a),np.sin(a); P=[]
    for n in range(3):
        b=2*np.pi*n/3; cb,sb=np.cos(b),np.sin(b)
        P.append([AU*ca+AU*ECC*(sa*ca*sb-(1+sa*sa)*cb), AU*sa+AU*ECC*(sa*ca*cb-(1+ca*ca)*sb), -np.sqrt(3)*AU*ECC*np.cos(a-b)])
    return np.array(P), np.array([AU*ca,AU*sa,0*a])
def geometry(p):
    lam,sb,psi=p["lam"],p["sinb"],p["psi"]; cb=np.sqrt(1-sb*sb)
    k=-np.array([cb*np.cos(lam),cb*np.sin(lam),sb])
    u=np.array([np.sin(lam),-np.cos(lam),0.]); v=np.array([-sb*np.cos(lam),-sb*np.sin(lam),cb])
    c,s=np.cos(psi),np.sin(psi); X=c*u+s*v; Y=-s*u+c*v
    return k,X,Y
def h22(p,t,fmin=2e-5):
    q=dict(p); return B.mode_22(q,t,fmin=fmin,fref=p.get("fref",1e-4),dT=5.,truncate=False)*np.exp(-2j*p.get("phase",0.))   # mode_22 ignores the phase
def mode_at_centre(p,t,T0=0.):
    """22 mode at the guiding centre at LISA time t. p['tc'] = merger time at the guiding centre (LISA frame)"""
    return h22(p,t-p["tc"])
def channels(p,t,h0,gen=1,Tref=0.5*YR,taylor=False):
    """z_ch(t) for ch = A,E at times t [s]; h0 = fiducial centre mode at t. LISA orbit time = t + Tref."""
    k,Xp,Yp=geometry(p); ot=t+Tref
    kc=k@orbits(np.array([p["tc"]+Tref]))[1]             # projection of centre at merger: defines tc in the LISA frame
    ci=np.cos(p["theta_jn"]); a=np.sqrt(5/(64*np.pi)); phi=np.pi/2   # phase is in h22
    Y22=a*(1+ci)**2*np.exp(2j*phi); Y2m2=a*(1-ci)**2*np.exp(-2j*phi)
    # retarded time at SSB of the wavefront = t - k.p(t); measured relative to centre at merger
    nmax=4 if gen==1 else 8
    pos=[orbits(ot-n*TL)[0] for n in range(nmax+1)]      # positions at emission/reception
    tt=np.array([[t-n*TL-(np.tensordot(k,pos[n][s],1)-kc) for n in range(nmax+1)] for s in range(3)])
    H=h22(p,(tt-p["tc"]).ravel()).reshape(tt.shape)/h0   # (sc, delay, nt)
    P0=pos[0]
    y={}
    for s in range(3):
        for r in range(3):
            if s==r: continue
            n=P0[r]-P0[s]; n=n/np.linalg.norm(n,axis=0); kn=np.tensordot(k,n,1)
            Fp=np.tensordot(Xp,n,1)**2-np.tensordot(Yp,n,1)**2; Fc=2*np.tensordot(Xp,n,1)*np.tensordot(Yp,n,1)
            C=(Fp+1j*Fc)*0.5/(1-kn)
            G1=C*Y22; G2=np.conj(C*Y2m2)
            # y at reception time t - m TL
            y[(s,r)]=[ (G1+G2)*(H[s,m+1]-H[r,m]) for m in range(nmax)]
    def X(i,j,l,m0=0):
        g=lambda a,b,m: y[(a,b)][m+m0]
        return (g(j,i,0)+g(i,j,1)+g(l,i,2)+g(i,l,3))-(g(l,i,0)+g(i,l,1)+g(j,i,2)+g(i,j,3))
    def TX(i,j,l): return X(i,j,l) if gen==1 else X(i,j,l)-X(i,j,l,4)
    x,yy,z=TX(0,1,2),TX(1,2,0),TX(2,0,1)
    return np.array([(z-x)/np.sqrt(2),(x-2*yy+z)/np.sqrt(6)])
