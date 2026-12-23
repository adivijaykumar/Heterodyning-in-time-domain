"""Face-on move against direct integration: Gaussian likelihood in the 4 amplitudes, prior D^3. Amplitude-space random walk with and without the move"""
import sys,numpy as np; from multiprocessing import get_context
from face import face
def amp(lnd,ci,ph,psi): a=np.exp(-lnd-2j*ph)*np.array([(1+ci)**2*np.exp(-2j*psi),(1-ci)**2*np.exp(2j*psi)]); return np.array([a[0].real,a[0].imag,a[1].real,a[1].imag])
def inv(a): A,B=a[0]+1j*a[1],a[2]+1j*a[3]; r=np.sqrt(abs(A)/abs(B)); ci=(r-1)/(r+1); fa,fb=np.angle(A),np.angle(B); return 2*np.log1p(ci)-np.log(abs(A)),ci,-(fa+fb)/4,(fb-fa)/4
T=amp(0.,.85,.4,.9); SG=.16; RNG=2.                             # signal-to-noise about 20, |ln D| < 2
def run(a):
    seed,use=a; rng=np.random.default_rng(seed); a=T.copy(); o=[]
    L=lambda a: -.5*np.sum((a-T)**2)/SG**2
    for j in range(300000):
        b=a+SG*rng.choice([1.,.3])*rng.standard_normal(4); v,w=inv(a),inv(b)
        if abs(w[0])<RNG and np.log(rng.uniform())<L(b)-L(a)+7*(w[0]-v[0])-3*np.log((1-w[1]**2)/(1-v[1]**2)): a=b
        if use and j%4==0:
            v=inv(a); w=face(rng,*v)
            if abs(w[0])<RNG and np.log(rng.uniform())<L(amp(*w))-L(a)+3*(w[0]-v[0]): a=amp(*w)
        o.append(inv(a)[:2])
    return np.array(o)
if __name__=="__main__":
    # integral over (ln D, c, s, d); the likelihood factorizes in s and d
    c=np.linspace(-1,1,2002)[1:-1]; l=np.linspace(-RNG,RNG,1600); C,Ld=np.meshgrid(c,l,indexing="ij"); f=np.arange(256)*2*np.pi/256; A0,B0=T[0]+1j*T[1],T[2]+1j*T[3]
    from scipy.special import ive
    g=lambda r,m: -.5*(r-m)**2/SG**2+np.log(ive(0,r*m/SG**2)); W=3*Ld+g(np.exp(-Ld)*(1+C)**2,abs(A0))+g(np.exp(-Ld)*(1-C)**2,abs(B0)); W=np.exp(W-W.max()); pc=W.sum(1)/W.sum(); pl=W.sum(0)/W.sum(); q=[.05,.25,.5,.75,.95]
    ex=np.r_[np.interp(q,np.cumsum(pc),c),np.interp(q,np.cumsum(pl),l)]; print("integral      cos i",np.round(ex[:5],3),"ln D",np.round(ex[5:],3))
    with get_context("fork").Pool(8) as p: R=p.map(run,[(i,u) for u in (0,1) for i in range(4)],chunksize=1)
    for u in (0,1):
        Q=np.array([np.r_[np.quantile(r[:,0+1],q),np.quantile(r[:,0],q)] for r in R[4*u:4*u+4]]); st=[]
        for r in R[4*u:4*u+4]: i=np.flatnonzero(np.r_[True,np.diff(r[:,1])!=0,True]); st.append(np.diff(i).max())
        print("with move   " if u else "without move","cos i",np.round(Q.mean(0)[:5],3),"ln D",np.round(Q.mean(0)[5:],3),"| spread of 4 chains",np.round(Q.std(0,ddof=1).max(),3),"| longest stall",st)
