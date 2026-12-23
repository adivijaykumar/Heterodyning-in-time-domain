"""Noise side of the joint fit. S(f) = S_ref(f) / g(f), g = sum_k c_k phi_k(f): the inverse spectrum is linear in c (cubic B-splines in
ln(1 + f/f0)). For stationary data without gaps or ends C^-1 is then linear in c; gaps and ends bring higher orders.
With d = c - 1, X = C_ref - C = Toep[lam (s - s^2 + s^3 ...)], s = sum d_k phi_k:  C^-1 = Q + Q X Q + Q X Q X Q + ...,  Q = C_ref^-1."""
import numpy as np,time
from scipy.interpolate import BSpline
from scipy import fft as sfft
from gapsolver import ChunkSolver,runs
from Gating import GatedInverseCovariance
from cepstral_x import x_and_y_from_psd_cepstrum
import lisanoise
from lisanoise import psd_A
BREAKS=np.array([0,2.5,5,8,11,14,18,24,34,50,80,150,280,500.1])*1e-4; K=len(BREAKS)+2; F0=3e-4; dt=10.
def basis(f):
    u=lambda x: np.log1p(np.asarray(x)/F0); kn=np.r_[[0]*3,u(BREAKS),[u(BREAKS[-1])]*3]; return BSpline.design_matrix(u(f),kn,3).toarray()
def parts(f):
    """OMS, acceleration, confusion parts of psd_A"""
    c=299792458.; f=np.maximum(np.abs(f),2e-5); x=2*np.pi*f*lisanoise.TL; s2=np.sin(x)**2
    a=8*s2*(2+np.cos(x))*(15e-12)**2*(1+(2e-3/f)**4)*(2*np.pi*f/c)**2; b=8*s2*2*(3+2*np.cos(x)+np.cos(2*x))*(3e-15)**2*(1+(.4e-3/f)**2)*(1+(f/8e-3)**4)/(2*np.pi*f*c)**2
    return np.array([a,b,psd_A(f)-a-b])
class Grid:
    """frequencies and basis for the cepstrum, N samples of data"""
    def __init__(s,N): s.N=N; s.Lg=2*sfft.next_fast_len(2*N,real=True); s.f=np.arange(s.Lg//2+1)/(s.Lg*dt); s.B=basis(s.f); s.w=np.r_[1.,2*np.ones(s.Lg//2-1),1.]/s.Lg   # w: mean over the full circle
    def solver(s,P,m): x,_=x_and_y_from_psd_cepstrum(P,1/dt,s.N); return ChunkSolver(x,sfft.irfft(.5/dt*P,n=s.Lg),m)
    def lndet(s,P,G):
        """ln det of the block-diagonal (chunk) covariance of the observed samples: strong Szego + gated samples"""
        c=sfft.irfft(np.log(.5/dt*P),n=s.Lg); k=np.arange(1,s.Lg//2); sz=np.sum(k*c[1:s.Lg//2]**2)
        return sum((b-a)*c[0]+sz+(g.log_determinant_change() if isinstance(g,GatedInverseCovariance) else 0.) for a,b,g in G.ch)
def toep(acf_or_spec,n,v,Lg=None):
    """Toeplitz (n x n, from its first column) times the columns of v"""
    nf=sfft.next_fast_len(2*n,real=True); a=acf_or_spec; lam=sfft.rfft(np.concatenate([a[:n],np.zeros(nf-2*n+1),a[1:n][::-1]])).real
    return sfft.irfft(sfft.rfft(v.T,nf)*lam,nf)[...,:n].T
