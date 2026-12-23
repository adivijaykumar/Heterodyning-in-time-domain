import numpy as np,time
from scipy import fft as sfft
from lisamodel import *
from lisanoise import psd_A
from cepstral_x import x_and_y_from_psd_cepstrum,gs_residual,zeros_outside_unit_circle
from GS_product import GohbergSemenculProduct
from Spline_summary_data import compute_spline_summary_data_modes,set_amplitude_floor
from bilby.gw.conversion import component_masses_to_chirp_mass as mc
day=86400.; MT=4.925491e-6
NAMES=["chirp_mass","mass_ratio","chi_1","chi_2","lnd","ci","phase","psi","lam","sinb","tc"]
def pdict(v,fref=1e-4):
    d=dict(zip(NAMES,v)); return dict(d,luminosity_distance=np.exp(d["lnd"]),theta_jn=np.arccos(d["ci"]),fref=fref)
def make_gs(N,dt,gen):
    Lg=sfft.next_fast_len(max(4*N,int(60*day/dt)),real=True); Lg+=Lg%2
    S=psd_A(np.arange(Lg//2+1)/(Lg*dt),gen); acf=sfft.irfft(.5/dt*S,n=Lg)
    x,y=x_and_y_from_psd_cepstrum(S,1/dt,N); print("GS residual %.1e zeros %d"%(gs_residual(acf,x),zeros_outside_unit_circle(x)))
    return GohbergSemenculProduct(x,y),acf
def edges_for(t,Mtot,n_insp,dm=3.,pad=0.):
    """equal steps of the paper's PN phase bound for t<-30M, then dm*M to +60M, then 20M"""
    M=Mtot*MT; a=-t[t<-30*M-pad]; g=np.array([5/8,3/8,1/4,-3/8]); ts=np.where(g>0,a.max(),a.min())
    ph=np.sum(np.sign(g)*(a[:,None]/ts)**g,axis=1)*2*np.pi; 
    q=np.linspace(ph[0],ph[-1],n_insp); i1=np.searchsorted(-ph,-q)
    dt=t[1]-t[0]; m=np.concatenate([np.arange(-30-pad/M,60+pad/M,dm),np.arange(60+pad/M,(t[-1]/M),20)])*M
    i2=np.searchsorted(t,m); e=np.unique(np.concatenate([[0],i1,i2,[len(t)-1]])); return e[e<len(t)]
class Het:
    def __init__(s,t,data,Cinv,fid,edges,gen,deg=3,floor=1e-8):
        s.t=t; s.gen=gen; s.fid=fid; s.e=edges
        t0=time.time()
        h0=set_amplitude_floor(mode_at_centre(fid,t),floor); s.h0e=h0[edges]
        s.D=[];s.S=[];s.dd=0
        for c in range(2):
            Cd=Cinv(data[c]); s.dd+=data[c]@Cd
            if c==0: D,S=compute_spline_summary_data_modes(h0[None],Cd,Cinv,edges,deg)
            else:    D=compute_D(h0,Cd,edges,deg)     # A and E share one PSD here, so S is the same
            s.D.append(D); s.S.append(S)
        s.setup=time.time()-t0
    def w(s,p):
        z=channels(p,s.t[s.e],s.h0e,s.gen); return np.concatenate([z.real,z.imag],axis=1)
    def lnl(s,p):
        w=s.w(p); return sum(s.D[c]@w[c]-.5*w[c]@s.S[c]@w[c] for c in range(2))
def compute_D(h0,Cd,edges,deg):
    from Spline_summary_data import get_spline_basis
    b,co=get_spline_basis(edges,len(h0),deg); return np.concatenate([co.T@(b.T@(Cd*h0.real)),co.T@(b.T@(-Cd*h0.imag))])
def strain(p,t,gen):
    """exact channels on the full grid; denominator with unit modulus where the signal has died out"""
    h0=set_amplitude_floor(mode_at_centre(p,t),1e-12); return np.real(channels(p,t,h0,gen)*h0)
def fisher(like,v,steps):
    J=[]
    for i,h in enumerate(steps):
        a=v.copy();b=v.copy();a[i]+=h;b[i]-=h; J.append((like.w(pdict(a))-like.w(pdict(b)))/(2*h))
    J=np.array(J); return sum(J[:,c]@like.S[c]@J[:,c].T for c in range(2))
