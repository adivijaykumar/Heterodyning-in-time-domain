"""Data for the EMRI figure: voice frequencies up to plunge, ratios of an offset template, time per exact call."""
from emri_lnl import *
d=pickle.load(open("emri.pkl","rb")); V0,V,Y=d["V0"],d["V"],d["Y"]; k=geometry(dict(lam=V0[10],sinb=V0[11],psi=V0[9]))[0]
r=TR(np.exp(V0[0]),np.exp(V0[1]),0.,V0[3],V0[4],1.,T=3.,dt=10.,err=1e-11); tp=r[0][-1]; P,R=CubicSpline(r[0],r[4]),CubicSpline(r[0],r[6])
tau=np.geomspace(T-dt,600,600); fv=[(2,-1),(2,0),(2,2),(2,4),(0,1)]; f=np.array([(m*P(tp-tau,1)+n*R(tp-tau,1))/2/np.pi for m,n in fv]); print("plunge at",tp/DAY,"d, data end",T/DAY,"; max of f at tau [d]:",{v:round(tau[np.argmax(q)]/DAY,3) for v,q in zip(fv,f)})
j=9; y=Y[j]; tt=np.linspace(0,T-dt,3000); tc=tt-k@orbits(tt+.3*YR)[1]; S,_=traj(V0,T); fid=(S[2](tc),S[3](tc)); z,z0=(z_voices(v,tt,V,fid,T)[0] for v in (y,V0)); e=np.exp(-1j*(np.outer([a for a,b in V],fid[0])+np.outer([b for a,b in V],fid[1])))
S1,_=traj(y,T); print("point",j,"voices",V[:6],"dphase at the end",S1[2](T)-S[2](T),S1[3](T)-S[3](T))
t0=time.time(); h=exact_strain(y,V); t1=time.time(); inner(wc:=WC(noise()),h,h); t2=time.time(); inner(wc,h,h); t3=time.time(); print("exact: waveform",t1-t0,"inner product",t3-t2)
np.savez("figdata.npz",tau=tau,fv=fv,f=f,tp=tp,T=T,tt=tt,z=z,tot=(z*e).sum(0)*np.conj(e[V.index((2,1))]),V=V,wave=t1-t0,inner=t3-t2,cumsnr=0)
