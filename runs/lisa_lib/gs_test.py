import time,sys
from gapsolver import *
from cepstral_x import x_and_y_from_psd_cepstrum
from lisanoise import psd_A
dt=10.; D=30; N=int(D*86400/dt); Lg=2*sfft.next_fast_len(2*N,real=True); S=psd_A(np.arange(Lg//2+1)/(Lg*dt),1); acf=sfft.irfft(.5/dt*S,n=Lg); x,_=x_and_y_from_psd_cepstrum(S,1/dt,N)
rng=np.random.default_rng(int(sys.argv[1])); m=gap_mask(N,dt,rng); t0=time.time(); G=ChunkSolver(x,acf,m); ts=time.time()-t0
R=runs(m); print(f"seed {sys.argv[1]}: N={N}, lost {m.mean():.1%} in {len(R)} gaps, longest {max(b-a for a,b in R)*dt/86400:.2f} d, chunks {[(b-a) for a,b,_ in G.ch]}, set-up {ts:.1f} s")
lam=np.fft.rfft(acf).real; n=np.fft.irfft(np.sqrt(lam)*np.fft.rfft(rng.standard_normal(Lg)),n=Lg)[:N]*~m
t0=time.time(); a=G.approx(n); ta=time.time()-t0; t0=time.time(); u=G.solve(n); tu=time.time()-t0
print(f"  noise vector: chunkwise {ta*1e3:.0f} ms, rel. error {np.linalg.norm(a-u)/np.linalg.norm(u):.1e}; with CG {G.it} iterations {tu:.2f} s, residual {np.linalg.norm(G.C(u)-n)/np.linalg.norm(n):.0e}; n C^-1 n / n_obs = {n@u/(~m).sum():.4f}, chunkwise differs by {n@a-n@u:.2e}")
circ=.5/dt*psd_A(np.arange(N//2+1)/(N*dt),1); G2=ChunkSolver.__new__(ChunkSolver); G2.__dict__.update(G.__dict__); G2.approx=lambda r: sfft.irfft(sfft.rfft(r)/circ,N)*G.o
t0=time.time(); w=G2.solve(n,maxit=400); print(f"  Whittle-preconditioned CG: {G2.it} iterations, {time.time()-t0:.1f} s, difference {np.linalg.norm(w-u)/np.linalg.norm(u):.0e}")
np.savez(f"gapsolver_{sys.argv[1]}.npz",h1=G.hist,h2=G2.hist,m=m)
