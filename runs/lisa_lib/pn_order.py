"""r^T C^-1 r + ln det for noise offsets of 0.5 to 8 sigma: exact, and expanded in 1/S (order 1, 2) or in ln S (order 1, 2). Channel A, noise residual of the fit."""
from pn_build import *
g=Grid(N); q=pickle.load(open("pn_data.pkl","rb")); m=pickle.load(open("poc.pkl","rb"))["m"]; o=~m; no=o.sum(); P=q["P"][0]; r=q["r0"][0]; lam=.5/dt*P; L=np.linalg.cholesky(np.linalg.inv(.5*no*(g.B*g.w[:,None]).T@g.B)); G=g.solver(P,m); u=G.approx(r); q0=r@u; Tt=lambda s,v: T(g,G,lam,s,v,o); out=[]
i0=int(sys.argv[1]); rng=np.random.default_rng(i0)
for sc in (.5,1,2,4,8):
    for _ in range(2):
        z=rng.standard_normal(K); s=g.B@(sc*L@z/np.linalg.norm(z))
        if s.min()<-.9: continue
        ex=r@g.solver(P/(1+s),m).approx(r)-q0; two=lambda s: (lambda x: x@G.approx(x)-u@Tt(s*s,u))(Tt(s,u)); e=-np.log1p(s); a=u@Tt(s,u); b=-(u@Tt(e,u)); out.append((sc,-.5*(a-ex),-.5*(a+two(s)-ex),-.5*(b-ex),-.5*(b+.5*(u@Tt(e*e,u))+two(e)-ex)))
np.save(f"pn_order_{i0}.npy",out); print(np.array2string(np.array(out),precision=4,suppress_small=True))
