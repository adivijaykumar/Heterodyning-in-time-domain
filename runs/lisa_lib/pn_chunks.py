"""ln det of the full covariance minus that of the block-diagonal one (noise correlated across the long gaps), -tr[(P^-1 O)^2]/2, by random probes, at the noise fiducial and at two draws ~2 sigma away"""
from pn_run import *
M=object.__new__(Model); g=Grid(N); q=pickle.load(open("pn_data.pkl","rb")); m=pickle.load(open("poc.pkl","rb"))["m"]; o=~m; no=o.sum(); L=np.linalg.cholesky(np.linalg.inv(.5*no*(g.B*g.w[:,None]).T@g.B)); r=[]
for j in range(3):
    s=g.B@(2*L@np.random.default_rng(50+j).standard_normal(K)) if j else 0*g.f; P=q["P"][0]/(1+s); G=g.solver(P,m); O=lambda v: G.C(v)-T(g,G,.5/dt*P,1.,v,o); rng=np.random.default_rng(0); e=[]
    for i in range(6): z=rng.choice([-1.,1.],N)*o; b=G.approx(O(z)); e.append(-.5*(O(z)@G.approx(O(b)) if 0 else z@G.approx(O(b))))
    r.append(e); print(j,"%.4f +- %.4f"%(np.mean(e),np.std(e)/np.sqrt(len(e))),flush=True)
r=np.array(r); print("change with the noise:",[(round(np.mean(a-r[0]),4),round(np.std(a-r[0])/np.sqrt(len(a)),4)) for a in r[1:]])
