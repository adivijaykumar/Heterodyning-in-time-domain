"""Joint sampler: each source in its straightened coordinates z (pn_map.py), exact weights at every step; noise coefficients from their
quadratic conditional.   sample SEED free|true|design SECONDS"""
import sys; A_=sys.argv; sys.argv=["x","none"]
from pn_map import *
from pn_run import Model
from face import face
def main(seed,mode,sec):
    M=Model(); maps=pickle.load(open("pn_maps.pkl","rb")); S=M.S; ns=len(S); rng=np.random.default_rng(seed); dl=[np.zeros(K),np.zeros(K)]
    for k,m in enumerate(maps): m.g.S=S[k]
    if mode=="true": dl=[M.to_dl(c,np.array(TRUE[c])@parts(M.g.f)) for c in range(2)]
    if mode=="design": de=np.load("pn_design.npz")["a"]; BA=[(M.d["B"],de[c]) for c in range(2)]
    else: BA=[M.at(c,dl[c]) for c in range(2)]
    def ev(k,z):
        U,J=maps[k].fj(z); v=maps[k].g.tov(U); p=maps[k].g.lp(v); return v,p+J
    z=[];v=[];lpz=np.zeros(ns); x=np.zeros((2,M.sl[-1].stop))
    for k,m in enumerate(maps):                        # overdispersed start: twice the width of the short chains
        while True:
            a=m.Za[rng.integers(len(m.Za))]+.7*np.linalg.cholesky(m.C)@rng.standard_normal(m.n); b,p=ev(k,a)
            if np.isfinite(p): break
        z.append(a); v.append(b); lpz[k]=p; x[:,M.sl[k]]=M.dw(k,b)
    Lz=[np.linalg.cholesky(m.C+1e-3*np.diag(np.diag(m.C))) for m in maps]; H=[[] for _ in S]; ch=[[] for _ in S]; nd=[]; acc=np.zeros((ns,3)); nt=np.ones((ns,3)); nf=np.zeros((ns,2)); sc=np.full(ns,.7); T0=time.time(); tot=0; NS=[30,75]+[6]*6; tb=.2*sec; HK=.45; Ar=[m.Za for m in maps]; Wa=[np.linalg.solve(L,a.T).T for L,a in zip(Lz,Ar)]
    def kde(k,a): e=-.5*np.sum((Wa[k]-np.linalg.solve(Lz[k],a))**2,1)/HK**2; m_=e.max(); return m_+np.log(np.exp(e-m_).sum())
    while time.time()-T0<sec:
        burn=time.time()-T0<tb; r=[BA[c][1]-BA[c][0]@x[c] for c in range(2)]
        for k in range(ns):
            q=M.sl[k]; Bk=[BA[c][0][q,q] for c in range(2)]; w0=x[:,q].copy(); b=[r[c][q]+Bk[c]@w0[c] for c in range(2)]; ll=lambda w: sum(b[c]@w[c]-.5*w[c]@Bk[c]@w[c] for c in range(2)); l=ll(w0)+lpz[k]; n=len(z[k])
            for j in range(NS[k]):
                ty=j%3; co=0.                               # 0: random walk, 1: difference of two archive samples, 2: independent draw from a kernel density of the archive (pn_map.py)
                if ty==0: a=z[k]+sc[k]*rng.choice([1.,.25],p=[.8,.2])*2.4/np.sqrt(n)*Lz[k]@rng.standard_normal(n)
                elif ty==1: h1,h2=rng.integers(len(Ar[k]),size=2); a=z[k]+(Ar[k][h1]-Ar[k][h2])*rng.choice([1.,rng.uniform(.1,1.2)*2.4/np.sqrt(2*n)])
                else: a=Ar[k][rng.integers(len(Ar[k]))]+HK*Lz[k]@rng.standard_normal(n); co=kde(k,z[k])-kde(k,a)
                u,p=ev(k,a); la=-np.inf
                if np.isfinite(p): wn=M.dw(k,u); la=ll(wn)+p
                ok=np.log(rng.uniform())<la-l+co
                if ok: z[k],v[k],lpz[k],l=a,u,p,la; x[:,q]=wn
                if burn:
                    if ty==0: sc[k]*=np.exp((ok-.3)/np.sqrt(10+tot))
                else: acc[k,ty]+=ok; nt[k,ty]+=1
            ie=maps[k].g.ie
            for j in range(4 if k<2 else 3):                # nearly face-on sources: new inclination and one phase at fixed louder amplitude (face.py)
                u=v[k].copy(); u[ie]=face(rng,*u[ie]); nf[k,1]+=1; U=maps[k].g.toU(u); u=maps[k].g.tov(U); p=maps[k].g.lp(u); pr=lambda y: 3*y[ie[0]]
                if not np.isfinite(p): continue
                wn=M.dw(k,u); la=ll(wn)+pr(u)
                if np.log(rng.uniform())<la-(ll(x[:,q])+pr(v[k])): z[k],v[k],lpz[k]=maps[k].zof(U),u,p; l=la-pr(u)+p; x[:,q]=wn; nf[k,0]+=1
            for c in range(2): r[c]-=BA[c][0][:,q]@(x[c,q]-w0[c])
            if burn:
                pass
            else: ch[k].append(v[k].copy())
        if mode=="free":
            for c in range(2):
                q0,q1,q2=M.noise_quad(c,x[c]); f=lambda a: -.5*(q1@a+a@q2@a)-.5*M.lndet(c,a); l=f(dl[c])
                for zz,uu in zip(rng.standard_normal((100,K))@M.Ln.T*(2.2/np.sqrt(K)),np.log(rng.uniform(size=100))):
                    a=f(dl[c]+zz)
                    if uu<a-l: dl[c]=dl[c]+zz; l=a
                BA[c]=M.at(c,dl[c])
        if not burn: nd.append([a.copy() for a in dl])
        tot+=1
    pickle.dump(dict(v=[np.array(c) for c in ch],dl=np.array(nd)),open(f"pn_{mode}_{seed}.pkl","wb")); print(f"{mode} {seed}: {tot} sweeps, {1e3*(time.time()-T0)/tot:.0f} ms each; accepted: random walk {np.round(acc[:,0]/nt[:,0],2)}, difference {np.round(acc[:,1]/nt[:,1],2)}, independent {np.round(acc[:,2]/nt[:,2],2)}, face-on {np.round(nf[:,0]/nf[:,1],2)}; ln L {M.lnl(x,dl):.2f}",flush=True)
if __name__=="__main__": main(int(A_[2]),A_[3],float(A_[4]))
