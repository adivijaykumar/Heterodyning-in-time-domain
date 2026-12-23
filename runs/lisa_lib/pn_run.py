"""Sample 8 sources (64 parameters) and the noise of A and E (2 x 16 spline coefficients of 1/S) from the noise-expanded summary data.
design | sample SEED free|true|design SECONDS | exact I NPROC NUM | chunks"""
import os
from pn_build import *
def detfit(c,hold=0):
    f=[np.load(f"pn_det_{c}_{i}.npz") for i in (0,1)]; X=np.concatenate([a["X"] for a in f]); Y=np.concatenate([a["Y"] for a in f]); ph=lambda X: np.column_stack([np.ones(len(X)),X,X*X,X[:,1:]*X[:,:-1]])
    n=len(X)-hold; cf=np.linalg.lstsq(ph(X[:n]),Y[:n],rcond=None)[0]
    if hold: return Y[n:]-ph(X[n:])@cf,np.ptp(Y)
    M=np.diag(cf[1+K:1+2*K])+.5*(np.diag(cf[1+2*K:],1)+np.diag(cf[1+2*K:],-1)); return cf[0],cf[1:1+K],M
class Model:
    def __init__(s):
        s.d=pickle.load(open("poc.pkl","rb")); s.q=pickle.load(open("pn_data.pkl","rb")); s.S=s.d["S"]; s.sl=s.d["sl"]; s.meta=pickle.load(open("pn_meta.pkl","rb")); s.m=s.d["m"]; s.fid=s.d["fid"]
        for a,f in zip(s.S,s.fid):
            if a.kind=="MBHB" and a.v[6]!=0: a.v[6]=f[6]=0.   # poc.pkl from before the phase was added to lisamodel.h22: its data have phase 0
        s.g=g=Grid(N); s.sd=[np.load(f"pn_sum_{c}.npz") for c in range(2)]
        s.B=[a["B"] for a in s.sd]; s.B32=[b[1:].reshape(K,-1).astype(np.float32) for b in s.B]; s.A=[a["A"] for a in s.sd]; s.no=float(s.sd[0]["no"]); s.q0=[float(a["q0"]) for a in s.sd]; s.q1=[a["q1"] for a in s.sd]; s.q2=[a["q2"] for a in s.sd]; s.det=[detfit(c) for c in range(2)]
        iu=np.triu_indices(K); s.iu=iu; s.mult=np.where(iu[0]==iu[1],1.,2.); s.wf=[s.w(k,f) for k,f in enumerate(s.fid)]
        u=np.log1p(g.f/F0); ix=np.minimum((u/u[-1]*900).astype(int),899); W_=np.bincount(ix,g.w,900); s.fb=np.array([np.bincount(ix,g.w*g.B[:,k],900) for k in range(K)]).T/np.maximum(W_,1e-300)[:,None]; s.wb=W_; s.lam0=[float(np.sum(g.w*np.log(.5/dt*P))) for P in s.q["P"]]
        s.F=.5*s.no*(g.B*g.w[:,None]).T@g.B; s.Ln=np.linalg.cholesky(np.linalg.inv(s.F))
    def w(s,k,v): return W(s.S[k].z(v,t[s.meta[k][0]],s.meta[k][1]))
    def dw(s,k,v): return s.w(k,v)-s.wf[k]
    def lndet(s,c,dl):
        g=1+s.fb@dl
        if g.min()<=.05: return np.inf
        a,b,M=s.det[c]; return s.no*(s.lam0[c]-s.wb@np.log(g))+a+b@dl+dl@M@dl
    def at(s,c,dl):
        return s.B[c][0]+(dl.astype(np.float32)@s.B32[c]).reshape(s.B[c][0].shape), s.A[c][:,0]+s.A[c][:,1:K+1]@dl+s.A[c][:,K+1:]@(s.mult*dl[s.iu[0]]*dl[s.iu[1]])
    def noise_quad(s,c,x):
        """r^T C^-1 r as a function of dl, for signal offset x: constant, linear, quadratic coefficients"""
        A=s.A[c]; M=np.zeros((K,K)); M[s.iu]=x@A[:,K+1:]; M=(M+M.T)/2+0*M; M[np.diag_indices(K)]=(x@A[:,K+1:])[s.iu[0]==s.iu[1]]
        off=s.iu[0]!=s.iu[1]; M[s.iu[0][off],s.iu[1][off]]=M[s.iu[1][off],s.iu[0][off]]=(x@A[:,K+1:])[off]
        Bx=np.r_[x@(s.B[c][0]@x),s.B32[c]@np.outer(x,x).astype(np.float32).ravel()]; return s.q0[c]-2*x@A[:,0]+Bx[0], s.q1[c]-2*x@A[:,1:K+1]+Bx[1:], s.q2[c]-2*M
    def lnl(s,x,dl): return sum(-.5*(q0+q1@dl[c]+dl[c]@q2@dl[c])-.5*s.lndet(c,dl[c]) for c in range(2) for q0,q1,q2 in [s.noise_quad(c,x[c])])
    def to_dl(s,c,S): g=s.g; W=np.sqrt(g.w*np.minimum(1,1e-2/np.maximum(g.f,1e-3))); return np.linalg.lstsq(g.B*W[:,None],s.q["P"][c]/S*W,rcond=None)[0]-1
    def exact(s,vs,dl,tol=1e-9):
        h=sum(a.strain(v) for a,v in zip(s.S,vs)); o=0
        for c in range(2): P=s.q["P"][c]/(1+s.g.B@dl[c]); G=s.g.solver(P,s.m); r=(s.q["data"][c]-h[c])*~s.m; o+=-.5*r@G.solve(r,tol=tol)-.5*s.g.lndet(P,G)
        return o
lpr=lambda s,v: 3*v[4] if s.kind=="MBHB" else 3*v[1]
EXT4=["lnd","ci","phase","psi"]
def amp(lnd,ci,ph,psi): a=np.exp(-lnd-2j*ph)*np.array([(1+ci)**2*np.exp(-2j*psi),(1-ci)**2*np.exp(2j*psi)]); return np.array([a[0].real,a[0].imag,a[1].real,a[1].imag])
class Surrogate:
    """One source in the coordinates U = (y, a): y = other parameters in units of sigma, a = 4 amplitudes. Weights: exactly linear in a, quadratic in y"""
    def __init__(s,M,k,v,Li,h=1.2):
        while True:                                # shrink the stencil if it leaves the domain, e.g. |sin(latitude)| > 1
            with np.errstate(invalid='ignore'): s.make(M,k,v,Li,h)
            if np.isfinite(s.T).all(): break
            h*=.6
    def make(s,M,k,v,Li,h):
        s.S=M.S[k]; nm=s.S.names; s.v=v.copy(); s.ie=np.array([nm.index(x) for x in EXT4]); s.ii=np.array([i for i in range(len(nm)) if i not in s.ie]); n=s.n=len(s.ii); s.iu=np.triu_indices(n); s.Li=Li; s.Lii=np.linalg.inv(Li); l0=v[s.ie[0]]
        R=np.array([[l0,.3,.2,.3],[l0,-.6,.7,1.1],[l0,.8,1.3,.6],[l0,-.1,2.,2.2]]); s.sc=np.abs(amp(*v[s.ie])).max(); Ai=np.linalg.inv(np.array([amp(*r) for r in R])/s.sc)
        def f(y):
            o=[]
            for r in R: u=v.copy(); u[s.ii]=v[s.ii]+Li@y; u[s.ie]=r; o.append(M.w(k,u))
            return np.tensordot(Ai,np.array(o),1)
        e=np.eye(n)*h; w0=f(0*e[0]); p=[f(a) for a in e]; q=[f(-a) for a in e]; T_=[w0]+[(a-b)/(2*h) for a,b in zip(p,q)]
        for i,j in zip(*s.iu): T_.append((p[i]+q[i]-2*w0)/(2*h*h) if i==j else (f(e[i]+e[j])-p[i]-p[j]+w0)/h**2)
        T_=np.array(T_); s.T=np.concatenate([T_.reshape(-1,*T_.shape[2:]),-M.wf[k][None]]); a=amp(*v[s.ie])/s.sc; s.J=np.concatenate([np.einsum('jicw,i->jcw',T_[1:n+1],a),T_[0]]); s.U0=np.r_[np.zeros(n),a]
    def cov(s,B,mu=0.): F=sum(s.J[:,c]@B[c]@s.J[:,c].T for c in range(2)); F[np.diag_indices(s.n)]+=1e-3; F[np.diag_indices(len(F))]*=1+mu; C=np.linalg.inv(F); return (C+C.T)/2
    def feat(s,U): y=U[:s.n]; return np.concatenate([np.outer(np.concatenate([[1.],y,y[s.iu[0]]*y[s.iu[1]]]),U[s.n:]).ravel(),[1.]])
    def tov(s,U):
        v=s.v.copy(); v[s.ii]=s.v[s.ii]+s.Li@U[:s.n]; a=U[s.n:]*s.sc; A,B=a[0]+1j*a[1],a[2]+1j*a[3]; r=np.sqrt(abs(A)/abs(B)); ci=(r-1)/(r+1); fa,fb=np.angle(A),np.angle(B); v[s.ie]=[2*np.log1p(ci)-np.log(abs(A)),ci,-(fa+fb)/4,(fb-fa)/4]; return v
    def toU(s,v): return np.r_[s.Lii@(v[s.ii]-s.v[s.ii]),amp(*v[s.ie])/s.sc]
    def lp(s,v):
        """log prior density in U: flat in the parameters x distance^3, over the Jacobian of the amplitudes"""
        i=s.ie; u=v.copy()
        u[i[3]]=1.                             # any polarization angle: the amplitudes wrap around
        return 7*v[i[0]]-3*np.log(1-v[i[1]]**2) if s.S.ok(u) else -np.inf
def main():
    md=sys.argv[1]; M=Model(); S=M.S; ns=len(S)
    if md=="design":                                 # noise fixed at the (wrong) design level: summary data of poc.pkl, new data term
        P=psd_A(M.g.f,1); G=M.g.solver(P,M.m); cols=[];co=[]
        for s,f in zip(S,M.fid): e=s.edges(f); h=s.h0(f,t[:e[-1]+1]); b,cc=get_spline_basis(e,e[-1]+1,3); V=sp.hstack([b.multiply(h.real[:,None]),b.multiply(-h.imag[:,None])]).tocsc(); V.resize((N,V.shape[1])); cols.append(V); co+=[cc,cc]
        V=sp.hstack(cols).tocsr(); R=sp.block_diag(co).tocsr(); np.savez("pn_design.npz",a=[R.T@(V.T@G.solve(r)) for r in M.q["r0"]]); return
    if md=="exact":
        i,n,num=map(int,sys.argv[2:5]); C=[pickle.load(open(f"pn_free_{q}.pkl","rb")) for q in (1,2,3,4)]; out=[]
        for j in range(i,num,n):
            c=C[j%4]; q=np.random.default_rng(j).integers(len(c["dl"])); vs=[np.array(a[q]) for a in c["v"]]; dl=[np.array(a) for a in c["dl"][q]]; x=np.concatenate([M.dw(k,v) for k,v in enumerate(vs)],1); out.append((M.lnl(x,dl),M.exact(vs,dl)))
        np.save(f"pn_ex_{i}.npy",out); print(np.round(np.diff(out,axis=1)[:,0],3)); return
    if md=="sample":
        seed,mode,sec=int(sys.argv[2]),sys.argv[3],float(sys.argv[4]); rng=np.random.default_rng(seed); dl=[np.zeros(K),np.zeros(K)]
        if mode=="true": dl=[M.to_dl(c,np.array(TRUE[c])@parts(M.g.f)) for c in range(2)]
        if mode=="design": de=np.load("pn_design.npz")["a"]; BA=[(M.d["B"],de[c]) for c in range(2)]
        else: BA=[M.at(c,dl[c]) for c in range(2)]
        v=[f.copy() for f in M.fid]; x=np.concatenate([M.dw(k,a) for k,a in enumerate(v)],1); Sg=[]; Ls=[]; Us=[]; Lin=[None]*ns
        for k,s in enumerate(S):
            q=M.sl[k]; J=np.array([(M.w(k,v[k]+a)-M.w(k,v[k]-a))/(2*h) for a,h in zip(np.diag(s.steps),s.steps)]); C=np.linalg.inv(sum(J[:,c]@BA[c][0][q,q]@J[:,c].T for c in range(2))+np.diag(1/s.prior**2)); ii=[i for i,n in enumerate(s.names) if n not in EXT4]; Lin[k]=np.linalg.cholesky((C[np.ix_(ii,ii)]+C[np.ix_(ii,ii)].T)/2)
        NIT=12; last=np.full(ns,np.inf)
        for it in range(NIT):                        # damped Gauss-Newton to the peak, all sources in turn
            done=last.max()<.3 or it==NIT-1
            for k,s in enumerate(S):
                q=M.sl[k]; Bk=[BA[c][0][q,q] for c in range(2)]; g=Surrogate(M,k,v[k],Lin[k]); C=g.cov(Bk)
                if done: Sg.append(g); Ls.append(np.linalg.cholesky(C)); Us.append(g.U0); continue
                r=[BA[c][1][q]-BA[c][0][q]@x[c] for c in range(2)]; gr=sum(g.J[:,c]@r[c] for c in range(2)); st=C@gr
                for mu in (0,1e-4,1e-3,1e-2,.1,1.,10.,100.,1e3):
                    u=g.tov(g.U0+g.cov(Bk,mu)@gr)
                    if np.isfinite(g.lp(u)):
                        e=M.dw(k,u)-x[:,q]; gain=sum(e[c]@r[c]-.5*e[c]@Bk[c]@e[c] for c in range(2))
                        if gain>0: v[k]=u; x[:,q]+=e; break
                last[k]=np.sqrt(st@np.linalg.solve(C,st)); C=C[:g.n,:g.n]; Lin[k]=np.linalg.cholesky(Lin[k]@C@Lin[k].T)
            if os.environ.get("DBG"): print(it,"steps [sigma]",np.round(last,2),"ln L %.2f"%M.lnl(x,dl),flush=True)
            if done: break
        for k,s in enumerate(S):                     # overdispersed start
            q=M.sl[k]; f=1.5
            while True:
                U=Us[k]+f*Ls[k]@rng.standard_normal(len(Us[k])); c=Sg[k].tov(U); f*=.97
                if not np.isfinite(Sg[k].lp(c)): continue
                e=M.dw(k,c)-x[:,q]; r=[BA[i][1][q]-BA[i][0][q]@x[i] for i in range(2)]
                if sum(e[i]@r[i]-.5*e[i]@BA[i][0][q,q]@e[i] for i in range(2))>-25: break
            v[k]=c; Us[k]=U; x[:,q]+=e
        acc=np.zeros(ns); ac2=np.zeros(ns); tot=0; ch=[[] for _ in S]; nd=[]; hist=[[] for _ in S]; T0=time.time(); sc=np.full(ns,.5); nx=0; pr=lambda k: sum(np.einsum('fi,ij->fj',Sg[k].T[:,c],BA[c][0][M.sl[k],M.sl[k]])@Sg[k].T[:,c].T for c in range(2)); PR=[pr(k) for k in range(ns)]
        while time.time()-T0<sec:
            if mode=="free" and tot%3==1: PR=[pr(k) for k in range(ns)]
            r=[BA[c][1]-BA[c][0]@x[c] for c in range(2)]
            for k,s in enumerate(S):
                q=M.sl[k]; Bk=[BA[c][0][q,q] for c in range(2)]; b=[r[c][q]+Bk[c]@x[c,q] for c in range(2)]; ll=lambda w: sum(b[c]@w[c]-.5*w[c]@Bk[c]@w[c] for c in range(2)); g=Sg[k]; bf=sum(g.T[:,c]@b[c] for c in range(2)); Mf=PR[k]
                if 1:                                      # exact weights at each step; adaptive proposal plus differences of earlier samples
                    Bx=[Bk[c]@x[c,q] for c in range(2)]; l=ll(x[:,q])+g.lp(v[k]); n=len(Us[k]); w0=x[:,q].copy(); H=hist[k]
                    ns_=30 if s.kind=="MBHB" else 3
                    for j in range(ns_):
                        de=len(H)>400 and rng.uniform()<.5
                        if de: h1,h2=rng.integers(len(H)//3,len(H),2); st=(H[h1]-H[h2])*(1. if rng.uniform()<.15 else 2.4/np.sqrt(2*n)*rng.uniform(.2,1.2))
                        else: st=sc[k]*Ls[k]@rng.standard_normal(n)*(2.4/np.sqrt(n))
                        U=Us[k]+st; vn=g.tov(U); p=g.lp(vn); a=-np.inf
                        if np.isfinite(p): wn=M.dw(k,vn); a=ll(wn)+p
                        ok=np.log(rng.uniform())<a-l; nx+=1
                        if ok: l=a; Us[k]=U; v[k]=vn; x[:,q]=wn; acc[k]+=1/ns_
                        if time.time()-T0<.3*sec and not de: sc[k]*=np.exp((ok-.25)/np.sqrt(10+tot))
                        H.append(Us[k])
                    for c in range(2): r[c]-=BA[c][0][:,q]@(x[c,q]-w0[c])
                    if s.kind=="MBHB": continue
                    b=[r[c][q]+Bk[c]@x[c,q] for c in range(2)]
                def sl_(U): p=g.lp(g.tov(U)); f=g.feat(U); return p+bf@f-.5*f@Mf@f if np.isfinite(p) else -np.inf
                y=y0=Us[k]; l0=l=sl_(y); n=len(y); Z=rng.standard_normal((50,n))@Ls[k].T*(2.2/np.sqrt(n)); Uu=np.log(rng.uniform(size=50)); Z*=rng.choice([1.,.3],size=(50,1),p=[.8,.2])
                for z,uu in zip(Z,Uu):
                    a=sl_(y+z)
                    if uu<a-l: y=y+z; l=a
                vn=g.tov(y); wn=M.dw(k,vn); lo=ll(x[:,q])+g.lp(v[k]); ln=ll(wn)+g.lp(vn)
                if np.log(rng.uniform())<(ln-l)-(lo-l0):
                    for c in range(2): r[c]-=BA[c][0][:,q]@(wn[c]-x[c,q])
                    v[k]=vn; Us[k]=y; x[:,q]=wn; ac2[k]+=1
                hist[k].append(Us[k])
            if mode=="free" and tot%3==0:
                for c in range(2):
                    q0,q1,q2=M.noise_quad(c,x[c]); f=lambda a: -.5*(q1@a+a@q2@a)-.5*M.lndet(c,a); l=f(dl[c])
                    for z,uu in zip(rng.standard_normal((150,K))@M.Ln.T*(2.2/np.sqrt(K)),np.log(rng.uniform(size=150))):
                        a=f(dl[c]+z)
                        if uu<a-l: dl[c]=dl[c]+z; l=a
                    BA[c]=M.at(c,dl[c])
            tot+=1
            if time.time()-T0<.3*sec:
                if tot%80==0:
                    for k in range(ns): h=np.array(hist[k][len(hist[k])//2:]); C=np.cov(h.T); Ls[k]=np.linalg.cholesky(C+1e-4*np.diag(np.diag(C))) if len(h)>=80 and acc[k]>.1*tot else Ls[k]
            else:
                for k in range(ns): ch[k].append(v[k].copy())
                nd.append([a.copy() for a in dl])
        pickle.dump(dict(v=[np.array(c) for c in ch],dl=np.array(nd)),open(f"pn_{mode}_{seed}.pkl","wb")); print(f"{mode} {seed}: {tot} sweeps, {1e3*(time.time()-T0)/tot:.0f} ms each; accepted {np.round(acc/tot,2)}, stand-in accepted {np.round(ac2/tot,2)}, scales {np.round(sc,2)}; ln L {M.lnl(x,dl):.2f}")
if __name__=="__main__": main()
