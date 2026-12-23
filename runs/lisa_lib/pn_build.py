"""Joint fit with free noise.  data | build CH | det CH I NPROC.  Same 8 sources and gaps as poc.pkl; the true noise is not the design noise."""
from poc import *
from noisefit import *
import poc,__main__; __main__.Source=poc.Source
TRUE=[(1.15**2,1.3**2,.6),(.9**2,1.2**2,.6)]      # power relative to the design: OMS, acceleration, confusion; A and E
def T(g,G,lam,spec,v,o):
    a=sfft.irfft(lam*spec,n=g.Lg); r=np.zeros_like(v)
    for i,j,_ in G.ch: r[i:j]=toep(a,j-i,v[i:j])
    return (r.T*o).T
def main():
    d=pickle.load(open("poc.pkl","rb")); m=d["m"]; o=~m; g=Grid(N); no=o.sum(); S=d["S"]; md=sys.argv[1]
    if md=="data":
        rng=np.random.default_rng(77); data=d["hs"].sum(0).copy(); P0=psd_A(g.f,1); r0=[];Pr=[]
        for c in range(2): lam=.5/dt*(np.array(TRUE[c])@parts(g.f)); data[c]+=np.fft.irfft(np.sqrt(lam)*np.fft.rfft(rng.standard_normal(g.Lg)),n=g.Lg)[:N]
        data*=o; hf=sum(s.strain(f) for s,f in zip(S,d["fid"]))
        for c in range(2):                                                    # noise fiducial: maximum likelihood on the residual of the signal fiducials
            r=(data[c]-hf[c])*o; P=P0.copy()
            for it in range(9):
                G=g.solver(P,m); lam=.5/dt*P; u=G.approx(r); gr=np.array([-.5*u@T(g,G,lam,g.B[:,k],u,o)+.5*no*(g.w@g.B[:,k]) for k in range(K)]); F=.5*no*(g.B*g.w[:,None]).T@g.B; dl=np.linalg.solve(F,gr); st=np.sqrt(dl@F@dl); s=g.B@dl; fac=min(1,.6/np.abs(s).max()); P=P/(1+fac*s); print(f"channel {c} step {it}: {st:.2f} sigma, max|s| {np.abs(s).max():.2f}",flush=True)
                if st<.05: break
            Pr.append(P); r0.append(r)
        pickle.dump(dict(data=data,r0=r0,P=Pr),open("pn_data.pkl","wb"))
    if md=="det":
        c,i,n=map(int,sys.argv[2:5]); P=pickle.load(open("pn_data.pkl","rb"))["P"][c]; L=np.linalg.cholesky(np.linalg.inv(.5*no*(g.B*g.w[:,None]).T@g.B)); X=[];Y=[]
        for j in range(i,84,n):
            u=np.random.default_rng(1000+j).standard_normal(K); dl=1.6*L@u if j else 0*u; s=g.B@dl
            if s.min()<-.75: continue
            Q=P/(1+s); X.append(dl); Y.append(g.lndet(Q,g.solver(Q,m))-no*np.sum(g.w*np.log(.5/dt*Q)))
        np.savez(f"pn_det_{c}_{i}.npz",X=X,Y=Y)
    if md=="build":
        c=int(sys.argv[2]); q=pickle.load(open("pn_data.pkl","rb")); P=q["P"][c]; r=q["r0"][c]; G=g.solver(P,m); lam=.5/dt*P; t0=time.time(); iu=np.triu_indices(K)
        u=G.approx(r); ue=G.solve(r); tk=np.array([T(g,G,lam,g.B[:,k],u,o) for k in range(K)]); yk=np.array([G.approx(a) for a in tk]); q1=tk@u; X2=[]; q2=np.zeros((K,K))
        for a,b in zip(*iu): x=.5*(T(g,G,lam,g.B[:,a],yk[b],o)+T(g,G,lam,g.B[:,b],yk[a],o))-T(g,G,lam,g.B[:,a]*g.B[:,b],u,o); X2.append(x); q2[a,b]=q2[b,a]=u@x
        X=np.concatenate([tk,X2]).T; print(f"noise vector: {time.time()-t0:.0f} s; r C^-1 r / n_obs {r@ue/no:.4f}, chunkwise minus exact {r@u-r@ue:.3f}",flush=True); t0=time.time(); cols=[];co=[];meta=[]
        for s,f in zip(S,d["fid"]):
            e=s.edges(f); h=s.h0(f,t[:e[-1]+1]); b,cc=get_spline_basis(e,e[-1]+1,3); V=sp.hstack([b.multiply(h.real[:,None]),b.multiply(-h.imag[:,None])]).tocsc(); V.resize((N,V.shape[1])); cols.append(V); co+=[cc,cc]; meta.append((e,h[e]))
        V=sp.hstack(cols).tocsr(); n=V.shape[1]; B=np.zeros((K+1,n,n)); A2=np.zeros((n,X.shape[1]))
        from concurrent.futures import ThreadPoolExecutor
        def one(ch):
            a,b,gg=ch; Vc=V[a:b].tocsc(); k=np.flatnonzero(np.diff(Vc.indptr)); Vc=Vc[:,k]; nf=sfft.next_fast_len(b-a+43200,real=True); f=np.arange(nf//2+1)/(nf*dt); ph=basis(f); w=np.r_[1.,2*np.ones(nf//2-1),1.][:len(f)]/nf*np.exp(np.interp(f,g.f,np.log(lam)))
            F=np.empty((len(k),len(f)),np.complex64)   # single precision is enough: only multiplies small signal offsets
            M=np.empty((K+1,len(k),len(k))); a2=np.empty((len(k),X.shape[1]))
            def part(i): U=gg.C_inv_times(Vc[:,i:i+32].toarray()); M[0][:,i:i+32]=Vc.T@U; a2[i:i+32]=U.T@X[a:b]; F[i:i+32]=sfft.rfft(U.T,nf)
            with ThreadPoolExecutor(4) as e2: list(e2.map(part,range(0,len(k),32)))
            for j in range(K): z=np.flatnonzero(ph[:,j]); z=slice(z[0],z[-1]+1); H=F[:,z]*np.sqrt(w[z]*ph[z,j]).astype(np.float32); M[j+1]=H.real@H.real.T+H.imag@H.imag.T
            return k,M,a2
        with ThreadPoolExecutor(1) as ex:
            for k,M,a2 in ex.map(one,G.ch): B[np.ix_(range(K+1),k,k)]+=M; A2[k]+=a2; print(f"  {len(k)} columns, {time.time()-t0:.0f} s",flush=True)
        R=sp.block_diag(co).tocsr(); f=lambda M: R.T@(R.T@M.T).T; B=np.array([f((M+M.T)/2) for M in B]); A=R.T@np.column_stack([V.T@ue,A2]); print(f"channel {c}: summary data {n} weights x {K+1}, {time.time()-t0:.0f} s, {B.nbytes/1e6:.0f} MB")
        np.savez(f"pn_sum_{c}.npz",B=B,A=A,q0=r@ue,q1=q1,q2=q2,no=no); pickle.dump(meta,open("pn_meta.pkl","wb"))
if __name__=="__main__": main()
