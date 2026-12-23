"""Checks and sampling with the joint summary data from poc.pkl.  exact K NPROC | sample SEED [joint|alone]"""
from poc import *
import poc, __main__
__main__.Source=poc.Source
d=pickle.load(open("poc.pkl","rb")); S,A,B,meta,sl,Cs,fid,m=(d[k] for k in ("S","A","B","meta","sl","C","fid","m")); L=[np.linalg.cholesky(c) for c in Cs]
wk=lambda k,v: W(S[k].z(v,t[meta[k][0]],meta[k][1]))
def rel(vs): w=np.concatenate([wk(k,v) for k,v in enumerate(vs)],1); return sum(A[c]@w[c]-.5*w[c]@B@w[c] for c in range(2))
if sys.argv[1]=="exact":
    k0,n=int(sys.argv[2]),int(sys.argv[3]); x,acf,_=noise_model(); G=ChunkSolver(x,acf,m); r=[];ex=[];rng=np.random.default_rng(100+k0)
    for i in range(int(sys.argv[4])):
        f=[0.,.7,1.,1.4,2.,3.,4.][(i*n+k0)%7]; vs=[]
        for s,l in zip(S,L):
            while True:
                c=s.v+f*l@rng.standard_normal(len(l))
                if s.ok(c): break
            vs.append(c)
        h=sum(s.strain(v) for s,v in zip(S,vs))*~m; ex.append(sum(h[c]@d["Cd"][c]-.5*h[c]@G.solve(h[c],tol=1e-8) for c in range(2))); r.append(rel(vs))
    np.savez(f"poc_ex_{k0}.npz",r=r,ex=ex); print(np.round(np.array(r)-ex,4),np.round(ex,1))
if sys.argv[1]=="post":                      # exact ln L at samples of the joint posterior
    k,n,num=map(int,sys.argv[2:5]); x,acf,_=noise_model(); G=ChunkSolver(x,acf,m); C=[pickle.load(open(f"poc_joint_{q}.pkl","rb")) for q in (1,2)]; r=[];ex=[]
    ii=np.random.default_rng(0).integers(0,min(len(c[0]) for c in C),200)[k::n][:num]
    for j,i in enumerate(ii):
        vs=[c[i] for c in C[j%2]]; h=sum(s.strain(v) for s,v in zip(S,vs))*~m; ex.append(sum(h[c]@d["Cd"][c]-.5*h[c]@G.solve(h[c],tol=1e-8) for c in range(2))); r.append(rel(vs))
    np.savez(f"poc_post_{k}.npz",r=r,ex=ex); print(np.round(np.array(r)-ex,4),np.round(ex,1))
if sys.argv[1]=="sample":
    seed=int(sys.argv[2]); joint=sys.argv[3]=="joint"; rng=np.random.default_rng(seed); nw=36; ks=range(len(S)); T0=time.time(); X=[]
    for s,l in zip(S,L):
        c=[]
        while len(c)<nw:
            q=s.v+.1*l@rng.standard_normal(len(l))
            if s.ok(q): c.append(q)
        X.append(np.array(c))
    w=[np.array([wk(k,v) for v in X[k]]) for k in range(len(S))]                              # (walker, channel, weights)
    nk=len(S); calls=0; ch=[[] for _ in S]; lpr=lambda k,v: 3*v[4] if S[k].kind=="MBHB" else 3*v[1]
    alone=not joint; sweep=0
    while time.time()-T0<float(sys.argv[4]):
        for k in ks:
            q=sl[k]; oth=[j for j in range(nk) if j!=k and joint]
            Dk=np.array([[A[c][q]-sum(B[q,sl[j]]@w[j][i,c] for j in oth) for c in range(2)] for i in range(nw)])   # residual data term: no time series
            ll=lambda i,ww: sum(Dk[i,c]@ww[c]-.5*ww[c]@B[q,q]@ww[c] for c in range(2)); cur=np.array([ll(i,w[k][i])+lpr(k,X[k][i]) for i in range(nw)])
            for i in range(nw):
                a,b=rng.choice(nw,2,replace=False); g=1. if sweep%8==0 else 1.7/np.sqrt(len(L[k]))*rng.uniform(.3,1); v=X[k][i]+g*(X[k][a]-X[k][b])+1e-3*L[k]@rng.standard_normal(len(L[k]))
                if not S[k].ok(v): continue
                wv=wk(k,v); calls+=1; l=ll(i,wv)+lpr(k,v)
                if np.log(rng.uniform())<l-cur[i]: X[k][i],w[k][i],cur[i]=v,wv,l
        sweep+=1
        if time.time()-T0>.4*float(sys.argv[4]) and sweep%3==0:
            for k in ks: ch[k].append(X[k].copy())
    pickle.dump([np.concatenate(c) if c else None for c in ch],open(f"poc_{sys.argv[3]}_{seed}.pkl","wb")); print(f"{sys.argv[3]} {seed}: {sweep} sweeps, {calls} likelihood calls, {1e3*(time.time()-T0)/calls:.2f} ms each")
