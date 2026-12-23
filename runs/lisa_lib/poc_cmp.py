from poc import *
import poc,__main__; __main__.Source=poc.Source
d=pickle.load(open("poc.pkl","rb")); J=[pickle.load(open(f"poc_joint_{i}.pkl","rb")) for i in (1,2)]; A=pickle.load(open("poc_alone_1.pkl","rb"))
for k,s in enumerate(d["S"]):
    j=np.concatenate([J[0][k],J[1][k]]); sd=j.std(0); print(s.kind,s.snr,"| seeds differ [sigma]",np.round(np.abs(J[0][k].mean(0)-J[1][k].mean(0))/sd,1).max(),"| joint-truth",np.round((j.mean(0)-s.v)/sd,1),"| alone-joint",np.round((A[k].mean(0)-j.mean(0))/sd,1))
