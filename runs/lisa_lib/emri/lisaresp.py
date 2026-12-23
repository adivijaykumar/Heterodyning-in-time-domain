import numpy as np
AU=499.00478; YR=31558149.8; TL=2.5e9/299792458.; ECC=2.5e9/(2*np.sqrt(3)*1.495978707e11)
def orbits(t):
    """positions [s] of the 3 spacecraft, shape (3 sc, 3 xyz, nt), and guiding centre"""
    a=2*np.pi*t/YR; ca,sa=np.cos(a),np.sin(a); P=[]
    for n in range(3):
        b=2*np.pi*n/3; cb,sb=np.cos(b),np.sin(b)
        P.append([AU*ca+AU*ECC*(sa*ca*sb-(1+sa*sa)*cb), AU*sa+AU*ECC*(sa*ca*cb-(1+ca*ca)*sb), -np.sqrt(3)*AU*ECC*np.cos(a-b)])
    return np.array(P), np.array([AU*ca,AU*sa,0*a])
def geometry(p):
    lam,sb,psi=p["lam"],p["sinb"],p["psi"]; cb=np.sqrt(1-sb*sb)
    k=-np.array([cb*np.cos(lam),cb*np.sin(lam),sb])
    u=np.array([np.sin(lam),-np.cos(lam),0.]); v=np.array([-sb*np.cos(lam),-sb*np.sin(lam),cb])
    c,s=np.cos(psi),np.sin(psi); X=c*u+s*v; Y=-s*u+c*v
    return k,X,Y
