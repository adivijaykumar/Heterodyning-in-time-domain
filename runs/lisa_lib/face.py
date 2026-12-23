"""Move for nearly face-on sources: keep one circular amplitude (random choice), change cos(i) and the phase of the other one.
In (ln D, cos i, phase, psi) the prior is flat x D^3 and the map ln D -> ln D + shift(c, c') has unit Jacobian, so the weights are L x D^3."""
import numpy as np
def face(rng,lnd,c,ph,psi):
    sg=rng.choice([1,-1]); c2=c+rng.choice([.5,.15,.05,.015])*rng.standard_normal(); c2=(c2+1)%4; c2=(c2 if c2<2 else 4-c2)-1     # reflected at +-1
    s,d=ph+psi,ph-psi; e=rng.uniform(0,np.pi) if rng.uniform()<.5 else .3*rng.standard_normal()
    if sg>0: d+=e
    else: s+=e
    return lnd+2*np.log((1+sg*c2)/(1+sg*c)),c2,(s+d)/2,(s-d)/2
