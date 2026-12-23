"""Equal-arm analytic LISA noise PSD of the TDI A channel (fractional frequency), one-sided. SciRD levels + confusion."""
import numpy as np
import os; FILL=float(os.environ.get("ARMS","0"))  # fractional arm-length mismatch: keeps the transfer-function zeros finite
c=299792458.; L=2.5e9; TL=L/c
def psd_A(f, gen=1, conf=True, fmin=2e-5, floor=None):
    f=np.maximum(np.abs(f),fmin); x=2*np.pi*f*TL
    Soms=(15e-12)**2*(1+(2e-3/f)**4)*(2*np.pi*f/c)**2
    Sacc=(3e-15)**2*(1+(0.4e-3/f)**2)*(1+(f/8e-3)**4)/(2*np.pi*f*c)**2
    S=8*(np.sin(x)**2+(FILL*x)**2)*((2+np.cos(x))*Soms+2*(3+2*np.cos(x)+np.cos(2*x))*Sacc)
    if conf:  # Robson+19 4 yr, sky-averaged strain -> A channel, low-frequency transfer
        A=9e-45; a,b,k,g,fk=0.138,-221.,521.,1680.,1.13e-3
        Sc=A*f**(-7/3.)*np.exp(-f**a+b*f*np.sin(k*f))*(1+np.tanh(g*(fk-f)))
        S=S+7.2*(x*np.sin(x))**2*Sc  # S_A = 7.2 x^4 Sn(sky-averaged) at low f
    if gen==2: S=S*4*(np.sin(2*x)**2+(2*FILL*x)**2)
    if floor: S=np.maximum(S,floor*np.median(S))
    return S
