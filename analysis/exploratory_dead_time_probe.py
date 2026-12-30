import sys; sys.path.insert(0,'analysis')
import numpy as np, config as C
from SALib.sample import sobol as ss
from SALib.analyze import sobol as sa
from robustness import GENERATIONS
from topology import load_topology
from link_model import binary_entropy as H, channel_transmittance as T, secret_key_rate as SKR
from run_sobol import unpack
t=load_topology('cyl'); o=np.argsort(t.edge_km); km=t.edge_km[o];u=t.edge_u[o];v=t.edge_v[o]
# LCC as function of number of shortest links kept
n=t.n_nodes;p=list(range(n));sz=[1]*n;L=[1/n];m=1
def f(x):
    while p[x]!=x:p[x]=p[p[x]];x=p[x]
    return x
for a,b in zip(u,v):
    a,b=f(a),f(b)
    if a!=b:p[a]=b;sz[b]+=sz[a];m=max(m,sz[b])
    L.append(m/n)
L=np.array(L)
def rate(d,tau,ap,alpha,eta_det,p_dc,e_d,mu,f_EC,L0):
    eta=eta_det*T(d,alpha,L0);Y0=1-(1-p_dc)**2
    s=-np.expm1(-eta*mu);Q=Y0+s-Y0*s;EQ=.5*Y0+e_d*s
    Y1=1-(1-Y0)*(1-eta);e1n=.5*Y0+e_d*eta
    # afterpulses: extra random clicks proportional to gain
    Qa=Q*(1+ap);EQ=EQ+.5*ap*Q
    Y1a=Y1; Q1=mu*np.exp(-mu)*Y1a;e1=(e1n+.5*ap*Y1)/(Y1*(1+ap))
    r=.5*(Q1*(1-H(e1))-Qa*f_EC*H(EQ/Qa))
    D=C.F_REP*Qa/2                      # per detector, 2 detectors, non-paralysable
    return C.F_REP*np.maximum(0,r)/(1+D*tau)
x=unpack(np.array([.2,.5,-7,.02,.5,1.1,2.])); assert np.allclose(rate(km,0,0,**x),SKR(km,**x))
def run(b,N,tau,ap):
    pr=dict(C.SALIB_PROBLEM,bounds=b);X=ss.sample(pr,N,calc_second_order=False,seed=C.SEED)
    Y=[];M=[]
    for r in X:
        k=rate(km,tau,ap,**unpack(r));M.append(np.log10(1+np.median(k)))
        Y.append([L[int((k>=q).sum())] for q in C.R_MIN_SWEEP])
    return pr,np.array(Y),np.array(M)
base={q[0]:list(q[1]) for q in C.PARAMETERS}
G={**GENERATIONS,'mid':{"eta_det":(.3,.6),"p_dc":(-7,-6),"e_d":(.0125,.03)}}
print('mean S_LCC CyL at 1e6,5e6,2e7')
for g in ('ingaas','mid','snspd'):
    b=[list(G[g].get(k,base[k])) for k in C.PARAM_NAMES]
    for tau,ap in ((0,0),(10e-9,0),(20e-9,0),(50e-9,0),(0,.05)):
        _,Y,_=run(b,256,tau,ap);print(f'{g:7}tau={tau*1e9:3.0f}ns ap={ap}',Y.mean(0).round(3))
print('total-order, mixed design, N=1024')
for tau in (0,10e-9,20e-9,50e-9):
    pr,Y,M=run(list(base.values()),1024,tau,0)
    for nm,y in (('medSKR',M),('LCC@1e6',Y[:,0]),('LCC@5e6',Y[:,1])):
        s=sa.analyze(pr,y,calc_second_order=False,seed=1)
        i=np.argsort(-s['ST'])[:5];print(f'{tau*1e9:3.0f}ns {nm:8}',' '.join(f"{C.PARAM_NAMES[j]}={s['ST'][j]:.2f}±{s['ST_conf'][j]:.2f}" for j in i))
