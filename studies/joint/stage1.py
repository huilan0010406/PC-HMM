"""Import original MATLAB posteriors. No inference or state refresh here.
For a binary HMM, each adjacent posterior table has margins gamma_t,
gamma_{t+1} and common odds ratio A00 A11/(A01 A10), since the scaled
forward/backward factors multiply rows and columns. Thus M00=sum xi_t00
identifies that odds ratio monotonically. Recover the entropy of the actual
saved state factor, not the FB distribution after another parameter update.
"""
from core import *
import scipy
from scipy.io import loadmat
from scipy.special import entr
from scipy.optimize import brentq

def joint00(a,b,logodds):
    # Solve x(1-a-b+x)=exp(logodds)(a-x)(b-x).
    # Swap columns if needed, then complement both margins to avoid cancellation.
    flip=logodds>0.
    y=1.-b if flip else b
    z=a+y>1.
    u=np.where(z,1.-a,a); v=np.where(z,1.-y,y)
    h=np.exp(-abs(logodds))
    t=1.-(1.-h)*(u+v)
    num=2*h*u*v
    x=num/np.maximum(t+np.sqrt(t*t+2*(1.-h)*num),1e-295)
    x=np.where(z,x+a+y-1,x)
    return np.clip(a-x if flip else x,np.maximum(0.,a+b-1.),np.minimum(a,b))
def recover(g,M):
    near(g.sum(1),1.,3e-10); check(g.min()>=0,'gamma')
    g=g/g.sum(1,keepdims=True)
    a,b=g[:-1,0],g[1:,0]
    def fun(x):return joint00(a,b,x).sum()-M[0,0]
    if fun(-90)>=0: logodds=-90.
    elif fun(90)<=0: logodds=90.
    else: logodds=brentq(fun,-90.,90.,xtol=1.e-13)
    x=joint00(a,b,logodds)
    xi=np.maximum(np.stack((x,a-x,b-x,1-a-b+x),1).reshape(-1,2,2),0.)
    err=float(np.abs(xi.sum(0)-M).max())
    near(xi.sum(2),g[:-1],1.e-11);near(xi.sum(1),g[1:],1.e-11)
    check(err<3.e-9,'transition posterior recovery')
    H=float(entr(xi).sum()-entr(g[1:-1]).sum())
    check(-1e-9<=H<=entr(g).sum()+1.e-8,'state entropy')
    return xi,H,err,logodds
def process(r,first):
    tr=train(r)
    entries=rows(FIRST/f'vb/rep{r:02d}.csv')
    records=[]; params=[];gammas=[];trans=[];xis=[];entropy=[];offsets=[]
    with np.load(FIRST/f'vb/rep{r:02d}.npz',allow_pickle=False) as prev:
        for j in range(1,289):
            s,i=divmod(j-1,72)
            path=native(r,j)
            e=entries[j-1]
            h=sha(path)
            check(h==first[str(path.relative_to(FIRST))]==e['file_sha256'],'file')
            a=loadmat(path,simplify_cells=True)
            m=a['model'];o=a['o'];t=a['t'];v=m['varpar'];Y=tr[s][i]
            check((t['rep'],t['j'],t['s'],t['k'],t['ids'],t['seed'])==(r,j,s+1,0,i+1,mat_seed(r,s)),'no labels')
            check(e['method']=='No pooling' and e['group']=='' and e['H']=='2' and np.array_equal(t['Y'],Y),'train')
            check(m['emhmm_version']=='v0.80' and (o['alpha0'],o['epsilon0'],o['beta0'],o['v0'],o['useMEX'],o['learn_hyps'],o['numtrials'],o['maxIter'],o['minDiff'],o['seed'])==(.1,.1,1,5,0,0,100,100,1e-5,t['seed']),'VBEM')
            near(o['mu0'],Y.mean(0));near(o['W0'],1/np.maximum(Y.var(0),.01))
            q=(v['alpha'],v['epsilon'],v['m'].T,v['beta'],v['W'].transpose(2,0,1),v['v'])
            for k,val in zip(['alpha','transition','mean','beta','W','nu'],q):
                check(np.array_equal(val,prev[f'{j}_{k}']),'posterior export')
            p,A,mu,bt,W,df=q
            g=m['gamma'].T;M=m['M']
            check(g.shape==(len(Y),2) and np.linalg.eigvalsh(W).min()>0 and min(p.min(),A.min(),bt.min(),df.min()-1)>0,'domain')
            near(p,g[0]+.1);near(A,M+.1);near(bt,1+g.sum(0));near(df,6+g.sum(0))
            near(p/p.sum(),m['prior']);near(A/A.sum(1,keepdims=True),m['trans'])
            near(mu,(o['mu0']+g.T@Y)/bt[:,None])
            near(np.linalg.inv(W)/(df[:,None,None]-3),[x['cov'] for x in m['pdf']])
            for k in range(2):
                dy=Y-mu[k];d=o['mu0']-mu[k]
                near(np.linalg.inv(W[k]),np.diag(1/o['W0'])+(dy*g[:,k,None]).T@dy+np.outer(d,d),1e-8)
            xi,H,err,logodds=recover(g,M)
            params.append(q);gammas.append(g);trans.append(M);xis.append(xi);entropy.append(H);offsets.append(len(Y))
            records.append(dict(rep=r,source=s+1,subject=i+1,fit=j,seed=t['seed'],sha256=h,train_sha256=digest(Y),
                states=2,active=int(e['active']),iterations=int(e['iterations']),status=e['status'],chosen_start=e['chosen_start'],
                state_entropy=H,log_odds=logodds,max_transition_error=err))
    data=dict(zip(['alpha','trans','mean','beta','W','df'],map(np.stack,zip(*params))))
    data.update(gamma=np.vstack(gammas),M=np.array(trans),xi=np.vstack(xis),H=np.array(entropy),lengths=np.array(offsets))
    npz(frozen(r),**data)
    write(f'reuse/native_{r:02d}.csv',records)
    save(f'reuse/verified_{r:02d}.json',dict(rep=r,models=288,sha256=sha(frozen(r)),max_transition_error=max(x['max_transition_error'] for x in records),
        scipy=scipy.__version__,numpy=np.__version__,python=sys.version.split()[0],all_varpar_identical=True))
    print('STAGE1',r,288,max(x['max_transition_error'] for x in records),flush=True)
if __name__=='__main__':
    first={f'vb/rep{r:02d}/fit{j:03d}.mat':row['file_sha256'] for r in range(1,21) for j,row in enumerate(rows(FIRST/f'vb/rep{r:02d}.csv'),1)}
    for r in range(int(sys.argv[1]),int(sys.argv[2])+1):
        if r>1:check(read('checks/pilot.json')['passed'],'pilot')
        f=OUT/f'reuse/verified_{r:02d}.json'
        if f.exists() and (OUT/frozen(r)).exists() and sha(frozen(r))==read(f)['sha256']: continue
        process(r,first)
