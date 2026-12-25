"""Validate each native MATLAB fit and transpose its variational parameters.
Use the SciPy environment only for reading level-5 MAT files. Keep raw MAT files.
"""
from common import *
import scipy
from scipy.io import loadmat

def near(x,y,atol=2e-8):
    np.testing.assert_allclose(x,y,rtol=1.e-10,atol=atol)
def convert(rep):
    train,z,seed=get_train(rep)
    rows=[]; params={}; worst=0.
    for j in range(1,301):
        path=OUT/f'vb/rep{rep:02d}/fit{j:03d}.mat'
        saved=loadmat(path,simplify_cells=True)
        t,m,o,d=[saved[k] for k in ('t','model','o','diag')]
        s=(j-1)//72 if j<=288 else (j-289)//3
        k=-1 if j<=288 else (j-289)%3
        ids=np.array([(j-1)%72]) if j<=288 else np.flatnonzero(z[s]==k)
        check((t['rep'],t['j'],t['s'],t['k'])==(rep,j,s+1,k+1),'membership')
        check(np.array_equal(np.atleast_1d(t['ids']),ids+1),'subject IDs')
        check(o['seed']==seed+1000*(s+1)==t['seed'],'source seed')
        check(m['emhmm_version']=='v0.80' and (o['numtrials'],o['maxIter'],o['minDiff'],o['useMEX'],
              o['alpha0'],o['epsilon0'],o['beta0'],o['v0'],o['learn_hyps'])==(100,100,1e-5,0,.1,.1,1,5,0),'native settings')
        yy=[t['Y']] if len(ids)==1 else t['Y']
        gg=[m['gamma']] if len(ids)==1 else m['gamma']
        check(len(yy)==len(gg)==len(ids),'sequence boundaries')
        for i,y,g in zip(ids,yy,gg):
            check(np.array_equal(y,train[s][i]),'training mismatch')
            near(np.asarray(g).reshape(-1,len(y)).sum(0),np.ones(len(y)))
        x=np.vstack(yy)
        near(x.mean(0),o['mu0'],1e-12)
        near(1/np.maximum(x.var(0),.01),o['W0'],1e-11)
        v=m['varpar']
        h=len(np.atleast_1d(v['v']))
        alpha=np.asarray(v['alpha']).reshape(h)
        trans=np.asarray(v['epsilon']).reshape(h,h)
        beta=np.asarray(v['beta']).reshape(h)
        nu=np.asarray(v['v']).reshape(h)
        mu=np.asarray(v['m']).reshape(2,h).T
        W=np.asarray(v['W']).reshape(2,2,h).transpose(2,0,1)
        pdf=m['pdf'] if h>1 else [m['pdf']]
        near(np.array(m['prior']).reshape(h),alpha/alpha.sum())
        near(np.array(m['trans']).reshape(h,h),trans/trans.sum(1,keepdims=True))
        near(mu,np.array([a['mean'] for a in pdf]))
        cov=np.array([a['cov'] for a in pdf])
        near(cov,np.linalg.inv(W)/(nu[:,None,None]-3))
        near(v['alpha'],m['N1']+.1)
        near(v['epsilon'],m['M']+.1)
        near(v['v'],6+m['N'])
        near(v['beta'],1+m['N'])
        near((alpha-.1).sum(),len(ids))
        near((trans-.1).sum(),len(x)-len(ids))
        # Independently reconstruct the sufficient statistics from each trajectory.
        G=[np.array(g).reshape(h,-1) for g in gg]
        near(sum(g[:,0] for g in G),np.atleast_1d(m['N1']))
        near(sum(g[:,:-1].sum(1) for g in G),(trans-.1).sum(1))
        near(sum(g[:,1:].sum(1) for g in G),(trans-.1).sum(0))
        gamma=np.hstack(G)
        near(gamma.sum(1),np.atleast_1d(m['N']))
        near((o['mu0']+gamma@x)/beta[:,None],mu)
        for l in range(h):
            # Scatter about the posterior centre, with prior-mean correction.
            dx=x-mu[l]; dm=o['mu0']-mu[l]
            inv=np.diag(1/o['W0'])+(dx*gamma[l,:,None]).T@dx+np.outer(dm,dm)
            near(inv,np.linalg.inv(W[l]))
            worst=max(worst,float(abs(inv-np.linalg.inv(W[l])).max()))
        check(all(np.isfinite(a).all() for a in (alpha,trans,mu,beta,nu,W,cov)) and
              min(np.linalg.eigvalsh(W).min(),np.linalg.eigvalsh(cov).min(),alpha.min(),trans.min(),beta.min())>0,'posterior')
        for key,value in zip(('alpha','transition','mean','beta','W','nu','native_cov','N'),
                (alpha,trans,mu,beta,W,nu,cov,np.atleast_1d(m['N']))):
            params[f'{j}_{key}']=value
        it=int(d['niter']); rel=float(d['relative_change_display'])
        check(it==int(d['all_iterations'][int(d['best'])-1]) and np.isfinite(m['LL']),'termination')
        check(len(d['all_iterations'])==100 and np.isfinite(rel),'trial count')
        if it<100:
            check(rel<=1.00001e-5,'did not meet tolerance')
            status='tolerance'
        elif rel<1e-5: status='tolerance_at_limit'
        elif rel>1e-5: status='limit'
        else: status='limit_threshold_ambiguous'
        rows.append(dict(rep=rep,fit=j,method=METHODS[int(j>288)],source=s+1,subject=int(ids[0]+1) if j<=288 else '',
             group=k+1 if j>288 else '',n_sequences=len(ids),n_observations=len(x),seed=t['seed'],H=h,
             active=int(np.sum(np.atleast_1d(m['N'])>=.001)),min_occupancy=float(np.min(m['N'])),
             starts=100,chosen_start=d['best'],iterations=it,status=status,selected_bound=m['LL'],
             last_rel_change_display=rel,all_starts_at_cap=int((d['all_iterations']==100).sum()),
             nonfinite_start_bounds=int((~np.isfinite(d['all_bounds_display'])).sum()),
             init_fallbacks=d['n_gmm_fallback'],min_native_cov_eigenvalue=float(np.linalg.eigvalsh(cov).min()),
             seconds=d['elapsed_seconds'],file_sha256=sha(path)))
    np.savez(OUT/f'vb/rep{rep:02d}.npz',**params)
    writecsv(f'vb/rep{rep:02d}.csv',rows)
    jsonwrite(f'checks/vb{rep:02d}.json',dict(rep=rep,models_verified=len(rows),version=scipy.__version__,
        numpy=np.__version__,max_abs_precision_inverse_residual=worst,all_training_records_match=True,
        no_cross_trajectory_transitions=True,local_prior_verified=True))
    print('verified MATLAB',rep,'max abs W inverse residual',worst,flush=True)
if __name__=='__main__':
    for rep in range(int(sys.argv[1]),int(sys.argv[2])+1): convert(rep)
