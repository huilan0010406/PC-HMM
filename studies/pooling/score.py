"""Same observation-wise Student-t predictor and aligned child SSKL for all arms."""
from common import *
from AEC_ST_HHMM.model import variational_hmm as vh
from AEC_ST_HHMM.model.hmm_update import GaussianHMM
from AEC_ST_HHMM.model.negative_transfer import reorder_hmm
from AEC_ST_HHMM.evaluation.sskl import hmm_sskl
from concurrent.futures import ProcessPoolExecutor

def vb_params(rep):
    with np.load(OUT/f'vb/rep{rep:02d}.npz',allow_pickle=False) as a:
        def item(j,k): return a[f'{j}_{k}']
        return [(vh.BayesianGaussianHMM(*(item(j,k) for k in ('alpha','transition','mean','beta','W','nu'))),
                  item(j,'native_cov'),item(j,'N')) for j in range(1,301)]

def pc_state(r):
    with gzip.open(OUT/f'pc/rep{r:02d}.pkl.gz','rb') as f: return pickle.load(f)

def compare_fields(x,y):
    for k in vars(x): np.testing.assert_allclose(getattr(x,k),getattr(y,k),atol=3e-11,rtol=1e-11)
def verify_pc(r,state,train,z):
    c=config(62010000+r)
    check(asdict(c)==state['config'],'PC config')
    w=np.eye(3)[z]
    np.testing.assert_array_equal(state['w'],w)
    sha0=hashlib.sha256(w.tobytes()).hexdigest()
    patience=0
    for n,h in enumerate(state['history'],1):
        check(h['iteration']==n and h['w_checksum']==sha0,'fixed Z')
        if n>=5 and h['change']<.00005 and h['parent_delta']<.005 and max(h['rms'].values())<.01 and max(h['p99'].values())<.05:
            patience+=1
        else: patience=0
        check(h['patience']==patience,'termination')
        if patience==5: check(n==len(state['history']),'late stop')
    check(state['converged']==(patience==5) and (patience==5 or n==150),'PC termination')
    # Independent reconstruction of Eq. (8) for every source/group on the final pass.
    for s,k in np.ndindex(4,3):
        idx=np.flatnonzero(z[s]==k)
        group=[state['base'][s][k].posterior_mean_model(c.min_covar)]
        for i in idx:
            fit=state['children'][s][i]
            st=fit.statistics
            np.testing.assert_allclose([st.initial.sum(),st.transitions.sum(),st.occupancy.sum()],
                    [1,len(train[s][i])-1,len(train[s][i])],atol=1e-7,rtol=1e-10)
            if r==1 or i==idx[0]:
                prior=vh.child_prior_from_parent(state['entering_parents'][s][k],8.,1.e-4)
                native=vh.fit_local_child([train[s][i]],prior,2,1.e-4)
                compare_fields(fit.posterior,native.posterior)
                compare_fields(st,native.statistics)
            group.append(fit.posterior.posterior_mean_model(c.min_covar))
        target=GaussianHMM(*(np.mean([getattr(m,name) for m in group],axis=0)
                              for name in ('initial','transition','means','covariances')))
        prop=vh.posterior_from_model(target,len(group),len(group),.0001)
        compare_fields(prop,state['proposal'][s][k])
        for f in vars(prop):
            np.testing.assert_allclose(getattr(state['parents'][s][k],f),
                  .5*(getattr(state['entering_parents'][s][k],f)+getattr(prop,f)),rtol=5e-11,atol=3e-11)
    return n

def swap(p):
    ix=np.arange(p.n_states)[::-1]
    return vh.BayesianGaussianHMM(p.initial_alpha[ix],p.transition_alpha[np.ix_(ix,ix)],
                p.mean[ix],p.beta[ix],p.wishart_scale[ix],p.degrees[ix])
def alternate_lpd(y,p):
    # Direct predictive probabilities in 2D, analytic gamma-function ratio
    # Gamma((df+2)/2)/Gamma(df/2) = df/2. Forward scaling, no log recursion.
    H=p.n_states
    t=p.transition_alpha/p.transition_alpha.sum(1,keepdims=True)
    a=p.initial_alpha/p.initial_alpha.sum()
    density=[]
    for j in range(H):
        f=p.degrees[j]-1
        prec=p.wishart_scale[j]*(p.beta[j]*f/(p.beta[j]+1))
        vec=y-p.mean[j]
        dist=np.sum(vec*(vec@prec),axis=1)
        density.append(np.sqrt(np.linalg.det(prec))/(2*np.pi)*(1+dist/f)**(-(f+2)/2))
    ll=0.
    for obs in np.asarray(density).T:
        tmp=obs*a
        ll+=np.log(tmp.sum())
        a=tmp@t/tmp.sum()
    return ll

def score(r):
    train,z,seed=get_train(r)
    sc=archive(r)
    np.testing.assert_array_equal(z,sc.source_labels)
    check(all(np.array_equal(train[s][i],sc.train_data[s][i]) for s,i in np.ndindex(4,72)),'scope')
    state=pc_state(r)
    n=verify_pc(r,state,train,z)
    vb=vb_params(r)
    di=readcsv(f'vb/rep{r:02d}.csv')
    status='tolerance' if state['converged'] else 'limit'
    check(len(di)==300 and len(vb)==300,'vb')
    rows=[]; errors=[]; swapped=[]; selferrs=[]; eig=[]; scale_min=[]; common=0
    for s,i in np.ndindex(z.shape):
        k=int(z[s,i]); test=sc.test_data[s][i]
        true=sc.child_models[s][i]; child=state['children'][s][i]
        idx=[s*72+i,288+s*3+k]
        estimates=[vb[j] for j in idx]+[(child.posterior,None,child.statistics.occupancy)]
        evaluable=all(p.n_states==2 for p,_,_ in estimates)
        common+=int(evaluable)
        selferrs.extend((abs(hmm_sskl(true,true)),abs(hmm_sskl(reorder_hmm(true,[1,0]),true))))
        for a,(p,raw,N) in enumerate(estimates):
            point=p.posterior_mean_model(.0001)
            eigen=np.linalg.eigvalsh(point.covariances).min()
            inv=np.linalg.inv(p.wishart_scale)
            scales=inv*((p.beta+1)/(p.beta*(p.degrees-1)))[:,None,None]
            eig.append(float(eigen)); scale_min.append(float(np.linalg.eigvalsh(scales).min()))
            ll=vh.posterior_predictive_forward_backward(test,p).log_likelihood
            errors.append(abs(ll-alternate_lpd(test,p)))
            check(np.isfinite(ll) and np.all(p.degrees>1) and np.all(p.beta>0) and eigen>0,'prediction')
            own=p.n_states==2
            cost=hmm_sskl(point,true) if own else None
            native=hmm_sskl(GaussianHMM(point.initial,point.transition,point.means,raw),true) if own and a<2 else cost
            if r==1 or i<6:
                alt=swap(p)
                swapped.append(abs(ll-vh.posterior_predictive_forward_backward(test,alt).log_likelihood))
                if own: swapped.append(abs(cost-hmm_sskl(alt.posterior_mean_model(.0001),true)))
            if a<2:
                fit=di[idx[a]]
                check(int(fit['H'])==p.n_states and int(fit['source'])==s+1,'native')
                if a==1: check(int(fit['group'])==k+1,'full Z')
                else: check(int(fit['subject'])==i+1 and not fit['group'],'no Z')
                decision=fit['status']; it=int(fit['iterations']); fit_id=idx[a]+1
            else:
                decision=status; it=n; fit_id=s*72+i+1
            rows.append(dict(rep=r,seed=seed,source=s+1,subject=i+1,true_group=k+1,
                train_length=len(train[s][i]),test_length=len(test),method=METHODS[a],fit_id=fit_id,
                H=p.n_states,active_states=int(np.sum(N>=.001)),min_occupancy=float(np.min(N)),
                valid=True,iterations=it,stop_status=decision,met_stop=decision.startswith('tolerance'),
                reached_cap=it==(150 if a==2 else 100),sskl_eligible=own,common_sskl=evaluable,
                child_sskl=cost if evaluable else '',own_sskl=cost if own else '',
                native_cov_sskl=native if evaluable else '',test_log_density=ll,
                test_lpd=ll/len(test),min_eigenvalue=float(eigen),min_t_scale_eigenvalue=scale_min[-1],
                plugin_floor_applied=bool(np.linalg.eigvalsh(inv/p.degrees[:,None,None]).min()<.0001)))
    check(max(selferrs)<1e-9 and max(swapped)<1e-8 and max(errors)<1e-8 and min(scale_min)>0,'score invariance')
    writecsv(f'checks/cells{r:02d}.csv',rows)
    audit=dict(rep=r,passed=True,paired_cells=288,sskl_common=common,posterior_checks=len(errors),
       max_self_or_swapped_truth_sskl=max(selferrs),max_swap_err=max(swapped),swap_tests=len(swapped),
       max_scaled_forward_err=max(errors),min_eigenvalue=min(eig),min_scale_eigenvalue=min(scale_min),
       pc_iter=n,pc_stop=status,fixed_Z_all_iterations=True,final_projection_and_damping_checked=12,
       MATLAB_inputs=readjson(f'checks/vb{r:02d}.json'))
    jsonwrite(f'checks/score{r:02d}.json',audit)
    if r==1: jsonwrite('checks/pilot.json',audit)
    print('PASS',r,common,n,status,max(errors),flush=True)
if __name__=='__main__':
    first,last,workers=map(int,sys.argv[1:])
    with ProcessPoolExecutor(workers) as ex: list(ex.map(score,range(first,last+1)))
