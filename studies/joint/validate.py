"""Post-fit tests only. Compare individual estimates with the archived No arm and M3 checksums."""
from frozen_kl import *
from scipy.special import psi, gammaln, multigammaln, logsumexp, entr
from scipy.stats import wishart
from AEC_ST_HHMM.model.hmm_update import GaussianHMM

def ddir(a,b):
    def lb(x):return gammaln(x).sum()-gammaln(x.sum())
    return lb(b)-lb(a)+(a-b)@(psi(a)-psi(a.sum()))
def dnw(q,p,k):
    # Separate entropy of q(Wishart) and expected log density under p.
    W=q.wishart_scale[k];V=p.wishart_scale[k];v=q.degrees[k];u=p.degrees[k]
    b=q.beta[k];a=p.beta[k];mu=q.mean[k]-p.mean[k]
    eq_logdet=psi(v/2)+psi((v-1)/2)+np.linalg.slogdet(2*W)[1]
    elogp=.5*(u-3)*eq_logdet-.5*np.trace(np.linalg.inv(V)@(v*W))-u*np.log(2.)-.5*u*np.linalg.slogdet(V)[1]-multigammaln(u/2,2)
    wish=-wishart.entropy(v,W)-elogp
    delta=a/b
    gauss=delta-1-np.log(delta)+.5*a*mu@(v*W)@mu
    return float(wish+gauss)
def check_kl(a):
    errors=[]; selferr=[]; audit=[]
    for t,s,i,k,order,q,p,v in a['KL_checks']:
        native0=parts(q,p)
        other=[ddir(q.initial_alpha,p.initial_alpha)]+[ddir(q.transition_alpha[h],p.transition_alpha[h]) for h in (0,1)]+[dnw(q,p,h) for h in (0,1)]
        e=max(np.max(np.abs(np.subtract(native0,other))),abs(v-sum(other)))
        se=max(abs(vh.kl_divergence(q,q)),abs(vh.kl_divergence(p,p)))
        check(e<2.e-7 and se<1e-8 and min(other)>-1e-8,'independent KL calculation')
        errors.append(e);selferr.append(se)
        audit.append(dict(rep=a['rep'],iter=t,source=s+1,subject=i+1,k=k+1,permutation=order,
             d_initial=other[0],d_transition1=other[1],d_transition2=other[2],nw1=other[3],nw2=other[4],
             fit_KL=v,reference_KL=sum(other),max_error=e,self_error=se))
    write('checks/kl%02d.csv'%a['rep'],audit)
    return dict(kl_n=len(errors),max_independent_kl_error=max(errors),max_self_kl_error=max(selferr))
def stop(a):
    f=a['result'];stable=0
    for n,t in enumerate(a['trace']):
        rms=max(v[n] for v in f.parent_proposal_block_rms_history.values())
        p99=max(v[n] for v in f.parent_proposal_block_p99_history.values())
        rg=max(getattr(f,y+'_rms_delta_history')[n] for y in ['global','source','correspondence'])
        pg=max(getattr(f,y+'_p99_delta_history')[n] for y in ['global','source','correspondence'])
        good=(n+1>=40 and t['relative_objective_delta']<5e-5 and t['parent_delta']<.005 and
              rms<.01 and p99<.05 and t['allocation_inner_delta']<1e-4 and rg<.002 and pg<.01 and
              t['global_label_changes']==t['source_label_changes']==0)
        stable=stable+1 if good else 0
        check((n+1<40 or t['anchor_abs']==0) and (stable<5 or n+1==f.n_iter),'stopping')
    check((stable>=5)==f.converged and (f.converged or f.n_iter==150),'stop state')
    return dict(last_rms=rg,last_p99=pg,last_prop_rms=rms,last_prop_p99=p99,last_stable=stable)
def posterior_validation(a):
    r=a['rep'];f=a['result'];pr=priors(a['last_entering'],f.config)
    X=load_fixed(r);tr=train(r);bank,factors,c0=build_bank(tr,X)
    near(c0,a['constant'])
    check(a['digest_before']==a['digest_after']==untwist_check(bank,tr,X),'frozen factors')
    check(a['checksums_before']=={k:digest(v) for k,v in X.items()},'stage 1 inputs')
    err=0.
    for s,i,k in np.ndindex(4,72,3):
        j=s*72+i
        fit=f.candidate_child_posteriors[s][i][k]
        which=a['permutations'][-1,s,i,k]
        for key0,val in vars(fit.posterior).items():
            check(np.array_equal(val,getattr(bank[j][which].posterior,key0)),'permuted q')
        for field in ['initial','transitions','occupancy','first_moment','second_moment']:
            check(np.array_equal(getattr(fit.statistics,field),getattr(bank[j][which].statistics,field)),'permuted statistics')
        if r==1 or i%11==r%11:
            raw=np.array([vh.kl_divergence(q.posterior,pr[s][k]) for q in bank[j]])
            e=max(abs(raw-a['last_costs'][s,i,k]))
            check(e<1e-7 and np.argmin(raw)==which,'both permutations')
            err=max(e,err)
    near(f.local_evidence,c0[:,:,None]-a['last_costs'].min(-1),1.e-8)
    w=f.source_responsibilities;g=f.global_responsibilities
    near(g[None,:,:,None]*a['conditional'],f.joint_responsibilities)
    near(w,f.joint_responsibilities.sum(2));near(w.sum(2),1.)
    near(g.sum(1),1.);near(f.correspondence_matrix.sum(2),1.)
    post=a['last_counts_for_C']+.5+2.5*np.eye(3)
    near(f.correspondence_matrix,post/post.sum(-1,keepdims=True))
    eig=[]
    for s,k in np.ndindex(4,3):
        base=a['base'][s][k].posterior_mean_model(.0001)
        ms=[base]+[f.candidate_child_posteriors[s][i][k].posterior.posterior_mean_model(.0001) for i in range(72)]
        weights=np.r_[1.,w[s,:,k]]
        target=GaussianHMM(*(np.average([getattr(m,name) for m in ms],axis=0,weights=weights)
                  for name in ('initial','transition','means','covariances')))
        prop=vh.posterior_from_model(target,weights.sum(),weights.sum(),1.e-4)
        compare_objects(prop,a['last_proposed'][s][k])
        for fld in vars(prop):
            near(getattr(f.parent_posteriors[s][k],fld),.5*(getattr(prop,fld)+getattr(a['last_entering'][s][k],fld)),5.e-10)
        m=f.source_models[s][k]
        eig.append(np.linalg.eigvalsh(m.covariances).min())
        near(m.initial.sum(),1.);near(m.transition.sum(1),1.);check(m.n_states==2,'parent states')
    check(min(eig)>0,'parent eig')
    return dict(min_parent_eigenvalue=min(eig),max_reference_kl_error=err,all_q_frozen=True)
def permutations(a):
    r=a['rep'];tr=a['trace'];n=a['result'].n_iter
    val={f'max_{field}_change':max(x[field] for x in tr) for field in ('global_delta','source_delta','correspondence_delta','parent_delta','score_change')}
    check(min(val.values())>0,'no update')
    return dict(**val,total_switches=sum(t['flips'] for t in tr),last_switch=max([t['iteration'] for t in tr if t['flips']]+[0]),
        final5_switches=sum(t['flips'] for t in tr[-5:]),min_kl_gap=min(t['min_permutation_gap'] for t in tr),min_KL=min(t['min_KL'] for t in tr),
        max_KL=max(t['max_KL'] for t in tr),min_hard_G_any=min(t['min_hard_G'] for t in tr),min_hard_Z_any=min(t['min_hard_Z'] for t in tr),
        min_soft_G_any=min(t['min_mass_G'] for t in tr),min_soft_Z_any=min(t['min_mass_Z'] for t in tr))
def test_lpd(r,a,sc,x,ref):
    f=a['result'];lines=[];tot=0;time=0
    for s,i in np.ndindex(4,72):
        y=sc.test_data[s][i];j=s*72+i
        q=vh.BayesianGaussianHMM(*(x[k][j] for k in ('alpha','trans','mean','beta','W','df')))
        candidates=[e.posterior for e in f.candidate_child_posteriors[s][i]]
        ll=[vh.posterior_predictive_forward_backward(y,p).log_likelihood for p in [q,perm(q,True),*candidates]]
        mix=logsumexp(ll[2:],b=f.source_responsibilities[s,i])
        v=ref[r,s+1,i+1]
        near(np.r_[ll,mix],v,1.e-8)
        tot+=mix;time+=len(y)
        lines.append(dict(rep=r,source=s+1,subject=i+1,test_sha256=digest(y),n_test=len(y),raw=ll[0],swapped=ll[1],mixture=mix,
            no_pooling=v,max_abs_difference=max(abs(np.r_[ll,mix]-v))))
    write(f'checks/pred{r:02d}.csv',lines)
    check(time==6432,'denominator')
    return dict(per_cell_max=max(x['max_abs_difference'] for x in lines),independent_mixture_lpd=tot/time)
def relabel(a):
    b=unpack('checks/relabel01.pkl.gz')
    f=a['result'];h=b['result']
    check(f.n_iter==h.n_iter and f.converged==h.converged and np.array_equal(a['permutations'],b['permutations']),'relabel')
    err=max(abs(u-v).max() for t,l in zip(a['trajectory'],b['trajectory']) for u,v in zip(t,l))
    for k in ['local_evidence','raw_elbo_history','source_responsibilities','global_responsibilities','correspondence_matrix']:
        err=max(err,np.abs(np.subtract(getattr(f,k),getattr(h,k))).max())
    for s,k in np.ndindex(4,3): compare_objects(f.parent_posteriors[s][k],h.parent_posteriors[s][k])
    check(err<1e-8,'full randomized relabelling')
    return dict(pilot_swapped=int(b['original_labels_reversed'].sum()),pilot_relabel_max=err,pilot_same_stop=True)
def evaluate(r,ref,no):
    a=unpack(filename(r));f=a['result'];j=joint(r)
    check(asdict(f.config)==asdict(config(r)),'config')
    checks={k:f.initialization_checksums[k]==j[k] for k in INIT}
    check(all(checks.values()),('initialization mismatch',r,checks))
    z=dict(rep=r,initial_checks=checks,n_iter=f.n_iter,stop=bool(f.converged))
    z.update(check_kl(a));z.update(posterior_validation(a));z.update(stop(a));z.update(permutations(a))
    if r==1:z.update(relabel(a))
    sc=scenario(r)
    ans=nested._success_row('existing',SCENE,r,62010000+r,'M3',sc,f,a['elapsed'])
    check(np.isfinite([ans[k] for k in FIELDS]).all(),'finite scores')
    z.update(test_lpd(r,a,sc,load_fixed(r),ref))
    z.update(no_pooling_lpd=no[r],difference_to_no=ans['test_pll']-no[r])
    near(ans['test_pll'],no[r],1e-10);near(ans['test_pll'],z['independent_mixture_lpd'],1e-10)
    save(f'scores/rep{r:02d}.json',ans)
    save(f'checks/validation{r:02d}.json',dict(z,passed=True))
    print('VALID',r,f.n_iter,f.converged,[round(ans[k],6) for k in FIELDS],z['difference_to_no'],flush=True)
def refs():
    ref={(int(x['rep']),int(x['source']),int(x['subject'])):float(x['test_log_density']) for x in rows(FIRST/'pooling_cells.csv') if x['method']=='No pooling'}
    no={int(x['rep']):float(x['test_lpd']) for x in rows(FIRST/'pooling_by_dataset.csv') if x['method']=='No pooling' and x['training_length']=='Overall'}
    check(len(ref)==5760 and len(no)==20,'references')
    return ref,no
if __name__=='__main__':
    ref,no=refs()
    for r in range(int(sys.argv[1]),int(sys.argv[2])+1):
        evaluate(r,ref,no)
