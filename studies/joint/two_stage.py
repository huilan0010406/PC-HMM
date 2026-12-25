"""Run the released M3 loop in a private namespace. No changes to package globals.
The local block returns fixed factors. Wrappers around allocation/projection
retain audit records without changing their return values or stopping rule."""
from frozen_kl import *
from types import FunctionType
from concurrent.futures import ProcessPoolExecutor
def counts(a,w):
    G=np.bincount(a.argmax(1),minlength=3)
    Z=np.stack([np.bincount(v.argmax(1),minlength=3) for v in w])
    return G,Z
def fit(r,training,model,verbose=False,perturb=False):
    cfg=config(r)
    check(not cfg.variational_dynamic_alignment and cfg.likelihood_annealing_iterations==0,'formal settings')
    data,available,_=engine._normalize_data(training)
    bank,factors,constant0=build_bank(training,model)
    initial_digest=untwist_check(bank,training,model)
    # Optionally reverse the independent labels before *all* second-stage updates.
    reversed_labels=np.random.default_rng(191010+r).integers(0,2,288) if perturb else np.zeros(288,int)
    for j in np.flatnonzero(reversed_labels): bank[j]=bank[j][::-1]
    before={k:digest(v) for k,v in model.items()}
    trace=[];perms=[];traces=[];pairs=[];klspot=[]
    context={};rand=np.random.default_rng(761000+r)
    def local(d,avail,parents,c):
        t=len(perms)+1
        P=priors(parents,c)
        if t==1:
            context['costs']=Costs(bank,P)
            context['initial_parents']=parents
        context['entering']=parents
        both=context['costs'](P)
        order=both.argmin(-1)
        score=constant0[:,:,None]-both.min(-1)
        canonical=order^reversed_labels.reshape(4,72,1)
        flips=int(np.sum(canonical!=perms[-1])) if t>1 else 0
        perms.append(canonical.astype(np.uint8))
        fitted=[[[replace(bank[72*s+i][order[s,i,k]],evidence_lower_bound=float(score[s,i,k]))
                     for k in range(3)] for i in range(72)] for s in range(4)]
        err=0.
        for j in rand.choice(864,2,replace=False):
            s,i,k=map(int,np.unravel_index(j,(4,72,3)))
            for h in (0,1):
                q=bank[72*s+i][h].posterior;p=P[s][k]
                raw=vh.kl_divergence(q,p)
                err=max(err,float(abs(both[s,i,k,h]-raw)))
                if h==0:
                    klspot.append((t,s,i,k,h^int(reversed_labels[72*s+i]),q,p,float(both[s,i,k,h])))
        check(err<1.e-7,('KL formula',err))
        trace.append(dict(rep=r,iteration=t,min_KL=float(both.min()),max_KL=float(both.max()),
            max_native_error=err,flips=flips,reversed=int(canonical.sum()),
            min_permutation_gap=float(np.abs(both[...,0]-both[...,1]).min()),
            score_change=float(np.max(abs(score-context.get('score',score)))),inner=0))
        context['score']=score;context['both']=both
        if verbose and (t==1 or not t%10):print('ITER',r,t,flips,err,flush=True)
        return score,fitted
    def allocate(*args):
        g,w,j,bound=vi._structured_allocation_update(*args)
        trace[-1]['inner']+=1
        # Each sweep updates q(C) from the first call, then refreshes (G,Z).
        if trace[-1]['inner']%2: context['counts_for_c']=j.sum(1)
        context['allocation']=g,w,j,args
        return g,w,j,bound
    def projection(d,w,fit0,base,parents,c):
        g,wa,j,args=context['allocation']
        check(np.array_equal(wa,w),'allocation')
        ell,logC,omega,avail,anchor=args
        # Conditional probabilities, including underflowed consensus groups.
        logits=logC+ell[:,:,None,:]
        b=np.exp(logits-logits.max(-1,keepdims=True));b/=b.sum(-1,keepdims=True)
        near(g.sum(-1),1.);near(w.sum(-1),1.)
        near(j,g[None,:,:,None]*b);near(w,j.sum(2))
        check(trace[-1]['inner']%2==0,'paired allocation calls')
        trace[-1]['inner']//=2
        C=context['counts_for_c']+np.eye(3)*2.5+.5
        near(logC, np.broadcast_to((vi._digamma(C)-vi._digamma(C.sum(-1))[:,:,None])[:,None,:,:],logC.shape))
        C/=C.sum(-1,keepdims=True)
        hg,hz=counts(g,w)
        m=trace[-1]
        m.update(min_hard_G=int(hg.min()),min_hard_Z=int(hz.min()),min_mass_G=float(g.sum(0).min()),min_mass_Z=float(w.sum(1).min()),
            anchor_abs=float(abs(anchor).max()) if anchor is not None else 0.)
        check(np.isfinite(C).all() and (g>=0).all() and (w>=0).all(),'allocation')
        traces.append((g.copy(),w.copy(),C.copy()))
        context['conditional']=b;context['base']=base
        prop=vi._update_parents(d,w,fit0,base,parents,c)
        context['prop']=prop
        return prop
    def fixed_diagnostic(y,q):
        if id(q) in factors:return factors[id(q)]
        return vh.variational_forward_backward(y,q)
    def forbidden(*a,**k):raise ValueError('unexpected child refresh')
    orig=vi.fit_variational_aec_st_hhmm
    space=dict(orig.__globals__,_local_child_updates=local,_structured_allocation_update=allocate,_update_parents=projection,
               variational_forward_backward=fixed_diagnostic,fit_local_child=forbidden)
    private=FunctionType(orig.__code__,space,orig.__name__,orig.__defaults__,orig.__closure__)
    out=private(data,available,cfg)
    for j in np.flatnonzero(reversed_labels):bank[j]=bank[j][::-1]
    check(before=={k:digest(v) for k,v in model.items()},'stage1 changed')
    after=untwist_check(bank,training,model)
    check(initial_digest==after,'unaligned posterior')
    check(len(trace)==out.n_iter and np.isfinite(out.raw_elbo_history).all(),'history')
    for a,m in enumerate(trace):
        for name in ['raw_elbo','global_delta','source_delta','correspondence_delta','parent_delta','parent_proposal_delta',
                     'allocation_inner_delta','global_label_changes','source_label_changes','relative_objective_delta','parent_step']:
            v=getattr(out,name+'_history')[a]
            m[name]=float(v) if np.isfinite(v) else None
        check(m['parent_step']==.5,'damping')
    near(out.correspondence_matrix,traces[-1][2])
    near(out.cluster_posterior_alpha,out.global_responsibilities.sum(0)+1/3)
    near(out.correspondence_posterior_alpha,context['counts_for_c']+.5+2.5*np.eye(3))
    near(out.allocation_inner_iterations_history,[x['inner'] for x in trace])
    for s,i,k in np.ndindex(4,72,3):
        f=out.candidate_child_posteriors[s][i][k];sel=bank[s*72+i][perms[-1][s,i,k]]
        check(f.posterior is sel.posterior and f.statistics is sel.statistics,'returned candidate')
    return dict(rep=r,result=out,constant=constant0,checksums_before=before,digest_before=initial_digest,digest_after=after,
        base=context['base'],initial_parents=context['initial_parents'],last_entering=context['entering'],
        last_counts_for_C=context['counts_for_c'],
        last_proposed=context['prop'],last_costs=context['both'],conditional=context['conditional'],
        permutations=np.stack(perms),trace=trace,trajectory=traces,KL_checks=klspot,
        original_labels_reversed=reversed_labels)
def run(r,perturb=False):
    if r!=1: check(read('checks/pilot.json')['passed'],'pilot')
    path=filename(r) if not perturb else 'checks/relabel01.pkl.gz'
    if (OUT/path).exists():
        saved=unpack(path)
        check(saved['rep']==r and saved['result'].n_iter==len(saved['trace']),'checkpoint')
        print('reuse',r,path,flush=True);return
    check(sha(frozen(r))==read(f'reuse/verified_{r:02d}.json')['sha256'],'posterior export')
    start=time.monotonic()
    a=fit(r,train(r),load_fixed(r),True,perturb)
    fit0=a['result'];a['elapsed']=time.monotonic()-start
    if not perturb:write(f'traces/rep{r:02d}.csv',a['trace'])
    pack(path,a)
    print('DONE',r,fit0.n_iter,fit0.converged,round(a['elapsed'],2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='relabel':run(1,True)
    else:
        a,b,n=map(int,sys.argv[1:])
        if n==1:
            for r in range(a,b+1):run(r)
        else:
            with ProcessPoolExecutor(n) as ex:list(ex.map(run,range(a,b+1)))
