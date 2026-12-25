"""Known-Z specialization of the formal PC-HMM M3 loop, no allocation model.
Invoke via python -B local_pc.py 1 1 1 (first,last,jobs).
"""
from common import *
from AEC_ST_HHMM.model import variational_inference as vi
from AEC_ST_HHMM.model import variational_hmm as vh
from AEC_ST_HHMM.model.inference import _normalize_data, _flatten_trials_with_cell_weights
from AEC_ST_HHMM.model.hmm_update import fit_hmm, update_hmm
from concurrent.futures import ProcessPoolExecutor

def init_models(data,w,c):
    # Keep the formal source initialization: 10 group EM updates then three
    # length-balanced refinement updates. All labels fixed before initialization.
    rng=np.random.default_rng(c.random_state)
    def balance(seqs):
        n=np.array([len(x) for x in seqs],float)
        return (np.exp(np.mean(np.log(n)))/n)**c.source_initialization_length_power
    base, parents=[],[]
    for s in range(4):
        b=[]; p=[]
        for k in range(3):
            trials=[t for i in np.flatnonzero(w[s,:,k]) for t in data[s][i]]
            h=fit_hmm(trials,c.n_states,rng,weights=balance(trials),
                      n_iter=c.initial_hmm_iterations,min_covar=c.min_covar)
            seqs,weights=_flatten_trials_with_cell_weights(data,w[s,:,k],source_index=s)
            for _ in range(c.source_initialization_rounds):
                h,_=update_hmm(seqs,h,weights=np.array(weights)*balance(seqs),min_covar=c.min_covar)
            a=c.parent_prior_strength
            b.append(vh.posterior_from_model(h,a,a,c.min_covar))
            p.append(vh.posterior_from_model(h,max(4.*a,2.),max(2.*a,1.),c.min_covar))
        base.append(b); parents.append(p)
    return base,parents

def fit_fixed(train,z,c,progress):
    data,avail,_=_normalize_data(train)
    check(avail.all() and np.array_equal(avail.shape,[4,72]),'grid')
    check(not c.parent_update_adaptive and c.cross_source_parent_strength==0 and not c.variational_dynamic_alignment,'config')
    w=np.eye(c.n_clusters)[z]
    w.setflags(write=False)
    expected=hashlib.sha256(w.tobytes()).hexdigest()
    def fixed():
        check(not w.flags.writeable and np.array_equal(w,np.eye(3)[z]),'responsibilities changed')
        return hashlib.sha256(w.tobytes()).hexdigest()
    check(fixed()==expected,'z')
    base,parents=init_models(data,w,c)
    initial=parents
    history=[]
    patience=0
    for it in range(1,c.max_iter+1):
        check(fixed()==expected,'z')
        candidates=[[[None]*3 for i in range(72)] for s in range(4)]
        evidence=np.empty(z.shape)
        for s,i in np.ndindex(z.shape):
            k=z[s,i]
            prior=vh.child_prior_from_parent(parents[s][k],c.child_parent_strength,c.min_covar)
            child=vh.fit_local_child(data[s][i],prior,c.local_variational_iterations,c.min_covar)
            candidates[s][i][k]=child
            evidence[s,i]=child.evidence_lower_bound
        prop=vi._update_parents(data,w,candidates,base,parents,c)
        rawdelta=vi._parent_parameter_delta(parents,prop,c.min_covar)
        rms,p99=vi._parent_proposal_block_summary(parents,prop,c.min_covar)
        applied=vi._blend_parent_posteriors(parents,prop,c.parent_update_learning_rate)
        delta=vi._parent_parameter_delta(parents,applied,c.min_covar)
        # Same staging as _variational_bound: local evidence at entering parents,
        # parent KL at damped parents. There are no assignment/transfer terms.
        penalty=sum(vh.kl_divergence(applied[s][k],base[s][k]) for s,k in np.ndindex(4,3))
        raw=float(evidence.sum()-penalty)
        prev=history[-1]['objective'] if history else None
        change=abs(raw-prev)/(1+abs(prev)) if prev is not None else None
        check(np.isfinite([raw,delta,rawdelta,*rms.values(),*p99.values()]).all(),'nonfinite')
        passed=(it>=c.min_iter and change is not None and change<c.objective_tolerance
            and delta<c.parent_tolerance and max(rms.values())<c.parent_proposal_rms_tolerance
            and max(p99.values())<c.parent_proposal_p99_tolerance
            and (c.parent_proposal_tolerance is None or rawdelta<c.parent_proposal_tolerance))
        patience=patience+1 if passed else 0
        history.append(dict(iteration=it,objective=raw,evidence_sum=evidence.sum(),penalty=penalty,
            change=change,parent_delta=delta,proposal_delta=rawdelta,rms=rms,p99=p99,
            passed=bool(passed),patience=patience,w_checksum=fixed()))
        progress(history[-1])
        if patience>=c.convergence_patience or it==c.max_iter:
            # Exactly the formal returned combination: last local update and
            # its subsequently damped parents, without a further local refresh.
            children=[[candidates[s][i][z[s,i]] for i in range(72)] for s in range(4)]
            return dict(children=children,parents=applied,entering_parents=parents,
                proposal=prop,initial_parents=initial,base=base,w=w,history=history,
                converged=patience>=c.convergence_patience,config=asdict(c))
        parents=applied

def run(r):
    t=time.monotonic()
    train,z,seed=get_train(r)
    c=config(seed)
    path=OUT/('pc/rep%02d.pkl.gz'%r)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        print('Existing checkpoint',r,flush=True)
        return
    def progress(row):
        if row['iteration']==1 or row['iteration']%5==0:
            print('PC',r,'iteration',row['iteration'],'delta %.6g'%row['parent_delta'],
                  'elapsed %.1f'%(time.monotonic()-t),flush=True)
        jsonwrite('pc/progress%02d.json'%r,row)
    state=fit_fixed(train,z,c,progress)
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wb',compresslevel=2) as f: pickle.dump(state,f,protocol=5)
    tmp.replace(path)
    jsonwrite('pc/history%02d.json'%r,state['history'])
    print('DONE PC',r,len(state['history']),state['converged'],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    first,last,workers=map(int,sys.argv[1:])
    if first>1: check(readjson('checks/pilot.json')['passed'],'pilot')
    with ProcessPoolExecutor(workers) as ex: list(ex.map(run,range(first,last+1)))
