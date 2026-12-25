"""Pre-specified dataset summaries and paired percentile intervals."""
from core import *
SEED=271828
B=20000
def source_rows():
    records=[];diagnostics=[];total=[];vbem=[]
    for r in range(1,21):
        z=read(f'checks/validation{r:02d}.json')
        check(z['passed'] and all(z['initial_checks'].values()) and z['all_q_frozen'],'verified')
        total.append(z)
        c=config(r)
        vbem.extend(rows(f'reuse/native_{r:02d}.csv'))
        for m,h in enumerate([read(f'scores/rep{r:02d}.json'),joint(r)]):
            g=np.array(json.loads(h['global_cluster_sizes']));w=np.array(json.loads(h['source_cluster_sizes']))
            check(g.sum()==72 and w.shape==(4,3) and (w.sum(1)==72).all(),'counts')
            stop=bool(int(h['converged']));it=int(h['iterations'])
            scores={k:float(h[k]) for k in FIELDS}
            check(np.isfinite(list(scores.values())).all() and (stop or it==150),'valid fit')
            record=dict(rep=r,seed=c.random_state,method=METHODS[m],**scores,
                 valid=True,met_stop=stop,iterations=it,reached_cap=it==150,sskl_evaluable=True,
                 K=c.n_clusters,H=c.n_states,D=2,kappa=c.child_parent_strength,lambda0=c.parent_prior_strength,
                 damping=c.parent_update_learning_rate,mode=c.correspondence_mode,prior_mass=c.correspondence_prior_strength,
                 prior_diag=c.correspondence_prior_diagonal,anchor=c.consensus_anchor_strength,
                 anchor_decay=c.consensus_anchor_decay_iterations,max_inner=c.allocation_inner_iterations,
                 inner_tol=c.allocation_inner_tolerance,max_outer=c.max_iter,
                 local_child_sweeps_per_iteration=2 if m else 0,states_pruned=0,empty_hard_G=int((g==0).sum()),
                 empty_hard_Z=int((w==0).sum()),smallest_consensus=int(g.min()),smallest_source=int(w.min()),
                 global_sizes=h['global_cluster_sizes'],source_sizes=h['source_cluster_sizes'],
                 source_ari_by_source=h['source_ari_by_source'],raw_stopping_value=float(h['final_objective']),
                 max_allocation_change=float(h['max_allocation_change']),inner_residual=float(h['inner_residual']),
                 parent_change=float(h['parent_change']),all_init_hashes_match=True,
                 training_checksum=h['data_checksum'],stage2_assignment_switches='' if m else z['total_switches'],
                 switches_last_five='' if m else z['final5_switches'],abs_lpd_vs_no='' if m else abs(z['difference_to_no']),
                 evidence='official M3 record, verified against refreshed Table 1' if m else 'new fit with fixed MATLAB posteriors')
            records.append(record)
            d={k:v for k,v in record.items() if k not in FIELDS+['source_ari_by_source','global_sizes','source_sizes','training_checksum']}
            for k in ['min_hard_G_any','min_hard_Z_any','min_soft_G_any','min_soft_Z_any','last_switch','min_KL','max_KL','min_kl_gap','per_cell_max','max_independent_kl_error','max_reference_kl_error','max_self_kl_error','min_parent_eigenvalue','last_stable','last_rms','last_p99','last_prop_rms','last_prop_p99','max_global_delta_change','max_source_delta_change','max_correspondence_delta_change','max_parent_delta_change','max_score_change_change']:
                d[k]='' if m else z[k]
            diagnostics.append(d)
    write('estimation_per_rep.csv',records);write('estimation_diagnostics.csv',diagnostics)
    write('reuse/stage1_models.csv',vbem)
    check(len(vbem)==5760 and len(records)==40,'counts')
    by=[]
    for m,name in enumerate(METHODS):
        rows0=records[m::2]
        ts=[x['iterations'] for x in rows0]
        by.append(dict(method=name,valid=len(rows0),met_stop=sum(x['met_stop'] for x in rows0),
              cap=ts.count(150),iterations_min=min(ts),iterations_median=float(np.median(ts)),iterations_max=max(ts),
              H=2,pruned=0,sskl_evaluable=len(rows0),empty_hard_groups=sum(x['empty_hard_G']+x['empty_hard_Z'] for x in rows0),
              min_final_G=min(x['smallest_consensus'] for x in rows0),min_final_Z=min(x['smallest_source'] for x in rows0),
              H_evidence='fixed H from nonpruning formal PC implementation' if m else 'checked all archived posterior shapes'))
    write('checks/method_diagnostics.csv',by)
    return records,total
def calc(delta,reps,saveidx):
    n=len(delta)
    ix=np.random.default_rng(SEED).integers(0,n,size=(B,n))
    if saveidx:
        np.save(OUT/'checks/bootstrap_indices.npy',ix,allow_pickle=False)
    out=[]
    for k,m in enumerate(NAMES):
        stat=np.median if k==3 else np.mean
        val=delta[:,k]
        b=stat(val[ix],axis=1)
        lo,hi=np.quantile(b,[.025,.975],method='linear')
        out.append(dict(measure=m,statistic='median' if k==3 else 'mean',joint_minus_two_stage=stat(val),
            ci_low=lo,ci_high=hi,n_pairs=n,better_joint=int((val*DIR[k]>0).sum()),better_two_stage=int((val*DIR[k]<0).sum()),
            ties=int((val==0).sum()),excludes_zero=bool(lo>0 or hi<0),bootstrap=B,seed=SEED,rep_ids=' '.join(map(str,reps))))
    return out
def summarize():
    records,checks=source_rows()
    v=np.array([[rec[k] for k in FIELDS] for rec in records]).reshape(20,2,5)
    first=v.mean(0);first[:,3]=np.median(v[:,:,3],0)
    sd=v.std(axis=0,ddof=1)
    summary=[]
    for m,name in enumerate(METHODS):
        obj=dict(method=name,n=20)
        for k,field in enumerate(FIELDS):
            obj[field]=first[m,k]
            if k!=3:obj[field+'_sd']=sd[m,k]
            obj[field+'_best']=bool(first[m,k]*DIR[k]==(first[:,k]*DIR[k]).max())
        summary.append(obj)
    write('estimation_summary.csv',summary)
    delta=v[:,1]-v[:,0];reps=np.arange(1,21)
    write('estimation_paired_by_rep.csv',[dict(rep=r,seed=62010000+r,**dict(zip(FIELDS,t))) for r,t in enumerate(delta,1)])
    paired=calc(delta,reps,True)
    write('estimation_paired.csv',paired)
    sensitivity=[]
    subsets={'both_met_stop':[a['met_stop'] and b['met_stop'] for a,b in zip(records[0::2],records[1::2])],
             'no_final5_switches':[z['final5_switches']==0 for z in checks]}
    affected={int(x['rep']) for x in rows('reuse/stage1_models.csv') if x['status'] not in ('tolerance','tolerance_at_limit')}
    subsets['stage1_all_met_stop']=[r not in affected for r in reps]
    subsets['all_stages_met_stop']=[r not in affected and subsets['both_met_stop'][r-1] for r in reps]
    for key,mask in subsets.items():
        if any(mask):
            for x in calc(delta[mask],reps[mask],False):sensitivity.append(dict(subset=key,**x))
    write('checks/stop_and_permutation_sensitivity.csv',sensitivity)
    jackknife=[]
    for omit in range(20):
        sub=np.delete(delta,omit,axis=0)
        t=sub.mean(0);t[3]=np.median(sub[:,3])
        jackknife.append(dict(omitted=omit+1,**dict(zip(FIELDS,t))))
    write('checks/leave_one_dataset_out.csv',jackknife)
    print('two methods',first,sd,'paired',[(t['joint_minus_two_stage'],t['ci_low'],t['ci_high']) for t in paired])
if __name__=='__main__':summarize()
