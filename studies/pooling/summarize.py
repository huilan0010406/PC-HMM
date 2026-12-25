"""Dataset-level estimands and paired bootstrap. Never resample individual sequences."""
from common import *
from collections import Counter,defaultdict
import math

R=range(1,21)
COMPARISONS=('Partial − No','Partial − Full')
def agg(rep, length, grids, key='child_sskl'):
    rows=[]
    for j,m in enumerate(METHODS):
        a=[g[j] for g in grids]
        counts=sum(int(x['test_length']) for x in a)
        ll=math.fsum(float(x['test_log_density']) for x in a)
        kl=[float(x[key]) for x in a if x[key]!='']
        check(counts>0 and len(kl)>0,'denominators')
        rows.append(dict(rep=rep,seed=int(a[0]['seed']),training_length=length,method=m,
                 n_cells=len(a),n_sskl=len(kl),test_observations=counts,
                 mean_child_sskl=math.fsum(kl)/len(kl),
                 sum_test_log_density=ll,test_lpd=ll/counts))
    return rows

def diagnostics(grids,length):
    rows=[]
    for j,m in enumerate(METHODS):
        a=[g[j] for g in grids]
        # Full models repeat across cells and lengths. Partial stopping belongs to the joint fit.
        units={(x['rep'], x['fit_id'] if j!=2 else 0):x for x in a}
        unique=list(units.values())
        h=Counter(int(x['H']) for x in a)
        flags=Counter(x['stop_status'] for x in unique)
        count=lambda field:sum(x[field]=='True' for x in a)
        rows.append(dict(training_length=length,method=m,cells=len(a),valid_cells=count('valid'),
            valid_lpd=len(a),returned_H2=h[2],pruned_cells=len(a)-h[2],pruned_fraction=1-h[2]/len(a),
            low_occupancy_cells=sum(float(x['min_occupancy'])<.001 for x in a),
            active_H2=sum(x['active_states']=='2' for x in a),
            own_sskl_n=count('sskl_eligible'),own_sskl_fraction=count('sskl_eligible')/len(a),
            common_sskl_n=count('common_sskl'),common_sskl_fraction=count('common_sskl')/len(a),
            stop_unit=('individual HMM','group HMM','joint dataset')[j],unique_fits=len(unique),
            valid_fits=sum(x['valid']=='True' for x in unique),
            met_stop_fits=flags['tolerance']+flags['tolerance_at_limit'],
            met_before_cap=flags['tolerance'],met_at_cap=flags['tolerance_at_limit'],
            cap_unmet=flags['limit'],cap_unknown=flags['limit_threshold_ambiguous'],
            reached_cap_fits=sum(x['reached_cap']=='True' for x in unique),
            reached_cap_cells=count('reached_cap'),met_stop_cells=count('met_stop'),
            iterations_min=min(int(x['iterations']) for x in unique),
            iterations_median=float(np.median([int(x['iterations']) for x in unique])),
            iterations_max=max(int(x['iterations']) for x in unique),
            min_cov_eigenvalue=min(float(x['min_eigenvalue']) for x in a),
            min_t_scale_eigenvalue=min(float(x['min_t_scale_eigenvalue']) for x in a),
            plugin_floor_cells=count('plugin_floor_applied')))
    return rows

def build(grids,condition='primary'):
    by=[]; selected=[]
    for r in R:
        current=[g for g in grids if int(g[0]['rep'])==r]
        if condition=='both_states_active':
            current=[g for g in current if all(x['active_states']=='2' for x in g)]
        if condition=='before_all_caps':
            current=[g for g in current if all(x['reached_cap']=='False' for x in g)]
        if condition=='all_stopped':
            current=[g for g in current if all(x['met_stop']=='True' for x in g)]
        if not current: continue
        if not all(any(g[0]['train_length']==str(t) for g in current) for t in LENGTHS[:3]):
            raise ValueError('A filtered replicate lost a stratum')
        selected.append(r)
        for L in LENGTHS:
            a=[g for g in current if L=='Overall' or int(g[0]['train_length'])==L]
            by+=agg(r,L,a,'native_cov_sskl' if condition=='native_MATLAB_covariance' else 'child_sskl')
    return by,selected

def run():
    all_rows=[]; grids=[]; fits=[]
    for r in R:
        check(readjson(f'checks/score{r:02d}.json')['passed'],'score check')
        rows=readcsv(f'checks/cells{r:02d}.csv')
        fits.extend(readcsv(f'vb/rep{r:02d}.csv'))
        check(len(rows)==864,'grid')
        for t in range(288):
            g=rows[3*t:3*t+3]
            check([a['method'] for a in g]==list(METHODS),'methods')
            check(all((int(a['rep']),int(a['source']),int(a['subject']))==(r,1+t//72,1+t%72) for a in g),'keys')
            check(all(len({a[key] for a in g})==1 for key in ('train_length','test_length','true_group','common_sskl')),'pairing')
            grids.append(g)
        all_rows.extend(rows)
    writecsv('pooling_cells.csv',all_rows)
    writecsv('vbem_fits.csv',fits)
    diag=[]
    for L in LENGTHS: diag+=diagnostics([g for g in grids if L=='Overall' or int(g[0]['train_length'])==L],L)
    writecsv('pooling_diagnostics.csv',diag)
    pc=[]
    for rep in R:
        h=readjson(f'pc/history{rep:02d}.json')[-1]
        pc.append(dict(rep=rep,seed=62010000+rep,n_parent=12,n_child=288,iterations=h['iteration'],
             met_stop=h['patience']==5,consecutive_passes=h['patience'],last_objective=h['objective'],
             relative_change=h['change'],delta_applied=h['parent_delta'],rms_max=max(h['rms'].values()),
             p99_max=max(h['p99'].values()),w_checksum=h['w_checksum']))
    writecsv('pc_fits.csv',pc)
    ix=np.random.default_rng(BOOT_SEED).integers(0,20,size=(20000,20))
    np.save(OUT/'checks/paired_indices.npy',ix,allow_pickle=False)
    summary=[]; paired=[]; sensitivity=[]; trend=[]; detail=[]
    for condition in ('primary','both_states_active','before_all_caps','all_stopped','native_MATLAB_covariance'):
        by,reps=build(grids,condition)
        main=condition=='primary'
        if main:
            check(reps==list(R) and len(by)==240,'complete reps')
            writecsv('pooling_by_dataset.csv',by)
        cache={}
        for L in LENGTHS:
            block=[x for x in by if x['training_length']==L]
            costs=np.array([x['mean_child_sskl'] for x in block]).reshape(-1,3)
            lpd=np.array([x['test_lpd'] for x in block]).reshape(-1,3)
            cnt=sum(x['n_cells'] for x in block if x['method']==METHODS[0])
            if main:
                med=np.median(costs,axis=0)
                mean=np.mean(lpd,axis=0)
                sd=np.std(lpd,axis=0,ddof=1)
                for j,m in enumerate(METHODS):
                    summary.append(dict(training_length=L,method=m,datasets=len(reps),n_cells=cnt,
                         median_child_sskl=med[j],mean_test_lpd=mean[j],sd_test_lpd=sd[j],
                         best_sskl=bool(med[j]==min(med)),best_lpd=bool(mean[j]==max(mean))))
            for j,comparison in enumerate(COMPARISONS):
                a=costs[:,2]-costs[:,j]
                b=lpd[:,2]-lpd[:,j]
                kl=float(np.median(a)); ll=float(b.mean())
                # The paired sampling unit stays the dataset after matched filtering.
                check(reps==list(R),'filtered data lost paired replicate')
                boot_a=np.median(a[ix],axis=1); boot_b=b[ix].mean(axis=1)
                qa,qb=np.quantile(np.array([boot_a,boot_b]),[.025,.975],axis=1,method='linear').T
                sensitivity.append(dict(condition=condition,training_length=L,comparison=comparison,n_datasets=len(reps),
                     n_cells=cnt,median_delta_child_sskl=kl,mean_delta_test_lpd=ll,
                     sskl_ci_low=qa[0],sskl_ci_high=qa[1],lpd_ci_low=qb[0],lpd_ci_high=qb[1],
                     wins_child_sskl=int((a<0).sum()),wins_test_lpd=int((b>0).sum())))
                if not main: continue
                cache[L,j]=(kl,ll,boot_a,boot_b)
                paired.append(dict(training_length=L,comparison=comparison,n_datasets=20,
                    median_delta_child_sskl=kl,sskl_ci_low=qa[0],sskl_ci_high=qa[1],
                    mean_delta_test_lpd=ll,lpd_ci_low=qb[0],lpd_ci_high=qb[1],
                    wins_sskl=int(sum(a<0)),wins_lpd=int(sum(b>0)),
                    sskl_excludes_zero=bool(qa[0]*qa[1]>0),lpd_excludes_zero=bool(qb[0]*qb[1]>0),
                    bootstrap_replicates=len(ix),seed=BOOT_SEED))
                for r in R:
                    detail.append(dict(rep=r,training_length=L,comparison=comparison,
                                       delta_child_sskl=a[r-1],delta_test_lpd=b[r-1]))
        if main:
            for j,comparison in enumerate(COMPARISONS):
                for t,u in [(10,35),(10,100),(35,100)]:
                    k0,l0,b0,p0=cache[t,j]; k1,l1,b1,p1=cache[u,j]
                    q=np.quantile(b0-b1,[.025,.975]); p=np.quantile(p0-p1,[.025,.975])
                    trend.append(dict(comparison=comparison,contrast=f'T{t} minus T{u}',
                                 diff_of_sskl_medians=k0-k1,sskl_lo=q[0],sskl_hi=q[1],
                                 diff_of_lpd_means=l0-l1,lpd_lo=p[0],lpd_hi=p[1]))
    writecsv('pooling_summary.csv',summary)
    writecsv('pooling_paired.csv',paired)
    writecsv('pooling_paired_by_dataset.csv',detail)
    writecsv('sensitivity.csv',sensitivity)
    writecsv('exploratory_length_contrasts.csv',trend)
    print('Complete.',len(all_rows),'cell estimates,',len(summary),'summary and',len(paired),'paired rows.')
if __name__=='__main__': run()
