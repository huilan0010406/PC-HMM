"""Secondary scoring of saved fits on an identical full independent test grid.

No model is fitted or altered. This endpoint and its paired mask contrasts were
registered before missingness experiments started; see reference/diagnostics/analysis_plan.json.
"""
import gzip
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from ..evaluation import predictive_log_likelihood_per_time, adjusted_rand_index
from ..model.variational_inference import _hash_array_collection
from ..model.inference import _normalize_data

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/diagnostics'


def validate_outputs():
    protocol=json.loads((OUT/'protocol.json').read_text())
    records={p.stem:json.loads(p.read_text()) for p in (OUT/'records').glob('*.json')}
    planned={t['id']:t for t in protocol['tasks']}
    errors=[]; warnings=[]; checked_states=0; effective_states=[]
    def check(ok,message):
        if not bool(ok):errors.append(message)
    def probability(a,axis,label):
        a=np.asarray(a)
        check(np.all(np.isfinite(a)) and np.all(a>=0),label+' invalid probability')
        check(np.allclose(a.sum(axis=axis),1,atol=1e-8),label+' not normalized')
    check(not(set(records)-set(planned)),'unplanned output records exist')
    for task_id,record in records.items():
        check(record.get('task_id')==task_id,task_id+' filename/record mismatch')
        if task_id in planned:
            check(all(record.get(k)==planned[task_id][k] for k in ['phase','name','rep']),task_id+' task metadata mismatch')
        if record['status']!='success':
            errors.append(task_id+' execution error retained');continue
        for metric,value in record.get('metrics',{}).items():
            if metric in ['global_ari','source_ari','test_pll','c_mae']:
                check(np.isfinite(value),task_id+' nonfinite '+metric)
        check(np.isfinite(record['runtime_seconds']) and record['runtime_seconds']>0,task_id+' invalid runtime')
        if record.get('method')=='VBHEM':continue
        state_path=OUT/'states'/(task_id+'.pkl.gz')
        check(state_path.exists(),task_id+' missing full state')
        if not state_path.exists():continue
        with gzip.open(state_path,'rb') as stream:state=pickle.load(stream)
        result=state['result'];checked_states+=1
        normalized,available,_=_normalize_data(state['scenario'].train_data)
        check(_hash_array_collection((normalized,available))==record['data_checksum'],task_id+' checkpoint data checksum mismatch')
        probability(result.global_responsibilities,1,task_id+' qG')
        probability(result.source_responsibilities[result.availability],1,task_id+' qZ observed')
        for source in result.source_models:
            for model in source:
                probability(model.initial,0,task_id+' initial')
                probability(model.transition,1,task_id+' transition')
                check(np.all(np.isfinite(model.means)),task_id+' nonfinite parent mean')
                check(np.all(np.isfinite(model.covariances)) and np.all(np.linalg.eigvalsh(model.covariances)>0),task_id+' invalid covariance')
        if hasattr(result,'correspondence_matrix') and result.correspondence_matrix is not None:
            probability(result.correspondence_matrix,2,task_id+' C')
            check(np.all(np.isfinite(result.joint_responsibilities)) and np.all(result.joint_responsibilities>=0),task_id+' invalid joint probabilities')
            check(np.allclose(result.joint_responsibilities.sum(axis=2)[result.availability],
                              result.source_responsibilities[result.availability],atol=1e-8),task_id+' inconsistent joint/source marginal')
            global_grid=np.broadcast_to(result.global_responsibilities,result.source_responsibilities.shape)
            check(np.allclose(result.joint_responsibilities.sum(axis=3)[result.availability],
                              global_grid[result.availability],atol=1e-8),task_id+' inconsistent joint/global marginal')
            for s,i in zip(*np.where(result.availability)):
                for candidate in result.candidate_child_posteriors[s][i]:
                    check(candidate is not None,task_id+' missing conditional child factor')
                    if candidate is None:continue
                    p=candidate.posterior
                    check(np.all(p.initial_alpha>0) and np.all(p.transition_alpha>0) and np.all(p.beta>0),task_id+' improper child parameters')
                    check(np.all(p.degrees>p.dimension-1) and np.all(np.linalg.eigvalsh(p.wishart_scale)>0),task_id+' improper child precision')
    timing_checks=[]
    for task in protocol['tasks']:
        if task.get('method')!='VBHEM':continue
        record=records.get(task['id'])
        if not record or record['status']!='success':continue
        input_path=OUT/'matlab_inputs'/(task['id']+'.json')
        output_path=OUT/'matlab_outputs'/(task['id']+'.json')
        check(input_path.exists() and output_path.exists(),task['id']+' missing MATLAB input/output')
        if not(input_path.exists() and output_path.exists()):continue
        payload=json.loads(input_path.read_text()); fitted=json.loads(output_path.read_text())
        data=[[None for _ in range(payload['n_subjects'])] for _ in range(payload['n_sources'])]
        for row in payload['trials']:data[row['source']][row['subject']]=np.asarray(row['observations'])
        normalized,available,_=_normalize_data(data)
        data_hash=_hash_array_collection((normalized,available))
        base=task['name'].removesuffix('_VBHEM')
        method_hashes={method:records.get(f"timing__{base}_{method}__{task['rep']:03d}",{}).get('data_checksum')
                       for method in ['PC-HMM','BCC-HMM']}
        check(all(value==data_hash for value in method_hashes.values()),task['id']+' timing datasets differ')
        check(fitted.get('final_estimator')=='vbhem_cocluster',task['id']+' wrong final MATLAB estimator')
        check(fitted.get('individual_trials')==100 and fitted.get('vbhem_trials')==50,task['id']+' initialization budgets differ')
        probability(fitted['global_responsibilities'],1,task['id']+' MATLAB qG')
        for model in fitted['models']:
            probability(np.atleast_1d(model['initial']),0,task['id']+' MATLAB initial')
            probability(np.atleast_2d(model['transition']),1,task['id']+' MATLAB transition')
            model_states=model['states']
            if isinstance(model_states,dict):model_states=[model_states]
            check(len(model_states)==model['n_states'],task['id']+' MATLAB model state count mismatch')
            for state in model_states:
                check(np.all(np.isfinite(state['mean'])),task['id']+' invalid MATLAB mean')
                covariance=np.asarray(state['covariance'])
                check(np.all(np.isfinite(covariance)) and np.all(np.linalg.eigvalsh(covariance)>0),task['id']+' invalid MATLAB covariance')
        timing_checks.append({'task':task['id'],'data_checksum':data_hash,'paired':all(v==data_hash for v in method_hashes.values())})
        state_counts=np.asarray(fitted['fitted_group_state_counts'])
        check(state_counts.shape==(payload['n_sources'],payload['n_clusters']),task['id']+' MATLAB state-count shape mismatch')
        check(np.all(state_counts>=1) and np.all(state_counts<=payload['n_states']),task['id']+' MATLAB state counts invalid')
        effective_states.append({'task':task['id'],'requested_group_state_count':fitted.get('requested_group_state_count'),
                                 'fitted_group_state_counts':fitted.get('fitted_group_state_counts'),
                                 'pruned_group_states':int(np.sum(payload['n_states']-state_counts))})
    original_changes=[name for name,value in protocol['protected_hashes'].items()
                      if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value]
    check(not original_changes,'protected original inputs changed')
    frozen_source_changes=[name for name,value in protocol['source_sha256'].items()
                           if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value]
    check(not frozen_source_changes,'frozen execution source files changed')
    complete=set(records)==set(planned)
    if complete:check(checked_states==204 and len(timing_checks)==12,'complete output inventory differs from plan')
    result={'complete':complete,'recorded':len(records),'planned':protocol['total_fits'],
            'checked_python_full_states':checked_states,'timing_pairing_checks':timing_checks,
            'matlab_effective_state_counts':effective_states,'protected_file_count':len(protocol['protected_hashes']),
            'protected_changes':original_changes,'errors':errors,'warnings':warnings,
            'frozen_source_changes':frozen_source_changes,
            'all_recorded_outputs_pass':not errors}
    (OUT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def main():
    scores=[]
    records={}
    for p in sorted((OUT/'records').glob('missing*.json')):
        record=json.loads(p.read_text())
        records[(record['name'],record['rep'])]=record
        if record['status']!='success':continue
        with gzip.open(OUT/'states'/(record['task_id']+'.pkl.gz'),'rb') as stream:
            state=pickle.load(stream)
        scenario,result=state['scenario'],state['result']
        all_cells=np.ones(result.availability.shape,dtype=bool)
        weights=np.einsum('ig,sgk->sik',result.global_responsibilities,result.correspondence_matrix)
        value=predictive_log_likelihood_per_time(scenario.test_data,result.source_models,weights,all_cells)
        scores.append({'task_id':record['task_id'],'name':record['name'],'rep':record['rep'],
                       'full_grid_parent_lpd':float(value),'test_data_checksum':_hash_array_collection(scenario.test_data),
                       'test_observations':sum(len(y) for source in scenario.test_data for y in source),
                       'test_cells':int(all_cells.sum())})
    for rep in sorted({r['rep'] for r in scores}):
        checksums={r['test_data_checksum'] for r in scores if r['rep']==rep}
        if len(checksums)!=1:raise RuntimeError('test evaluation grids differ across masks')
    lookup={(r['name'],r['rep']):r for r in scores}
    rng=np.random.default_rng(20261212)
    contrasts=[]
    for a,b in [('mcar40','mcar20'),('source40','mcar40'),('mnar40','mcar40')]:
        for metric in ['global_ari','full_grid_parent_lpd']:
            values=[]
            for rep in range(1,11):
                if (a,rep) not in lookup or (b,rep) not in lookup:continue
                if metric=='global_ari':
                    values.append(records[(a,rep)]['metrics'][metric]-records[(b,rep)]['metrics'][metric])
                else:values.append(lookup[(a,rep)][metric]-lookup[(b,rep)][metric])
            if not values:continue
            delta=np.asarray(values)
            bootstrap=rng.choice(delta,size=(20000,len(delta)),replace=True).mean(axis=1)
            contrasts.append({'comparison':a+' minus '+b,'metric':metric,'n':len(delta),
                'delta_mean':float(delta.mean()),'mcse':float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None,
                'ci95':np.quantile(bootstrap,[.025,.975]).tolist()})
    payload={'endpoint':'Parent-HMM mixture LPD on the identical independent complete test grid. No child posterior or parameter uncertainty integration.',
             'weights':'sum_g q(G_i=g) E_q[C_s,g,k]', 'extra_model_fits':0,
             'scoring_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'scores':scores,'paired_mask_contrasts':contrasts}
    (OUT/'missing_fixed_grid_prediction.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    initialization=[]
    for index in range(1,11):
        ids=[f'quality__restart{restart}__{index:03d}' for restart in [0,1]]
        if not all((OUT/'states'/(task+'.pkl.gz')).exists() for task in ids):continue
        states=[]
        for task in ids:
            with gzip.open(OUT/'states'/(task+'.pkl.gz'),'rb') as stream:
                states.append(pickle.load(stream))
        a,b=[s['result'] for s in states]
        if not np.array_equal(a.availability,b.availability):raise RuntimeError('initialization comparison data masks differ')
        source_agreement=np.mean([adjusted_rand_index(a.source_labels[s,a.availability[s]],b.source_labels[s,a.availability[s]])
                                  for s in range(a.availability.shape[0])])
        recs=[json.loads((OUT/'records'/(task+'.json')).read_text()) for task in ids]
        initialization.append({'case':index,'reference':recs[0]['reference'],
            'global_partition_ARI_between_initializations':adjusted_rand_index(a.global_labels,b.global_labels),
            'mean_source_partition_ARI_between_initializations':float(source_agreement),
            'metric_differences_alt_minus_original':{m:recs[1]['metrics'][m]-recs[0]['metrics'][m]
                for m in ['global_ari','source_ari','test_pll','c_mae']},
            'original_seed_reproduction_differences':recs[0]['archive_reproduction_delta']})
    (OUT/'quality_initialization_comparison.json').write_text(json.dumps(initialization,ensure_ascii=False,indent=2)+'\n')
    validation=validate_outputs()
    print(json.dumps({'fits_scored':len(scores),'contrasts':len(contrasts),'new_fits':0,
                      'validation_errors':len(validation['errors']),'complete':validation['complete']}))
    if validation['errors']:raise RuntimeError('output validation failed; see validation.json')


if __name__=='__main__':main()
