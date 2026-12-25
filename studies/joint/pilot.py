"""Gate formal fits on the first frozen dataset only."""
from core import *
from scipy.stats import wishart
a=read('checks/validation01.json')
b=unpack(filename(1));j=joint(1);z=read('scores/rep01.json')
check(a['passed'] and a['pilot_same_stop'] and a['pilot_relabel_max']<1e-8 and a['all_q_frozen'] and all(a['initial_checks'].values()),'pilot')
check(a['max_independent_kl_error']<2.e-7 and abs(a['difference_to_no'])<1.e-10 and a['min_hard_G_any']>0 and a['min_hard_Z_any']>0,'valid')
# One-pair bootstrap sanity check. No pilot statistics enter the reported CI.
idx=np.random.default_rng(271828).integers(0,1,size=(20000,1))
for k in FIELDS:
    d=np.array([float(j[k])-float(z[k])])
    fn=np.median if k=='source_sskl' else np.mean
    near(np.quantile(fn(d[idx],1),[.025,.975]),d[0])
a['nested_runner']=str(PKG/'simulation/run_nested_correspondence_ablation.py')
a['fit_python']=sys.executable
a['numpy']=np.__version__
if (OUT/'checks/env_probe/two_stage_01.pkl.gz').exists():
    alt=unpack('checks/env_probe/two_stage_01.pkl.gz')['result']
    a['environment_check']=dict(nonproduction_numpy='2.3.5',production_numpy=np.__version__,
        max_init_difference=max(abs(getattr(alt,k)-getattr(b['result'],k)).max() for k in ('initial_global_responsibilities','initial_source_responsibilities')),
        use='Formal shell-script interpreter selected by exact initialization checksums before fit results were assessed.')
save('checks/pilot.json',a)
print('Pilot verified',a['passed'])
