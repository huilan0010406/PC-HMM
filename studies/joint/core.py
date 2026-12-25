"""Experiment-local I/O. Fitting reads the train-only binary and independent fits."""
import os, sys, csv, io, json, hashlib, gzip, pickle, time
from pathlib import Path
from dataclasses import asdict, replace
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
PKG=ROOT/'AEC_ST_HHMM'
FIRST=ROOT/'outputs/pooling'
OUT=ROOT/'outputs/joint'
sys.path.insert(0,str(ROOT))
import numpy as np
from AEC_ST_HHMM.model import inference as engine, variational_inference as vi, variational_hmm as vh
from AEC_ST_HHMM.simulation import run_nested_correspondence_ablation as nested
from AEC_ST_HHMM.simulation import reviewer_revision_20261211 as rr
SCENE='systematic_heterogeneity'
NAMES=['Consensus ARI','Source ARI','C MAE','Parent SSKL','Test LPD']
FIELDS=['global_ari','source_ari','c_mae','source_sskl','test_pll']
DIR=[1,1,-1,-1,1]
METHODS=['Two-stage PC-HMM','Joint PC-HMM']
INIT=['data_checksum','parent_hmm_checksum','qG_checksum','q_source_checksum','initial_expected_C_checksum']
def check(x,msg):
    if not x: raise ValueError(msg)
def near(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=0.,atol=tol,equal_nan=False)
def sha(p): return hashlib.sha256((OUT/p).read_bytes()).hexdigest()
def digest(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p): return json.loads((OUT/p).read_text())
def rows(p):
    with (OUT/p).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def store(p,data):
    path=OUT/p
    check(OUT in path.resolve().parents,'output outside study')
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_bytes(data if isinstance(data,bytes) else data.encode('utf-8'))
    tmp.replace(path)
def save(p,obj):
    store(p,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist())+'\n')
def write(p,data):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data);store(p,f.getvalue())
def pack(p,data): store(p,gzip.compress(pickle.dumps(data,protocol=5),compresslevel=2,mtime=0))
def unpack(p):
    with gzip.open(OUT/p,'rb') as f: return pickle.load(f)
def npz(p,**kw):
    f=io.BytesIO();np.savez_compressed(f,**kw);store(p,f.getvalue())
def scenario(r):
    return rr.captured_scenario(rr.reference(r))[0]
def config(r):
    c=replace(rr.base_config(62010000+r),correspondence_mode='M3',correspondence_structure='full',transfer_mode='adaptive')
    c.validate()
    check(c.use_child_hmms and c.inference_method=='variational' and c.consensus_inference_mode=='joint' and
        (c.n_clusters,c.n_states,c.child_parent_strength,c.parent_prior_strength,c.parent_update_learning_rate,
         c.correspondence_prior_strength,c.correspondence_prior_diagonal,c.local_variational_iterations,
         c.allocation_inner_iterations,c.allocation_inner_tolerance,c.max_iter,c.consensus_anchor_decay_iterations)==
        (3,2,8,1,.5,4,.75,2,20,.0001,150,40),'formal protocol')
    return c
def train(r):
    # No labels, true parameters or test observations.
    p=FIRST/f'inputs/{r:02d}.train'
    meta=read(FIRST/f'inputs/{r:02d}.json')
    check(meta['seed']==62010000+r and sha(p)==meta['train_file_sha256'],'train')
    grid=np.split(np.fromfile(p,'<f8').reshape(-1,2),np.cumsum(meta['lengths'])[:-1])
    check(len(grid)==288 and all(len(x)==t for x,t in zip(grid,meta['lengths'])),'grid')
    return [grid[72*s:72*s+72] for s in range(4)]
def required(p): return {l[66:]:l[:64] for l in p.read_text().splitlines() if len(l)>65}
def filename(r):return f'checkpoints/two_stage_{r:02d}.pkl.gz'
def frozen(r):return f'stage1/independent_{r:02d}.npz'
def joint(r):return rr.reference(r)
def load_fixed(r):
    with np.load(OUT/frozen(r),allow_pickle=False) as z: return {k:z[k] for k in z.files}
def native(r,j):return FIRST/f'vb/rep{r:02d}/fit{j:03d}.mat'
def mat_seed(r,s):return 62010000+r+1000*(s+1)
if __name__=='__main__':
    for p in ['logs','reuse','checks','checkpoints','stage1','traces','scores']:
        (OUT/p).mkdir(parents=True,exist_ok=True)
