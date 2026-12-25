"""Read-only link to PC-HMM code. All experiment writes live under OUT."""
import sys, os, csv, json, hashlib, gzip, pickle, time, platform
from pathlib import Path
from dataclasses import asdict
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT/'AEC_ST_HHMM'
OUT = ROOT/'outputs/pooling'
sys.path.insert(0,str(ROOT))
import numpy as np
from AEC_ST_HHMM.simulation import reviewer_revision_20261211 as old
from AEC_ST_HHMM.model.variational_inference import _hash_array_collection
from AEC_ST_HHMM.model.inference import _normalize_data
PLAN = 'systematic_heterogeneity'
METHODS = ('No pooling','Full pooling','Partial pooling')
LENGTHS = (10,35,100,'Overall')
BOOT_SEED = 2026122204
def check(flag,msg):
    if not flag: raise RuntimeError(msg)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,text):
    path=OUT/path
    check(OUT in path.resolve().parents,'destination')
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_name('.'+path.name+'.tmp')
    t.write_text(text,encoding='utf-8')
    t.replace(path)
def jsonwrite(p,r):
    save(p,json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())+'\n')
def readjson(p):
    return json.loads((OUT/p).read_text())
def writecsv(p,rows):
    import io
    io1=io.StringIO()
    w=csv.DictWriter(io1,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    save(p,io1.getvalue())
def readcsv(p):
    with (OUT/p).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def archive(rep):
    return old.captured_scenario(old.reference(rep))[0]

def get_train(rep):
    meta=readjson('inputs/%02d.json'%rep)
    a=OUT/('inputs/%02d.train'%rep)
    b=OUT/('inputs/%02d.z'%rep)
    check(sha(a)==meta['train_file_sha256'] and sha(b)==meta['z_file_sha256'],'data')
    lengths=np.array(meta['lengths'])
    y=np.fromfile(a,'<f8').reshape(-1,2)
    grid=np.split(y,np.cumsum(lengths)[:-1])
    z=np.fromfile(b,'<i4').reshape(4,72)
    check(len(grid)==288 and all(len(y)==n for y,n in zip(grid,lengths)),'lengths')
    return [grid[72*s:72*(s+1)] for s in range(4)],z,meta['seed']
def config(seed):
    c=old.base_config(seed)
    check(c.use_child_hmms and (c.max_iter,c.local_variational_iterations,c.child_parent_strength,
          c.parent_prior_strength,c.parent_update_learning_rate)==(150,2,8.,1.,.5),'config')
    return c
