"""Run individual supplementary designs, only fitting on explicit request."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from AEC_ST_HHMM.simulation import reviewer_revision_20261211 as design
from AEC_ST_HHMM.simulation import run_targeted_reviewer_experiments as experiments

ROOT = Path(__file__).resolve().parent
REF = ROOT/"reference"


def selected_tasks():
    tasks = json.loads((REF/"supplement/tasks.json").read_text())
    rows = {(p["scenario"],int(p["rep"])):p for p in design.archived_rows()
            if p["study"]=="existing" and p["model"]=="M3"}
    for t in tasks:
        row = rows[t["scenario"], t["rep"]]
        if t["seed"] != int(row["seed"]):
            raise ValueError("Mismatched simulation seed")
        yield t,row


def prepare_pooling(reps):
    """Restore only synthetic training inputs, checking exact source hashes."""
    out = ROOT/"outputs/pooling"
    for folder in ("inputs", "checks", "jobs", "pc", "vb"):
        (out/folder).mkdir(parents=True,exist_ok=True)
    for rep in range(1,reps+1):
        row = design.reference(rep)
        sc, _, _ = design.captured_scenario(row)
        train = [sc.train_data[s][i] for s in range(4) for i in range(72)]
        train_file = out/f"inputs/{rep:02d}.train"
        labels = out/f"inputs/{rep:02d}.z"
        np.concatenate(train).astype("<f8").tofile(train_file)
        sc.source_labels.astype("<i4").tofile(labels)
        meta = dict(seed=int(row["seed"]), lengths=list(map(len,train)),
                    train_file_sha256=design.digest(train_file),z_file_sha256=design.digest(labels))
        design.write_json(out/f"inputs/{rep:02d}.json",meta)
        print("Restored verified synthetic input",rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["plan","prepare-pooling","mnar","prior"])
    ap.add_argument("--rep",type=int,help="One original replicate number for mnar or prior")
    ap.add_argument("--fit",action="store_true",help="Run expensive fits for the selected arms.")
    args=ap.parse_args()
    if args.action=="prepare-pooling":
        if args.rep or args.fit:
            ap.error("prepare-pooling restores all 20 inputs without fitting")
        prepare_pooling(20)
    else:
        tasks = [(t,r) for t,r in selected_tasks() if args.action in ["plan",t["phase"]]
                 and (args.rep is None or args.rep==t["rep"])]
        if not tasks or (args.fit and args.action=="plan"):
            ap.error("Choose a matching phase and replication before fitting")
        for task,row in tasks:
            if not args.fit:
                print(task["phase"],task["arm"],task["rep"],task["seed"])
                continue
            target=experiments.record_path(task)
            if target.exists():
                raise FileExistsError(target)
            result=experiments.execute(task,row)
            print(result,flush=True)
            if result["status"]!="success":
                raise RuntimeError(f"Inspect retained failure record at {target}")
