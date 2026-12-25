"""Restore one specified synthetic dataset. --fit opts in to an expensive fit."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import time

from AEC_ST_HHMM import fit_apc_hmm
from AEC_ST_HHMM.baselines import fit_bcc
from AEC_ST_HHMM.model.inference import _normalize_data
from AEC_ST_HHMM.model.variational_inference import _hash_array_collection
from AEC_ST_HHMM.simulation import run_nested_correspondence_ablation as ablation
from AEC_ST_HHMM.simulation.run_formal_experiments import _evaluate_fit
from AEC_ST_HHMM.simulation.submission_protocol import build_submission_config

ROOT = Path(__file__).resolve().parent


def restore(label, rep):
    existing = label in ablation.EXISTING_SCENARIOS
    base = "nested_correspondence" if existing else "nested_truth"
    source = ROOT/"reference/nested/results"/(base+"_replications.csv")
    with source.open(encoding="utf-8", newline="") as stream:
        archive = [r for r in csv.DictReader(stream) if r["scenario"]==label and int(r["rep"])==rep]
    if len(archive)!=4 or len({r["seed"] for r in archive})!=1:
        raise ValueError("Each setting requires the four paired source rows")
    seed = int(archive[0]["seed"])
    study = archive[0]["study"]
    scenario = ablation._make_scenario(study,label,seed,72,4,3,2,2)
    data,mask,_ = _normalize_data(scenario.train_data)
    digest = _hash_array_collection((data,mask))
    if {r["data_checksum"] for r in archive} != {digest}:
        raise RuntimeError("Training checksum mismatch. Check NumPy and platform before comparing fits.")
    return scenario, study, seed, digest


def run(args):
    if args.model == "BCC" and args.setting in ablation.TRUTHS:
        raise ValueError("BCC-HMM was used only in the three main settings")
    scenario, study, seed, digest = restore(args.setting,args.rep)
    print(f"Input matched {args.setting} replicate {args.rep}, seed {seed}, SHA-256 {digest}")
    if not args.fit:
        return
    output = ROOT/"outputs/refits"/f"{args.setting}_{args.rep:03d}_{args.model}.csv"
    if output.exists():
        raise FileExistsError(output)
    cfg = build_submission_config(seed)
    if args.model == "BCC":
        row = _evaluate_fit("main","BCC-HMM",fit_bcc,scenario,cfg,args.rep,seed)
    else:
        cfg = replace(cfg, correspondence_mode=args.model, correspondence_structure="full",
                      transfer_mode="adaptive")
        start = time.perf_counter()
        fit = fit_apc_hmm(scenario.train_data,cfg)
        row = ablation._success_row(study,args.setting,args.rep,seed,args.model,scenario,fit,
                                    time.perf_counter()-start)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting",choices=ablation.EXISTING_SCENARIOS+ablation.TRUTHS,
                        default="systematic_heterogeneity")
    parser.add_argument("--model",choices=ablation.MODELS+("BCC",),default="M3")
    parser.add_argument("--rep",type=int,default=1)
    parser.add_argument("--fit",action="store_true")
    opts = parser.parse_args()
    if not 1<=opts.rep<=300:
        parser.error("Use a replication number between 1 and 300")
    run(opts)
