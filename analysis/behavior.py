"""Recompute Table 4 for an authorized local copy of the study workbooks."""
import argparse
import csv
from pathlib import Path
from statistics import NormalDist
import math

import numpy as np
import openpyxl
import pandas as pd

from analysis.statistics import bootstrap_effect_ci, cohen_d, permutation_p, holm
from analysis.orientation import orient


def require(cond, why):
    if not cond:
        raise ValueError(why)


def recognition(data, baseline):
    """Keep original workbook precision except where a surplus hit affected the score."""
    stimuli = set(pd.read_excel(data/"stimuli-info.xlsx").StimuliID.str.casefold())
    path = data / "metadata_original" / "SR-1002-1063_original.xlsx"
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        raw = list(book["SR-1002-1063"].iter_rows(min_row=3,values_only=True))
        processed = list(book["Sheet1"].iter_rows(min_row=2,values_only=True))
    finally:
        book.close()
    require(len(raw)==61*240 and len(stimuli)==120,"Unexpected raw study design")
    keys = [tuple(row[i] for i in (1,22,41,42,44,46)) for row in raw]
    mapped = [tuple(row[i] for i in (0,1,2,3,4,6)) for row in processed]
    require(len(set(keys))==len(raw) and len({(v[1],v[2],v[21]) for v in raw})==len(raw)
            and len({(v[1],v[46]) for v in raw})==len(raw),"Ambiguous raw trial keys")
    # Accept an exact one-to-one match or the uniquely verified extra occurrence.
    extra = len(mapped) == len(keys)+1
    if extra:
        require(mapped[:-1]==keys and processed[-1]==processed[-2] and processed[-1][9]=="hit",
                "Unexpected surplus record. Inspect the workbook before proceeding.")
    else:
        require(mapped==keys,"Raw and processed trial order differs")
    counts = {}
    for row in raw:
        person, key = row[1],row[41]
        require(key in (1,2,4,5),"Unknown response")
        old = row[46].casefold() in stimuli
        index = (0 if old else 2) + int(key in (1,5))
        counts.setdefault(person,[0,0,0,0])[index] += 1
    require(set(counts)==set(baseline), "Unmatched recognition IDs")
    scores = dict(baseline)
    z = NormalDist().inv_cdf
    for person,(h,m,f,c) in counts.items():
        require(h+m==f+c==120 and min(h,m,f,c)>0,"Unexpected denominator or boundary rate")
        corrected = z(h/120)-z(f/120)
        surplus = int(extra and person==mapped[-1][0])
        previous = z((h+surplus)/(120+surplus))-z(f/120)
        require(math.isclose(float(baseline[person]),previous,abs_tol=5.1e-10,rel_tol=0) or
                math.isclose(float(baseline[person]),corrected,abs_tol=5.1e-10,rel_tol=0),
                "Workbook and raw recognition scores disagree")
        if surplus:
            scores[person] = corrected
    return scores


def run(data, formal, permutations=20000):
    weights = orient(data,formal)
    frame = pd.read_excel(data/"metadata_original"/"AllData-original.xlsx")
    require(frame.Participant.is_unique and set(frame.Participant)==set(weights.index),
            "Unmatched or repeated behavioral IDs")
    frame = frame.set_index("Participant").loc[weights.index]
    ordered = ["FixAVG","SacDistanceAVG","SR_Dprime_overall","Flanker_Congruent_ACC"]
    frame[ordered[2]] = pd.Series(recognition(data,frame[ordered[2]].to_dict()))
    y = frame[ordered].to_numpy(float)
    w = weights.to_numpy(float)
    require(np.isfinite(y).all() and np.isfinite(w).all() and w.shape==(61,10) and
            w.min()>=0 and w.max()<=1,"Invalid input data")
    mean_weight = w.mean(axis=1)
    labels = mean_weight >= .5
    require(labels.sum()==34,"Unexpected group sizes")
    out = []
    for j, field in enumerate(ordered):
        factor = 100. if j==3 else 1.
        outcome = y[:,j]
        e, f = np.ascontiguousarray(outcome[labels]),np.ascontiguousarray(outcome[~labels])
        d = cohen_d(e,f)
        low,high = bootstrap_effect_ci(e,f,20260900+j)
        p = permutation_p(e,f,20261000+j,permutations)
        def soft(v):
            return np.average(outcome,weights=v)*factor, np.average(outcome,weights=1-v)*factor
        se,sf = soft(mean_weight)
        deltas = [a-b for a,b in (soft(v) for v in w.T)]
        split_labels = w.T >= .5
        require(all(mask.any() and (~mask).any() for mask in split_labels), "Empty split group")
        hard = [(outcome[mask].mean() - outcome[~mask].mean())*factor for mask in split_labels]
        out.append(dict(field=field,focused_mean=f.mean()*factor,focused_sd=f.std(ddof=1)*factor,
                        exploratory_mean=e.mean()*factor,exploratory_sd=e.std(ddof=1)*factor,
                        difference=(e.mean()-f.mean())*factor,cohen_d=d,ci_low=low,ci_high=high,
                        permutations=permutations,unadjusted_p=p,soft_exploratory=se,soft_focused=sf,
                        soft_difference=se-sf,consistent_soft_splits=sum(int(x*d>0) for x in deltas),
                        consistent_hard_splits=sum(int(x*d>0) for x in hard),
                        absolute_relative_change_pct=100*abs(abs((se-sf)/((e.mean()-f.mean())*factor))-1),
                        **{f"hard_split_{i+1:02d}": x for i,x in enumerate(hard)},
                        **{f"split_{i+1:02d}": x for i,x in enumerate(deltas)}))
    for row, adjusted in zip(out,holm([r["unadjusted_p"] for r in out])):
        row["holm_p"] = adjusted
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--formal", type=Path, required=True)
    ap.add_argument("--permutations",type=int,choices=[20000,200000,1000000],default=20000)
    ap.add_argument("--output",type=Path,default=Path("private/results/table4.csv"))
    args = ap.parse_args()
    results = run(args.data, args.formal, args.permutations)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print("Created aggregate results",args.output)
