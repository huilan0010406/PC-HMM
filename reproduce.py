"""Recompute manuscript summaries from the distributed records, without fitting."""
import argparse
import csv
from collections import defaultdict
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from AEC_ST_HHMM.simulation import analyze_main_experiment as main
from AEC_ST_HHMM.simulation import analyze_nested_correspondence_ablation as nested
from AEC_ST_HHMM.simulation import analyze_dimension_scaling_supplement as dimension
from analysis.statistics import holm

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
OUT = ROOT / "outputs" / "tables"


def require(test, message):
    if not test:
        raise ValueError(message)


def read(name):
    with (REF / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def emit(name, rows):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float),
                               atol=2e-12, rtol=2e-12, equal_nan=True)


def compare(actual, filename):
    expected = read(filename)
    require(len(expected) == len(actual), f"Unexpected row count in {filename}")
    for i, (l, r) in enumerate(zip(actual, expected), 1):
        for key in r:
            if str(l[key]) == r[key]:
                continue
            try:
                close(float(l[key]), float(r[key]))
            except (ValueError, AssertionError) as exc:
                raise ValueError(f"{filename}, row {i}, field {key}: {l[key]} vs {r[key]}") from exc


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def vector(rows, field):
    return np.array([float(r[field]) for r in rows])


def main_results(full):
    rows = read("main/main_raw.csv")
    require(main.validate_design(rows) == 300 and len(rows) == 2700, "Main design")
    names = {"Full-C AEC-ST-HHMM": "PC-HMM", "BCC-HMM": "BCC-HMM",
             "EMHMM with co-clustering": "VBHEM with co-clustering"}
    table = []
    for (scenario, key), block in groups(rows, "scenario", "method").items():
        r = dict(scenario=scenario, method=names[key], n=len(block))
        for metric in ["global_ari", "mean_source_ari", "test_pll"]:
            v = vector(block, metric)
            require(np.isfinite(v).all(), metric)
            r[metric + "_mean"] = v.mean()
            r[metric + "_sd"] = v.std(ddof=1)
        v = vector(block, "source_sskl")
        v = v[np.isfinite(v)]
        r["sskl_n"] = len(v)
        r["sskl_q1"], r["sskl_median"], r["sskl_q3"] = np.quantile(v, [.25, .5, .75])
        table.append(r)
    require(sum(300-r["sskl_n"] for r in table) == 22, "SSKL exclusions")
    emit("table1.csv", table)
    if full:
        main.run(SimpleNamespace(input=REF/"main/main_raw.csv", output_dir=OUT/"main",
                                 bootstrap_samples=200_000, seed=20260809, mcse_target=.01))
        for stem in ("main_paired_comparisons", "main_monte_carlo_summary"):
            compare(read(OUT/"main"/(stem+".csv")), "main/"+stem+".csv")
    print("Table 1   900 paired simulated datasets, 2,700 fits, 22 unevaluable SSKL entries")
    return {(r["scenario"], r["replication"]): r for r in rows if names[r["method"]] == "PC-HMM"}


def correspondence(primary, full):
    for tag, labels, seed in (("nested_correspondence", nested.EXISTING_SCENARIOS, 20260908),
                              ("nested_truth", nested.TRUTHS, 20260909)):
        stem = "nested/results/" + tag
        rows = read(stem+"_replications.csv")
        nested.validate_rows(rows, labels)
        require(len(rows) == 4 * len(labels) * 300, tag)
        for row in rows:
            if tag == "nested_correspondence" and row["model"] == "M3":
                other = primary[row["scenario"], row["rep"]]
                require(row["seed"] == other["seed"], "M3 pairing")
                for a,b in (("global_ari","global_ari"), ("source_ari","mean_source_ari"),
                            ("test_pll","test_pll"), ("source_sskl","source_sskl")):
                    close(row[a], other[b])
        summary = nested.summarize(rows, labels)
        compare(summary, stem+"_summary.csv")
        emit(tag+"_summary.csv", summary)
        if full:
            pairs = nested.paired_contrasts(rows, labels, 200_000, seed)
            compare(pairs, stem+"_paired_contrasts.csv")
            emit(tag+"_paired_contrasts.csv", pairs)
    print("S1-S2     8,400 fits, 28 model-by-setting summaries, M3 linked to Table 1")
    for tag in ["known_GZ_conjugate", "known_Z_latent_G"]:
        raw = read("controlled/"+tag+"_replications.csv")
        key = ["model"] if tag == "known_GZ_conjugate" else ["estimator", "model"]
        lookup = groups(raw, *key)
        check = []
        for ref in read("controlled/"+tag+"_summary.csv"):
            block = lookup[tuple(ref[k] for k in key)]
            require(len(block) == int(ref["n"]) == 300, "Controlled allocation design")
            mae = vector(block, "overall_mae")
            close(mae.mean(), ref["overall_mae_mean"])
            close(mae.std(ddof=1)/math.sqrt(len(block)), ref["overall_mae_mcse"])
            check.append({**{k:ref[k] for k in key}, "mae":mae.mean(), "mcse":mae.std(ddof=1)/math.sqrt(len(block))})
        emit(tag+".csv", check)
    print("S3        Controlled-allocation MAE and Monte Carlo standard errors")


def dimensions(full):
    rows = read("dimension/dimension_misspecification_raw.csv")
    scale = read("dimension/computational_scaling_raw.csv")
    for check in [dimension._validate_dimension(rows), dimension._validate_scaling(scale)]:
        require(check["status"] == "PASS", str(check))
    for key, values in [("dimension_misspecification_summary", dimension._dimension_summary(rows)),
                        ("computational_scaling_summary", dimension._scaling_summary(scale))]:
        compare(values, "dimension/artifacts/"+key+".csv")
        emit(key+".csv", values)
    if full:
        delta = dimension._paired_dimension_contrasts(rows)
        compare(delta, "dimension/artifacts/dimension_misspecification_paired_contrasts.csv")
        emit("dimension_misspecification_paired_contrasts.csv", delta)
    print("Table 2   Dimension and computational scaling summaries")


def supplement():
    for phase in ("mnar", "prior"):
        prefix = "supplement/"+phase+"/"
        rows = read(prefix+"replicates.csv")
        lookup = {(r["arm"], r["rep"]): r for r in rows}
        require(len(lookup) == len(rows), phase)
        paired = []
        for row in read(prefix+"paired_differences.csv"):
            a, b, field = (row[k] for k in ("arm","reference","metric"))
            values = [float(r[field]) - float(lookup[b, rep][field])
                      for (arm,rep),r in lookup.items() if arm == a]
            require(len(values)==int(row["n"]), "Incomplete comparison")
            close(np.median(values), row["median_difference"])
            paired.append(dict(arm=a, reference=b, metric=field, n=len(values),
                               median_difference=np.median(values)))
        emit(phase+"_paired.csv", paired)
    whole = []
    data = read("missing/whole_sequence_missingness_per_rep.csv")
    for (condition,), block in groups(data,"condition").items():
        whole.append(dict(condition=condition, n=len(block), mean_ari=vector(block,"global_ari").mean(),
                          mean_lpd=vector(block,"full_grid_parent_lpd").mean()))
    emit("whole_sequence.csv", whole)
    signal = groups(read("supplement/archived_signal_diagnostics.csv"),"arm")
    checked = []
    for row in read("supplement/archived_signal_summary.csv"):
        block = signal[row["arm"],]
        delta = vector(block,"markov_lpd") - vector(block,"independent_time_marginal_lpd")
        close(delta.mean(), row["mean_delta"])
        checked.append(dict(arm=row["arm"], n=len(block), mean_delta=delta.mean()))
    emit("signal.csv", checked)
    pooling = groups(read("pooling/pooling_by_dataset.csv"), "training_length","method")
    check = []
    for row in read("pooling/pooling_summary.csv"):
        key = (row["training_length"], row["method"])
        block = pooling[key]
        require(len(block) == 20, "Pooling design")
        cost = np.median(vector(block, "mean_child_sskl"))
        density = vector(block, "test_lpd").mean()
        close([cost,density],[row["median_child_sskl"],row["mean_test_lpd"]])
        check.append(dict(length=key[0], method=key[1], median_child_sskl=cost, mean_lpd=density))
    emit("pooling.csv", check)
    joint = groups(read("joint/estimation_per_rep.csv"),"method")
    check = []
    for row in read("joint/estimation_summary.csv"):
        block = joint[row["method"],]
        vals = {"method": row["method"]}
        for field in ("global_ari","source_ari","c_mae","source_sskl","test_pll"):
            v = vector(block,field)
            vals[field] = np.median(v) if field=="source_sskl" else v.mean()
            close(vals[field],row[field])
        check.append(vals)
    emit("two_stage_and_joint.csv",check)
    print("Appendix  Missingness, prior sensitivity, prediction signals, pooling and joint estimation")


def eye():
    data = read("eye/paired_replication_results.csv")
    require(len(data)==10, "Expected ten paired splits")
    check = []
    for i, row in enumerate(read("eye/endpoint_summary.csv")):
        key = ["participant_equal_lpd", "pooled_lpd"][i]
        x, y = (vector(data,prefix+key) for prefix in ["apc_","matlab_"])
        delta = x-y
        close(delta, vector(data,row["endpoint"]+"_difference"))
        rng = np.random.RandomState(20260825+i)
        means = rng.choice(delta, size=(200000,len(delta)),replace=True).mean(axis=1)
        lower,upper = np.percentile(means,[2.5,97.5])
        result = dict(apc_mean=x.mean(),apc_sd=x.std(ddof=1),matlab_vbhem_mean=y.mean(),
                      matlab_vbhem_sd=y.std(ddof=1),mean_difference=delta.mean(),ci_low=lower,ci_high=upper)
        for k, v in result.items():
            close(v,row[k])
        check.append(dict(endpoint=row["endpoint"], **result))
    emit("table3.csv",check)
    pairs = groups(read("eye/label_stability_pairs.csv"),"comparison")
    for row in read("eye/label_stability_summary.csv"):
        key = row["comparison"].replace(" across masks"," within-method cross-mask").replace("Same-mask","same-mask")
        ari = vector(pairs[key,],"ari")
        require(len(ari) == int(row["n_pairs"]), "Stability pairs")
        close([np.mean(ari), np.median(ari)], [row["mean_ari"],row["median_ari"]])
    results = []
    for (n,), block in groups(read("eye/Table4_permutation_stability.csv"),"permutations").items():
        require(len(block) == 4, "Holm family")
        p = (vector(block,"exceedances")+1)/(int(n)+1)
        adj = holm(list(p))
        close(adj,vector(block,"holm_p"))
        for row, value, corrected in zip(block,p,adj):
            results.append(dict(permutations=n,outcome=row["field"],unadjusted=value,adjusted=corrected))
    emit("table4_from_counts.csv",results)
    for row in read("eye/Table4_corrected.csv"):
        n, m = int(row["focused_n"]), int(row["exploratory_n"])
        sd = math.sqrt(((n-1)*float(row["focused_sd"])**2+(m-1)*float(row["exploratory_sd"])**2)/(n+m-2))
        close((float(row["exploratory_mean"])-float(row["focused_mean"]))/sd, row["cohen_d"])
    for row in read("eye/Table4_soft_assignment_check.csv"):
        for mode in ("hard","soft"):
            close(float(row[mode+"_exploratory"])-float(row[mode+"_focused"]),row[mode+"_difference"])
    print("Eye data  Table 3 from split summaries. Table 4 effects and Holm from aggregates only.")


def verify():
    manifest = ROOT / "SHA256SUMS"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ",1)
        path = ROOT / name
        require(ROOT in path.resolve().parents and path.is_file(), "Missing input "+name)
        require(hashlib.sha256(path.read_bytes()).hexdigest()==digest, "Changed file "+name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",help="Include the original paired simulation bootstrap procedures.")
    parser.add_argument("--verify",action="store_true",help="First verify SHA256SUMS for an unedited checkout.")
    args = parser.parse_args()
    if args.verify:
        verify()
    primary = main_results(args.full)
    correspondence(primary,args.full)
    dimensions(args.full)
    supplement()
    eye()
    print("PASS. Results written to outputs/tables/")
