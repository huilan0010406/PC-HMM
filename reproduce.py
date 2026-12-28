"""Recompute manuscript summaries from the distributed records, without fitting."""
import argparse
import csv
from collections import defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from AEC_ST_HHMM.simulation import analyze_main_experiment as main
from AEC_ST_HHMM.simulation import analyze_nested_correspondence_ablation as nested
from AEC_ST_HHMM.simulation import analyze_dimension_scaling_supplement as dimension
from analysis.statistics import holm
from AEC_ST_HHMM.real_data.analyze_peter_formal_submission import _summary_rows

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
    counts = groups(rows, "method")
    for (method,), block in counts.items():
        target = {"PC-HMM": 897, "BCC-HMM": 894, "VBHEM with co-clustering": 900}
        require(vector(block, "converged").sum() == target[names[method]], "Stopping counts")
    emit("table1.csv", table)
    if full:
        main.run(SimpleNamespace(input=REF/"main/main_raw.csv", output_dir=OUT/"main",
                                 bootstrap_samples=200_000, seed=20260809, mcse_target=.01))
        for stem in ("main_paired_comparisons", "main_monte_carlo_summary"):
            compare(read(OUT/"main"/(stem+".csv")), "main/"+stem+".csv")
    print("Table 1   900 paired simulated datasets, 2,700 fits, 22 unevaluable SSKL entries")
    return {(r["scenario"], r["replication"]): r for r in rows if names[r["method"]] == "PC-HMM"}


def correspondence(primary, full):
    """Check paired training data and join each dataset to the shared configuration."""
    protocol = json.loads((REF/"nested/nested_correspondence_manifest.json").read_text())
    final = json.loads((REF/"nested/nested_correspondence_final_manifest.json").read_text())
    require(protocol["protocol_id"] == final["protocol_id"] and
            protocol["only_allowed_config_difference"] == "correspondence_mode", "Nested protocol")
    index = []
    for tag, labels, seed in (("nested_correspondence", nested.EXISTING_SCENARIOS, 20260908),
                              ("nested_truth", nested.TRUTHS, 20260909)):
        stem = "nested/results/" + tag
        rows = read(stem+"_replications.csv")
        nested.validate_rows(rows, labels)
        require(len(rows) == 4 * len(labels) * 300, tag)
        for (study, scenario, rep), block in groups(rows, "study", "scenario", "rep").items():
            require(len(block) == 4 and set(r["model"] for r in block) == set(protocol["models"]),
                    "Model set")
            if study == "existing":
                base = protocol["existing_base_seed"] + 10000*protocol["existing_scenarios"].index(scenario)
            else:
                require(study == "truth" and scenario in protocol["matched_truths"], "Nested study")
                base = protocol["truth_base_seed"]
            seed_value = base + int(rep)
            hashes = {r["data_checksum"] for r in block}
            require(len(hashes) == 1 and len(next(iter(hashes))) == 64 and all(
                int(r["seed"]) == int(r["fit_seed_checksum"]) == seed_value for r in block),
                "Dataset or fit seed mismatch")
            index.append(dict(study=study, scenario=scenario, rep=rep, seed=seed_value,
                              training_sha256=block[0]["data_checksum"],
                              protocol_id=protocol["protocol_id"]))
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
    require(len(index) == 2100, "Dataset index")
    emit("nested_datasets.csv", index)
    compare(index, "nested/dataset_index.csv")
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
            result = dict(**{k: ref[k] for k in key}, mae=mae.mean(), mcse=mae.std(ddof=1)/math.sqrt(len(block)))
            for metric in ("diagonal_mae", "offdiagonal_mae", "global_ari"):
                if metric+"_mean" in ref:
                    values = vector(block, metric)
                    result[metric] = values.mean()
                    result[metric+"_mcse"] = values.std(ddof=1)/math.sqrt(len(block))
                    close([result[metric], result[metric+"_mcse"]], [ref[metric+"_mean"], ref[metric+"_mcse"]])
            check.append(result)
        emit(tag+".csv", check)
    print("S3        Controlled-allocation MAE and Monte Carlo standard errors")


def dimensions(full):
    rows = read("dimension/dimension_misspecification_raw.csv")
    require(len(rows) == 150 and sum(r["converged"] in ("True", "1", "1.0") for r in rows) == 142,
            "Dimension stopping counts")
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
        summaries = []
        for (arm,), block in groups(rows, "arm").items():
            n, base = (30, 62020000) if phase == "mnar" else (20, 62010000)
            require(sorted((int(r["rep"]), int(r["seed"])) for r in block) ==
                    [(i, base+i) for i in range(4, 4+n)], "Matched seeds")
            result = dict(arm=arm, n=n)
            for key in ("consensus_ari", "source_ari", "test_lpd"):
                values = vector(block, key)
                result[key + "_mean"] = values.mean()
                result[key + "_sd"] = values.std(ddof=1)
            summaries.append(result)
        emit(phase + "_summary.csv", summaries)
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
                          sd_ari=vector(block,"global_ari").std(ddof=1),
                          mean_lpd=vector(block,"full_grid_parent_lpd").mean(),
                          sd_lpd=vector(block,"full_grid_parent_lpd").std(ddof=1)))
    emit("whole_sequence.csv", whole)
    signal = groups(read("supplement/archived_signal_diagnostics.csv"),"arm")
    checked = []
    for row in read("supplement/archived_signal_summary.csv"):
        block = signal[row["arm"],]
        delta = vector(block,"markov_lpd") - vector(block,"independent_time_marginal_lpd")
        close(delta.mean(), row["mean_delta"])
        checked.append(dict(arm=row["arm"], n=len(block), mean_delta=delta.mean(),
                            ari=vector(block,"consensus_ari").mean(), positive=int((delta>0).sum())))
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


def identifiability_example():
    """Numerical check of the three two-source factorizations in Appendix A.4."""
    cases = [([.5, .5], [.80, .20], [.80, .20]),
             ([.5, .5], [.90, .10], [.725, .275]),
             ([.4, .6], [.95, .20], [.80, .30])]
    out = []
    for i, (weights, first, second) in enumerate(cases, 1):
        a, b = (np.column_stack([col, 1 - np.array(col)]) for col in (first, second))
        require(min(abs(np.linalg.det(a)), abs(np.linalg.det(b))) > 0, "Singular matrix")
        joint = a.T @ np.diag(weights) @ b
        close(joint, [[.34, .16], [.16, .34]])
        out.append(dict(case=i, **dict(zip(("p11", "p12", "p21", "p22"), joint.ravel()))))
    emit("two_source_example.csv", out)


def supplemental_contrasts(full):
    """Keep the order of draws in the two archived diagnostic programs."""
    data = read("diagnostics/design_metrics.csv")
    blocks = groups(data, "group")
    require(len(data) == 160 and len(blocks) == 12, "Supplementary diagnostic cells")
    out = []
    rng = np.random.default_rng(20261211)
    for row in read("diagnostics/paired_contrasts.csv"):
        key, metric = row["group"], row["metric"]
        if key.startswith("signals/"):
            left, right = key.split("-minus-")
            a, b = blocks[left,], blocks["signals/" + right,]
            require([(r["rep"], r["seed"]) for r in a] ==
                    [(r["rep"], r["seed"]) for r in b], "Unpaired signal data")
            diff = vector(a, metric) - vector(b, metric)
        else:
            a = blocks[key,]
            diff = vector(a, metric) - vector(a, "baseline_" + metric)
        require(len(diff) == int(row["n"]), "Diagnostic pairs")
        close(diff.mean(), row["delta_mean"])
        result = dict(contrast=key, metric=metric, n=len(diff), delta=diff.mean())
        if full:
            means = rng.choice(diff, (20000, len(diff))).mean(axis=1)
            bounds = np.quantile(means, [.025, .975])
            close(bounds, [row["ci95_low"], row["ci95_high"]])
            result.update(low=bounds[0], high=bounds[1])
        out.append(result)
    emit("diagnostic_contrasts.csv", out)
    raw = read("missing/whole_sequence_missingness_per_rep.csv")
    by_id = {(r["condition"].lower(), int(r["rep"])): r for r in raw}
    require(len(raw) == len(by_id) == 40, "Missingness grid")
    for rep in range(1, 11):
        block = [r for (_, i), r in by_id.items() if i == rep]
        require(len(block) == 4 and len({r["test_data_checksum"] for r in block}) == 1
                and all(int(r["test_cells"]) == 288 and int(r["seed"]) == 62010000+rep
                        for r in block), "Unpaired fixed test grid")
    rng = np.random.default_rng(20261212)
    out = []
    for row in read("diagnostics/missing_fixed_grid_contrasts.csv"):
        a, b = row["comparison"].split(" minus ")
        field = row["metric"]
        diff = np.array([float(by_id[a, i][field])-float(by_id[b, i][field])
                         for i in range(1, 11)])
        close(diff.mean(), row["delta_mean"])
        result = dict(contrast=row["comparison"], metric=field, n=len(diff), delta=diff.mean())
        if full:
            bounds = np.quantile(rng.choice(diff, (20000, len(diff))).mean(axis=1), [.025, .975])
            close(bounds, [row["ci95_low"], row["ci95_high"]])
            result.update(low=bounds[0], high=bounds[1])
        out.append(result)
    emit("fixed_grid_contrasts.csv", out)


def pooling_contrasts(full):
    """Use all 20 paired datasets and the original shared draw indices per study."""
    pooled = groups(read("pooling/pooling_by_dataset.csv"), "training_length", "method")
    joint = groups(read("joint/estimation_per_rep.csv"), "method")
    out = []

    def diff(x, y, field):
        left, right = [sorted(block, key=lambda r: int(r["rep"])) for block in (x, y)]
        for records in (left, right):
            require([(int(r["rep"]), int(r["seed"])) for r in records] ==
                    [(i, 62010000+i) for i in range(1, 21)], "Pair identifiers")
        return vector(left, field) - vector(right, field)

    def contrast(label, metric, differences, statistic, target, indices):
        value = statistic(differences)
        close(value, target[0])
        row = dict(comparison=label, metric=metric, estimate=value, n=len(differences))
        if full:
            bounds = np.quantile(statistic(differences[indices], axis=1), [.025, .975])
            close(bounds, target[1:])
            row.update(low=bounds[0], high=bounds[1])
        out.append(row)

    ix = np.random.default_rng(2026122204).integers(0, 20, size=(20000, 20)) if full else None
    for r in read("pooling/pooling_paired.csv"):
        length = r["training_length"]
        method = r["comparison"].split()[-1] + " pooling"
        left, right = pooled[length, "Partial pooling"], pooled[length, method]
        name = length + " " + r["comparison"]
        contrast(name, "child_sskl", diff(left, right, "mean_child_sskl"), np.median,
                 [r["median_delta_child_sskl"], r["sskl_ci_low"], r["sskl_ci_high"]], ix)
        contrast(name, "test_lpd", diff(left, right, "test_lpd"), np.mean,
                 [r["mean_delta_test_lpd"], r["lpd_ci_low"], r["lpd_ci_high"]], ix)
    ix = np.random.default_rng(271828).integers(0, 20, size=(20000, 20)) if full else None
    metrics = {"Consensus ARI": "global_ari", "Source ARI": "source_ari", "C MAE": "c_mae",
               "Parent SSKL": "source_sskl", "Test LPD": "test_pll"}
    for r in read("joint/estimation_paired.csv"):
        key = metrics[r["measure"]]
        values = diff(joint["Joint PC-HMM",], joint["Two-stage PC-HMM",], key)
        contrast("Joint minus two-stage", key, values, np.median if key == "source_sskl" else np.mean,
                 [r["joint_minus_two_stage"], r["ci_low"], r["ci_high"]], ix)
    emit("pooling_joint_contrasts.csv", out)


def appendix(full):
    identifiability_example()
    supplemental_contrasts(full)
    pooling_contrasts(full)
    runs = groups(read("diagnostics/timing_runs.csv"), "name")
    timings = []
    for r in read("diagnostics/comparative_timing.csv"):
        block = runs[r["condition_method"],]
        require(sorted(int(x["rep"]) for x in block) == [1, 2, 3], "Timing runs")
        seconds = vector(block, "runtime_seconds")
        close([np.median(seconds), seconds.min(), seconds.max()],
              [r["median_seconds"], r["min_seconds"], r["max_seconds"]])
        timings.append(dict(setting=r["condition_method"], median_seconds=np.median(seconds)))
    require(len(timings) == len(runs) == 12, "Timing design")
    emit("timing.csv", timings)
    init = json.loads((REF/"diagnostics/quality_initialization_comparison.json").read_text())
    audit = json.loads((REF/"diagnostics/quality_audit_summary.json").read_text())
    require(len(init) == 10 and len(audit) == 20, "Initialization pairs")
    require(all(r["finalization"]["parent_hash_unchanged"] and
                r["finalization"]["global_label_changes"] == r["finalization"]["source_label_changes"] == 0
                for r in audit), "Final update labels")
    emit("finalization.csv", [dict(
        min_ari=min(r["global_partition_ARI_between_initializations"] for r in init),
        min_source_ari=min(r["mean_source_partition_ARI_between_initializations"] for r in init),
        max_change=max(r["finalization"]["max_qG_change"] for r in audit),
        max_lpd=max(abs(r["metrics"]["test_pll"]-r["refreshed_metrics"]["test_pll"]) for r in audit))])
    print("A.4, D    Two-source example, paired contrasts, final update and 36 timing records")


def eye():
    data = sorted(read("eye/paired_replication_results.csv"), key=lambda r: int(r["replication"]))
    require(len(data) == 10, "Expected ten paired splits")
    for i, row in enumerate(data):
        require([int(row[k]) for k in ("replication", "mask_seed", "fit_seed", "train_cells",
                                       "test_cells", "apc_converged", "matlab_converged")] ==
                [i + 1, 20260814 + i, 20260815 + i, 5849, 1462, 1, 1], "Split design")
    endpoints = _summary_rows(data)
    for row, previous in zip(endpoints, read("eye/endpoint_summary.csv")):
        require(row["endpoint"] == previous["endpoint"], "Endpoint order")
        for field in ("apc_mean", "matlab_vbhem_mean", "mean_difference"):
            close(row[field], previous[field])
        require(row["min_difference"] > .25, "LPD gain")
    emit("table3.csv", endpoints)
    pairs = groups(read("eye/label_stability_pairs.csv"), "comparison")
    stability = []
    for row in read("eye/label_stability_summary.csv"):
        key = row["comparison"].replace(" across masks"," within-method cross-mask").replace("Same-mask","same-mask")
        block = pairs[key,]
        ids = range(1, 11)
        expected = set(zip(ids, ids) if key.startswith("same-mask") else combinations(ids, 2))
        require(len(block) == len(expected) == int(row["n_pairs"]) and
                {(int(r["replication_a"]), int(r["replication_b"])) for r in block} == expected,
                "Incomplete or repeated stability pairs")
        ari = vector(block, "ari")
        stats = dict(zip(("min_ari", "q1_ari", "median_ari", "q3_ari", "max_ari"),
                         np.quantile(ari, [0, .25, .5, .75, 1])))
        stats["mean_ari"] = ari.mean()
        for k, v in stats.items():
            close(v, row[k])
        stability.append(dict(comparison=key, n=len(block), **stats))
    require(len(stability) == 3 and sum(map(len, pairs.values())) == 100, "ARI design")
    emit("partition_stability.csv", stability)
    scenes = read("eye/scene_preferences.csv")
    require([int(r["split"]) for r in scenes] == list(range(1, 11)), "Scene split IDs")
    counts = vector(scenes, "different")
    close(vector(scenes, "tied"), np.zeros(10))
    close(counts + vector(scenes, "same"), np.full(10, 120))
    close(vector(scenes, "scenes"), np.full(10, 120))
    larger = (vector(scenes, "vehicle_tv") > vector(scenes, "animal_tv")).sum()
    require(counts[0] == 59 and larger == 8, "Scene summaries")
    emit("scene_summary.csv", [dict(first_different=counts[0], first_same=120-counts[0],
         first_vehicle_tv=scenes[0]["vehicle_tv"], first_animal_tv=scenes[0]["animal_tv"],
         vehicle_larger=larger, splits=len(counts), mean_different=counts.mean(),
         sd_different=counts.std(ddof=1), min_different=counts.min(), max_different=counts.max())])
    results = []
    for (n,), block in groups(read("eye/Table4_permutation_stability.csv"),"permutations").items():
        require(len(block) == 4 and len({r["field"] for r in block}) == 4, "Holm family")
        p = (vector(block,"exceedances")+1)/(int(n)+1)
        close(p, vector(block, "unadjusted_p"))
        adj = holm(list(p))
        # Independent step-down calculation, including exact ties.
        expected = [min(1., max(v * np.count_nonzero(p >= v) for v in p if v <= val)) for val in p]
        close(adj, expected)
        close(adj,vector(block,"holm_p"))
        for row, value, corrected in zip(block,p,adj):
            results.append(dict(permutations=n,outcome=row["field"],unadjusted=value,adjusted=corrected))
    require({int(r["permutations"]) for r in results} == {20000, 200000, 1000000},
            "Permutation budgets")
    emit("table4_from_counts.csv",results)
    main_tests = {r["outcome"]: r for r in results if int(r["permutations"]) == 20000}
    table4 = read("eye/Table4_corrected.csv")
    require(len(table4) == len(main_tests) == 4, "Table 4 design")
    for j, row in enumerate(table4):
        require([int(row[k]) for k in ("focused_n", "exploratory_n", "bootstrap_n", "permutations",
                                      "bootstrap_seed", "permutation_seed")] ==
                [27, 34, 20000, 20000, 20260900 + j, 20261000 + j], "Table 4 settings")
        tests = main_tests[row["field"]]
        close([row["unadjusted_p"], row["holm_p"]], [tests["unadjusted"], tests["adjusted"]])
        n, m = int(row["focused_n"]), int(row["exploratory_n"])
        sd = math.sqrt(((n-1)*float(row["focused_sd"])**2+(m-1)*float(row["exploratory_sd"])**2)/(n+m-2))
        close((float(row["exploratory_mean"])-float(row["focused_mean"]))/sd, row["cohen_d"])
    emit("table4.csv", table4)
    weighted = read("eye/Table4_soft_assignment_check.csv")
    require([r["field"] for r in weighted] == [r["field"] for r in table4], "Outcome order")
    for row, original in zip(weighted, table4):
        close(row["hard_difference"], original["difference"])
        change = abs(float(row["soft_difference"])/float(row["hard_difference"]) - 1) * 100
        close(change, row["absolute_relative_change_pct"])
        require(change < 5 and int(row["consistent_soft_splits"]) == 10
                and int(row["consistent_hard_splits"]) == 10, "Contrast stability")
        for mode in ("hard","soft"):
            close(float(row[mode+"_exploratory"])-float(row[mode+"_focused"]),row[mode+"_difference"])
    emit("table4_weighting.csv", weighted)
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
    appendix(args.full)
    eye()
    print("PASS. Results written to outputs/tables/")
