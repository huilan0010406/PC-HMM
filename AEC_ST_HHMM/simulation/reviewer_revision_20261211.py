"""Bounded, sequential reviewer experiments; frozen publication code is read only.

Run with python -m AEC_ST_HHMM.simulation.reviewer_revision_20261211 freeze|run|summarize.
The original return convention remains the scoring convention in formal supplements.
Fixed-parent finalization is a separately labelled diagnostic, never a replacement.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import continuous_scenarios as generators
from .generate_hmm_data import generate_hmm_sequence, sample_child_hmm
from .run_nested_correspondence_ablation import _make_scenario
from ..model.inference import AECSTHHMMConfig, _normalize_data, fit_aec_st_hhmm
from ..model.variational_inference import (
    _hash_array_collection, _local_child_updates, _structured_allocation_update,
)
from ..model.nested_correspondence import FullCorrespondence
from ..model.hmm_update import GaussianHMM
from ..evaluation import adjusted_rand_index, child_predictive_log_likelihood_per_time
from ..evaluation import correspondence_matrix_metrics, mean_source_sskl
from ..baselines.BCC import BCCConfig, fit_bcc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/diagnostics'
FORMAL = ROOT / 'reference/nested'
PHASES = ('quality', 'prior', 'hierarchy', 'missing', 'signals', 'timing')
METRICS = ('global_ari', 'source_ari', 'test_pll', 'c_mae')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True) + '\n')
    tmp.replace(path)


def dump_state(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(tmp, 'wb', compresslevel=2) as stream:
        pickle.dump(value, stream, protocol=5)
    tmp.replace(path)


def archived_rows():
    rows = []
    for filename in ('nested_correspondence_replications.csv', 'nested_truth_replications.csv'):
        with (FORMAL / 'results' / filename).open() as stream:
            rows.extend(csv.DictReader(stream))
    return rows


def reference(rep):
    return next(r for r in archived_rows() if r['study'] == 'existing'
                and r['scenario'] == 'systematic_heterogeneity'
                and r['model'] == 'M3' and int(r['rep']) == rep)


def base_config(seed):
    config = json.loads((FORMAL / 'nested_correspondence_manifest.json').read_text())['base_model_config']
    return AECSTHHMMConfig(**dict(config, correspondence_mode='M3', random_state=int(seed)))


def captured_scenario(row):
    """Capture true paths and RNG states without consuming any additional draws."""
    records = []
    original = generators.generate_hmm_sequence

    def capture(model, length, rng):
        state = copy.deepcopy(rng.bit_generator.state)
        observations, states = original(model, length, rng)
        records.append((states.copy(), state))
        return observations, states

    generators.generate_hmm_sequence = capture
    try:
        scenario = _make_scenario(row['study'], row['scenario'], int(row['seed']), 72, 4, 3, 2, 2)
    finally:
        generators.generate_hmm_sequence = original
    data, available, _ = _normalize_data(scenario.train_data)
    actual = _hash_array_collection((data, available))
    if actual != row['data_checksum']:
        raise RuntimeError('regenerated data do not match frozen training checksum')
    paths = np.empty(scenario.availability.shape, dtype=object)
    states = np.empty(scenario.availability.shape, dtype=object)
    cursor = 0
    for source, subject in zip(*np.where(scenario.availability)):
        paths[source, subject] = records[cursor][0]
        states[source, subject] = (records[cursor][1], records[cursor + 1][1])
        cursor += 2
    return scenario, paths, states


def mask_scenario(scenario, paths, mode, seed):
    clone = copy.deepcopy(scenario)
    sources, subjects = clone.availability.shape
    rate = .2 if mode == 'mcar20' else .4
    occupancy = np.asarray([[np.mean(paths[s, i] == 0) for i in range(subjects)]
                            for s in range(sources)])
    rng = np.random.default_rng(seed + 42000000)
    uniform = np.clip(rng.random((sources, subjects)), 1e-12, 1 - 1e-12)
    log_weight = np.zeros((sources, subjects))
    if mode == 'source40':
        log_weight += np.log(np.asarray([4., 2., 1., .5]))[:, None]
    if mode == 'mnar40':
        log_weight += 4 * (occupancy - .5)
    # Weighted sampling without replacement: fixed missing count, no empty subject.
    keys = np.log(-np.log(uniform)) - log_weight
    available = np.ones((sources, subjects), dtype=bool)
    target = round(rate * sources * subjects)
    removed = 0
    for flat in np.argsort(keys, axis=None):
        s, i = np.unravel_index(flat, available.shape)
        if available[:, i].sum() <= 1 or available[s].sum() <= 3:
            continue
        available[s, i] = False
        removed += 1
        if removed == target:
            break
    if removed != target:
        raise RuntimeError('missingness target infeasible')
    for s, i in zip(*np.where(~available)):
        clone.train_data[s][i] = None
    clone.availability = available
    return clone, {
        'mask_sha256': hashlib.sha256(available.tobytes()).hexdigest(),
        'target_missing_count': target, 'actual_missing_rate': float((~available).mean()),
        'source_missing_rates': (~available).mean(axis=1).tolist(),
        'min_observed_sources': int(available.sum(axis=0).min()),
        'state0_occupancy_missing': float(occupancy[~available].mean()),
        'state0_occupancy_observed': float(occupancy[available].mean()),
        'evaluation_scope': 'consensus ARI: all subjects; source ARI and child LPD: observed training cells only',
    }


def signal_scenario(base, condition, seed):
    """Paired signal DGP with common initial law and common random numbers.

    Three newly generated arms are needed: archived parents have group-specific
    initial distributions and cannot be the control for this question.
    """
    scenario = copy.deepcopy(base)
    sources, subjects = scenario.availability.shape
    for s in range(sources):
        common_means = np.mean([m.means for m in base.source_models[s]], axis=0)
        common_cov = np.mean([m.covariances for m in base.source_models[s]], axis=0)
        parents = []
        for k in range(3):
            persistence = (.60, .80, .95)[k] if condition != 'emission_only' else .80
            transition = np.asarray([[persistence, 1 - persistence], [1 - persistence, persistence]])
            means = common_means if condition == 'transition_only' else base.source_models[s][k].means
            cov = common_cov if condition == 'transition_only' else base.source_models[s][k].covariances
            parents.append(GaussianHMM(np.array([.5, .5]), transition, means.copy(), cov.copy()))
        scenario.source_models[s] = parents
        for i in range(subjects):
            parent = parents[int(scenario.source_labels[s, i])]
            code = seed + 73000000 + 1000 * s + 7 * i
            initial = np.random.default_rng(code).dirichlet(8 * parent.initial)
            rng_a = np.random.default_rng(code + 1)
            transition = np.vstack([rng_a.dirichlet(8 * row) for row in parent.transition])
            rng_e = np.random.default_rng(code + 2)
            means, covariances = [], []
            for h in range(2):
                means.append(rng_e.multivariate_normal(parent.means[h], parent.covariances[h] / 8))
                covariances.append(parent.covariances[h] * np.exp(rng_e.normal(0, .5)))
            child = GaussianHMM(initial, transition, np.asarray(means), np.asarray(covariances))
            scenario.child_models[s][i] = child
            scenario.train_data[s][i], _ = generate_hmm_sequence(child, int(base.train_lengths[s, i]), np.random.default_rng(code + 3))
            scenario.test_data[s][i], _ = generate_hmm_sequence(child, int(base.test_lengths[s, i]), np.random.default_rng(code + 4))
    return scenario


def fit_metrics(scenario, result):
    source = [adjusted_rand_index(scenario.source_labels[s, result.availability[s]],
                                 result.source_labels[s, result.availability[s]])
              for s in range(result.availability.shape[0])]
    out = dict(global_ari=adjusted_rand_index(scenario.global_labels, result.global_labels),
               source_ari=float(np.mean(source)), converged=bool(result.converged),
               iterations=int(result.n_iter))
    out['test_pll'] = child_predictive_log_likelihood_per_time(
        scenario.test_data, result.candidate_child_posteriors,
        result.source_responsibilities, result.availability)
    out['c_mae'] = correspondence_matrix_metrics(
        result.correspondence_matrix, scenario.true_correspondence_matrices,
        scenario.global_labels, result.global_labels, scenario.source_labels,
        result.source_labels, result.availability)['correspondence_mae']
    out['source_sskl'] = mean_source_sskl(result.source_models, scenario.source_models)
    return out


def finalize_fixed_parents(result, scenario):
    """Diagnostic only: same local rule, fixed parents, unanchored allocation block."""
    refreshed = copy.deepcopy(result)
    data, available, _ = _normalize_data(scenario.train_data)
    parent_hash = _hash_array_collection(refreshed.parent_posteriors)
    evidence, candidates = _local_child_updates(data, available, refreshed.parent_posteriors, result.config)
    s, n = available.shape
    factor = FullCorrespondence(s, result.config.n_clusters,
                                result.config.correspondence_prior_diagonal,
                                result.config.correspondence_prior_strength)
    factor.posterior_alpha = result.correspondence_posterior_alpha.copy()
    alpha = result.cluster_posterior_alpha.copy()
    qg = result.global_responsibilities.copy()
    qz = result.source_responsibilities.copy()
    residual = float('inf')
    for sweep in range(1, 201):
        old_qg, old_qz, old_c = qg.copy(), qz.copy(), factor.expected_C()
        qg, qz, joint, _ = _structured_allocation_update(evidence, factor.expected_log_C(available), alpha, available)
        alpha = result.config.cluster_concentration / result.config.n_clusters + qg.sum(axis=0)
        factor.update(joint, available)
        residual = max(float(np.max(np.abs(qg - old_qg))), float(np.max(np.abs(qz - old_qz))),
                       float(np.max(np.abs(factor.expected_C() - old_c))))
        if residual < result.config.allocation_inner_tolerance:
            break
    refreshed.global_responsibilities = qg
    refreshed.source_responsibilities = qz
    refreshed.joint_responsibilities = joint
    refreshed.cluster_posterior_alpha = alpha
    refreshed.correspondence_matrix = factor.expected_C()
    refreshed.correspondence_posterior_alpha = factor.posterior_alpha.copy()
    refreshed.local_evidence = evidence
    refreshed.candidate_child_posteriors = candidates
    refreshed.cluster_prior = alpha / alpha.sum()
    refreshed.source_posterior_alpha = np.vstack([
        result.config.source_concentration + qz[source, available[source]].sum(axis=0)
        for source in range(s)
    ])
    refreshed.source_priors = refreshed.source_posterior_alpha / refreshed.source_posterior_alpha.sum(axis=1, keepdims=True)
    refreshed.consensus_probability = np.where(available, np.trace(joint, axis1=2, axis2=3), np.nan)
    refreshed.correspondence_entry_variance = factor.entry_variance()
    for source, subject in zip(*np.where(available)):
        selected = int(np.argmax(qz[source, subject]))
        fitted = candidates[source][subject][selected]
        refreshed.child_posteriors[source][subject] = fitted.posterior
        refreshed.child_models[source][subject] = fitted.posterior.posterior_mean_model(result.config.min_covar)
    if _hash_array_collection(refreshed.parent_posteriors) != parent_hash:
        raise RuntimeError('diagnostic moved parents')
    return refreshed, {
        'sweeps': sweep, 'allocation_residual': residual,
        'allocation_tolerance_met': residual < result.config.allocation_inner_tolerance,
        'max_qG_change': float(np.max(np.abs(qg - result.global_responsibilities))),
        'max_qZ_change': float(np.max(np.abs(qz - result.source_responsibilities))),
        'max_C_change': float(np.max(np.abs(factor.expected_C() - result.correspondence_matrix))),
        'global_label_changes': int(np.sum(refreshed.global_labels != result.global_labels)),
        'source_label_changes': int(np.sum((refreshed.source_labels != result.source_labels)[available])),
        'parent_hash_unchanged': True,
        'original_outer_stopping_status': bool(result.converged),
        'old_iteration_trace_retained_as_history_only': True,
        'scope': 'one same-budget local pass then allocation sweeps; no stationarity or global-optimum claim',
    }


def prepare_protocol():
    if (OUT / 'protocol.json').exists():
        raise RuntimeError('protocol already frozen; use run/resume')
    rows = archived_rows()
    ordinary = [reference(i) for i in range(1, 21)]
    converged = [r for r in ordinary if r['converged'] == '1'][:5]
    capped = sorted([r for r in rows if r['model'] == 'M3' and r['converged'] == '0'],
                    key=lambda r: (r['study'], r['scenario'], int(r['rep'])))[:5]
    tasks = []
    def add(phase, name, rep, row=None, **kwargs):
        tasks.append(dict(id=f'{phase}__{name}__{rep:03d}', phase=phase, name=name,
                          rep=rep, row=row, **kwargs))
    for index, row in enumerate(converged + capped, 1):
        for restart in (0, 1):
            add('quality', f'restart{restart}', index, row, fit_seed=int(row['seed']) + 71000000 * restart)
    for row in ordinary[:10]:
        for name, change in [('kappa4', {'child_parent_strength': 4.}), ('kappa16', {'child_parent_strength': 16.}),
                             ('concentration2', {'correspondence_prior_strength': 2.}), ('concentration8', {'correspondence_prior_strength': 8.})]:
            add('prior', name, int(row['rep']), row, change=change)
    for row in ordinary:
        add('hierarchy', 'shared_group_hmm', int(row['rep']), row, change={'use_child_hmms': False})
    for row in ordinary[:10]:
        for name in ('mcar20', 'mcar40', 'source40', 'mnar40'):
            add('missing', name, int(row['rep']), row)
    for row in ordinary:
        for name in ('both', 'emission_only', 'transition_only'):
            add('signals', name, int(row['rep']), row)
    for name, dims in [('base', (48, 4, 35)), ('N72', (72, 4, 35)), ('S6', (48, 6, 35)), ('T70', (48, 4, 70))]:
        for rep in range(1, 4):
            for method in ('PC-HMM', 'BCC-HMM', 'VBHEM'):
                add('timing', name + '_' + method, rep, dims=dims, method=method,
                    seed=76000000 + rep)
    protected = {name: digest for line in (ROOT / 'SHA256SUMS').read_text().splitlines() for digest,name in [line.split('  ',1)] if name.startswith('reference/nested/')}
    changed = [name for name, value in protected.items() if digest(ROOT / name) != value]
    if changed:
        raise RuntimeError(f'protected inputs changed: {changed}')
    source_files = [Path(__file__)] + list((ROOT / 'AEC_ST_HHMM/model').glob('*.py'))
    source_files += [ROOT / 'AEC_ST_HHMM/simulation/continuous_scenarios.py', ROOT / 'AEC_ST_HHMM/simulation/generate_hmm_data.py',
                     ROOT / 'AEC_ST_HHMM/baselines/BCC.py', ROOT / 'AEC_ST_HHMM/evaluation/predictive.py']
    protocol = {
        'id': 'reviewer-small-supplement-20261211-v1', 'frozen_before_execution': True,
        'phase_order': PHASES, 'tasks': tasks, 'total_fits': len(tasks),
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in source_files},
        'base_config': asdict(base_config(int(ordinary[0]['seed']))),
        'source_rows': ordinary, 'protected_hashes': protected,
        'scoring': 'Original frozen estimator return convention. Finalization is diagnostic only.',
        'repetition_policy': 'Fixed counts; all failures and nonconverged fits retained; no outcome-dependent restart or replacement.',
        'missingness': 'Fixed total missing cells, at least one observed source per subject. Source ARI and child LPD condition on training coverage.',
        'signal_design': 'New common-initial-law 3-arm DGP; matched labels, C, cell seeds and lengths; common stationary parent occupancies.',
        'timing': 'Serial fresh processes, one BLAS thread. Complete MATLAB 100/50-start pipeline; startup excluded; three repetitions descriptive only.',
        'runtime_environment': {'python': sys.executable, 'numpy': np.__version__},
    }
    # Check every reused baseline before committing the execution protocol.
    checks = []
    for row in ordinary:
        scenario, _, _ = captured_scenario(row)
        checks.append({'rep': int(row['rep']), 'seed': int(row['seed']), 'data_checksum': row['data_checksum'], 'pass': True})
    write_json(OUT / 'baseline_pairing_checks.json', checks)
    write_json(OUT / 'protocol.json', protocol)
    write_json(OUT / 'status.json', {'phase': 'frozen', 'completed': 0, 'total': len(tasks)})
    print(json.dumps({'frozen': True, 'fits': len(tasks), 'phase_counts': {p: sum(t['phase'] == p for t in tasks) for p in PHASES}}), flush=True)


def timing_scenario(task):
    n, s, length = task['dims']
    return generators.make_continuous_scenario('systematic_heterogeneity', n_subjects=n, n_sources=s,
        n_clusters=3, n_states=2, dimension=2, train_lengths=[length] * s, test_lengths=[20] * s,
        missing_rate=0., true_child_strength=8., random_state=task['seed'])


def one_task(task):
    path = OUT / 'records' / (task['id'] + '.json')
    if path.exists():
        return json.loads(path.read_text())
    record = dict(task_id=task['id'], phase=task['phase'], name=task['name'], rep=task['rep'])
    try:
        if task['phase'] == 'timing':
            scenario = timing_scenario(task)
            config = base_config(task['seed'])
            data, available, _ = _normalize_data(scenario.train_data)
            record['data_checksum'] = _hash_array_collection((data, available))
            started = time.perf_counter()
            if task['method'] == 'PC-HMM':
                result = fit_aec_st_hhmm(scenario.train_data, config)
            elif task['method'] == 'BCC-HMM':
                result = fit_bcc(scenario.train_data, BCCConfig.from_aec_config(config))
            else:
                raise ValueError('MATLAB runs through the dedicated batch')
            record.update(runtime_seconds=time.perf_counter() - started, method=task['method'],
                          converged=bool(result.converged), iterations=int(result.n_iter), status='success')
        else:
            row = task['row']
            scenario, paths, _ = captured_scenario(row)
            config = base_config(task.get('fit_seed', row['seed']))
            if 'change' in task:
                config = replace(config, **task['change'])
            if task['phase'] == 'missing':
                scenario, record['missingness'] = mask_scenario(scenario, paths, task['name'], int(row['seed']))
            elif task['phase'] == 'signals':
                scenario = signal_scenario(scenario, task['name'], int(row['seed']))
            started = time.perf_counter()
            result = fit_aec_st_hhmm(scenario.train_data, config)
            record['runtime_seconds'] = time.perf_counter() - started
            record['metrics'] = fit_metrics(scenario, result)
            record['data_checksum'] = result.initialization_checksums['data_checksum']
            record['reference'] = {k: row[k] for k in ('study', 'scenario', 'rep', 'seed', 'model', 'data_checksum')}
            record['baseline_metrics'] = {k: float(row[k]) for k in METRICS}
            record['config'] = asdict(config)
            state = {'scenario': scenario, 'result': result, 'record': record}
            if task['phase'] == 'quality':
                started = time.perf_counter()
                refreshed, diagnostic = finalize_fixed_parents(result, scenario)
                record['finalization_seconds'] = time.perf_counter() - started
                record['refreshed_metrics'] = fit_metrics(scenario, refreshed)
                record['finalization'] = diagnostic
                record['archive_reproduction_delta'] = {k: record['metrics'][k] - float(row[k]) for k in METRICS}
                state['refreshed_result'] = refreshed
            dump_state(OUT / 'states' / (task['id'] + '.pkl.gz'), state)
            record['status'] = 'success'
    except Exception as error:
        record.update(status='error', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    write_json(path, record)
    return record


def matlab_timing(tasks):
    input_dir, output_dir = OUT / 'matlab_inputs', OUT / 'matlab_outputs'
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    for task in tasks:
        scenario = timing_scenario(task)
        observations, records, lengths = [], [], []
        for s in range(len(scenario.train_data)):
            for i, trial in enumerate(scenario.train_data[s]):
                observations.append(trial)
                lengths.append(len(trial))
                records.append({'source': s, 'subject': i, 'trial': 0, 'observations': trial.tolist()})
        pooled = np.vstack(observations)
        n, s, _ = task['dims']
        payload = dict(schema_version=1, scenario=task['name'], replication=task['rep'], seed=task['seed'],
                       n_sources=s, n_subjects=n, n_clusters=3, n_states=2, dimension=2,
                       prior_mean=pooled.mean(axis=0).tolist(),
                       prior_precision=(1 / np.maximum(pooled.var(axis=0), .01)).tolist(),
                       virtual_length=round(float(np.median(lengths))), n_observed_cells=n*s, trials=records)
        write_json(input_dir / (task['id'] + '.json'), payload)
    command = ("addpath('" + str(ROOT / 'AEC_ST_HHMM/matlab') + "');run_original_vbhem_batch('" +
               str(input_dir) + "','" + str(output_dir) + "','" + str(ROOT / 'emhmm-toolbox') + "','" +
               str(ROOT / 'AEC_ST_HHMM/matlab/vbhem_compat_mex') + "',100,50,inf,1);")
    environment = dict(os.environ, MATLAB_PREFDIR=str(OUT / 'matlab_prefs'))
    with (OUT / 'matlab_timing.log').open('a') as log:
        process = subprocess.run([os.environ.get('MATLAB_BIN', 'matlab'), '-singleCompThread', '-batch', command],
                                 cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    for task in tasks:
        p = output_dir / (task['id'] + '.json')
        record = dict(task_id=task['id'], phase='timing', name=task['name'], rep=task['rep'], method='VBHEM')
        if p.exists():
            payload = json.loads(p.read_text())
            record.update(status='success' if payload.get('success') else 'error',
                          runtime_seconds=payload.get('runtime_seconds'), iterations=payload.get('iterations'),
                          converged=payload.get('converged'), error=payload.get('error'))
        else:
            record.update(status='error', error=f'MATLAB exited {process.returncode}; no task output')
        write_json(OUT / 'records' / (task['id'] + '.json'), record)


def verify_sources(protocol):
    changed = [p for p, value in protocol['source_sha256'].items() if digest(ROOT / p) != value]
    if changed:
        raise RuntimeError(f'frozen execution code changed: {changed}')


def summarize():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    records = [json.loads(p.read_text()) for p in sorted((OUT / 'records').glob('*.json'))]
    groups = {}
    for row in records:
        key = row['phase'] + '/' + row['name']
        groups.setdefault(key, []).append(row)
    summaries, contrasts = [], []
    rng = np.random.default_rng(20261211)
    for key, rows in groups.items():
        success = [r for r in rows if r['status'] == 'success']
        summary = {'group': key, 'n_recorded': len(rows), 'n_success': len(success), 'n_error': len(rows)-len(success)}
        metrics = {}
        for metric in METRICS:
            values = [r['metrics'][metric] for r in success if 'metrics' in r]
            if values:
                metrics[metric] = {'mean': float(np.mean(values)), 'sd': float(np.std(values, ddof=1)) if len(values)>1 else None}
            if rows[0]['phase'] in ('prior', 'hierarchy', 'missing') and values:
                delta = np.asarray([r['metrics'][metric] - r['baseline_metrics'][metric] for r in success])
                sample = rng.choice(delta, size=(20000, len(delta)), replace=True).mean(axis=1)
                contrasts.append(dict(group=key, metric=metric, n=len(delta), delta_mean=float(delta.mean()),
                    mcse=float(delta.std(ddof=1)/np.sqrt(len(delta))), ci95=np.quantile(sample,[.025,.975]).tolist(),
                    comparison='variant minus archived matched M3 baseline; missing source/LPD populations differ by coverage'))
        summary['metrics'] = metrics
        runtimes = [r['runtime_seconds'] for r in success if r.get('runtime_seconds') is not None]
        if runtimes:
            summary['runtime_median_min_max'] = [float(np.median(runtimes)), min(runtimes), max(runtimes)]
        summaries.append(summary)
    signal = {r['task_id']: r for r in records if r['phase']=='signals' and r['status']=='success'}
    for condition in ('emission_only', 'transition_only'):
        for metric in METRICS:
            differences = []
            for rep in range(1,21):
                full = signal.get(f'signals__both__{rep:03d}')
                reduced = signal.get(f'signals__{condition}__{rep:03d}')
                if full and reduced:
                    differences.append(full['metrics'][metric]-reduced['metrics'][metric])
            if differences:
                delta = np.asarray(differences)
                boot = rng.choice(delta, size=(20000,len(delta)), replace=True).mean(axis=1)
                contrasts.append(dict(group='signals/both-minus-'+condition, metric=metric, n=len(delta),
                    delta_mean=float(delta.mean()), mcse=float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None,
                    ci95=np.quantile(boot,[.025,.975]).tolist(), comparison='paired common-initial-law signal DGP'))
    integrity = [p for p,v in protocol['protected_hashes'].items() if digest(ROOT/p) != v]
    write_json(OUT/'summary.json', {'groups': summaries, 'paired_contrasts': contrasts,
               'protected_changes': integrity, 'complete': len(records)==protocol['total_fits'],
               'recorded': len(records), 'planned': protocol['total_fits']})
    quality = [r for r in records if r['phase']=='quality' and r['status']=='success']
    write_json(OUT/'quality_audit_summary.json', [{k:r.get(k) for k in
        ('task_id','reference','metrics','refreshed_metrics','finalization','archive_reproduction_delta')} for r in quality])
    return records


def run(phase, jobs):
    protocol = json.loads((OUT / 'protocol.json').read_text())
    verify_sources(protocol)
    phases = PHASES if phase == 'all' else (phase,)
    for name in phases:
        tasks = [t for t in protocol['tasks'] if t['phase']==name]
        pending = [t for t in tasks if not (OUT/'records'/(t['id']+'.json')).exists()]
        print(f'PHASE {name}: {len(pending)} pending of {len(tasks)}', flush=True)
        write_json(OUT/'status.json', {'phase': name, 'total': protocol['total_fits'],
                   'completed': len(list((OUT/'records').glob('*.json')))})
        python_tasks = [t for t in pending if t.get('method')!='VBHEM']
        if python_tasks:
            # Fresh process per fit. Timing phase is strictly serial.
            with ProcessPoolExecutor(max_workers=1 if name=='timing' else jobs, max_tasks_per_child=1) as pool:
                futures = {pool.submit(one_task,t):t for t in python_tasks}
                for future in as_completed(futures):
                    result = future.result()
                    print(json.dumps({k:result.get(k) for k in ('task_id','status','runtime_seconds','error')}) ,flush=True)
        matlab_tasks = [t for t in pending if t.get('method')=='VBHEM']
        if matlab_tasks:
            matlab_timing(matlab_tasks)
        records = summarize()
        errors = [r for r in records if r['phase']==name and r['status']=='error']
        write_json(OUT/'status.json', {'phase': name+'_complete', 'completed': len(records),
                    'total': protocol['total_fits'], 'phase_errors': len(errors)})
        if errors:
            raise RuntimeError(f'{name}: {len(errors)} recorded errors; downstream stages not started')
    print('REQUESTED_PHASES_COMPLETE', flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','run','summarize'))
    parser.add_argument('--phase',choices=('all',)+PHASES,default='all')
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'records').mkdir(exist_ok=True)
    if args.action=='freeze': prepare_protocol()
    elif args.action=='run': run(args.phase,args.jobs)
    else: summarize()


if __name__=='__main__':
    main()
