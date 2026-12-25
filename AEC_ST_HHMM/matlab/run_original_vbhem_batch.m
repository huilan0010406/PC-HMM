function run_original_vbhem_batch(input_dir, output_dir, toolbox_root, compat_mex_root, individual_trials, vbhem_trials, max_tasks, workers, shard_index, shard_count)
% Run the requested v0.80 MATLAB VBHEM co-clustering comparator on JSON tasks.
%
% Final estimator: vbhmm_learn_batch -> vbhem_cocluster.
% vhem_cocluster is used only by the publication's documented 'vbh3m'
% initializer inside vbhem_cocluster.

% Publication defaults are 100 individual starts and 50 VBHEM starts.
% Smaller budgets must be passed explicitly and reported as pilot settings.
if nargin < 5 || isempty(individual_trials), individual_trials = 100; end
if nargin < 6 || isempty(vbhem_trials), vbhem_trials = 50; end
if nargin < 7 || isempty(max_tasks), max_tasks = inf; end
if nargin < 8 || isempty(workers), workers = 1; end
if nargin < 9 || isempty(shard_index), shard_index = 1; end
if nargin < 10 || isempty(shard_count), shard_count = 1; end
if shard_count < 1 || shard_index < 1 || shard_index > shard_count
    error('shard_index must be in 1:shard_count');
end

addpath(genpath(toolbox_root), '-end');
% Optional compatibility files must be provided by the toolbox user.
compat = fullfile(fileparts(mfilename('fullpath')), 'vbhem_compat');
if isfolder(compat), addpath(compat, '-begin'); end
addpath(compat_mex_root, '-begin');

fprintf('vbhmm_learn_batch: %s\n', which('vbhmm_learn_batch'));
fprintf('vbhem_cocluster: %s\n', which('vbhem_cocluster'));
fprintf('vhem initializer: %s\n', which('inivb_vhemco'));
fprintf('vbhem_hmm_bwd_fwd_mex: %s\n', which('vbhem_hmm_bwd_fwd_mex'));

if ~exist(output_dir, 'dir'), mkdir(output_dir); end
parallel_settings = parallel.Settings;
if workers <= 1
    parallel_settings.Pool.AutoCreate = false;
    pool = gcp('nocreate');
    if ~isempty(pool), delete(pool); end
else
    parallel_settings.Pool.AutoCreate = true;
    pool = gcp('nocreate');
    if isempty(pool), parpool('local', workers); end
end

files = dir(fullfile(input_dir, '*.json'));
[~, order] = sort({files.name});
files = files(order);
processed = 0;
for file_index = 1:numel(files)
    if mod(file_index - 1, shard_count) ~= shard_index - 1, continue; end
    if processed >= max_tasks, break; end
    input_path = fullfile(input_dir, files(file_index).name);
    output_path = fullfile(output_dir, files(file_index).name);
    if exist(output_path, 'file')
        fprintf('skip existing %s\n', files(file_index).name);
        continue;
    end
    processed = processed + 1;
    fprintf('MATLAB VBHEM task %d: %s\n', processed, files(file_index).name);
    started = tic;
    result = struct;
    try
        payload = jsondecode(fileread(input_path));
        result = fit_one(payload, individual_trials, vbhem_trials);
        result.success = true;
        result.runtime_seconds = toc(started);
    catch err
        result.success = false;
        result.runtime_seconds = toc(started);
        result.error = getReport(err, 'extended', 'hyperlinks', 'off');
        fprintf(2, 'FAILED %s\n%s\n', files(file_index).name, result.error);
    end
    temporary_path = [output_path '.tmp'];
    handle = fopen(temporary_path, 'w');
    if handle < 0, error('cannot open output %s', temporary_path); end
    fwrite(handle, jsonencode(result), 'char');
    fwrite(handle, newline, 'char');
    fclose(handle);
    movefile(temporary_path, output_path, 'f');
end
end


function result = fit_one(payload, individual_trials, vbhem_trials)
n_sources = double(payload.n_sources);
n_subjects = double(payload.n_subjects);
n_clusters = double(payload.n_clusters);
n_states = double(payload.n_states);
dimension = double(payload.dimension);

data = cell(n_sources, n_subjects);
records = payload.trials;
if ~isempty(records)
    for record_index = 1:numel(records)
        source = double(records(record_index).source) + 1;
        subject = double(records(record_index).subject) + 1;
        observations = double(records(record_index).observations);
        if isempty(data{source, subject})
            data{source, subject} = {observations};
        else
            data{source, subject}{end+1} = observations;
        end
    end
end

vbopt = struct;
vbopt.alpha0 = 0.1;
vbopt.mu0 = double(payload.prior_mean(:));
vbopt.W0 = double(payload.prior_precision(:));
vbopt.beta0 = 1;
vbopt.v0 = dimension + 3;
vbopt.epsilon0 = 0.1;
vbopt.showplot = 0;
vbopt.bgimage = '';
vbopt.learn_hyps = 0;
vbopt.numtrials = individual_trials;
vbopt.maxIter = 100;
vbopt.minDiff = 1e-5;
vbopt.verbose = 0;
vbopt.sortclusters = 'f';
% Individual-HMM MEX is not required for the requested VBHEM comparator;
% the pure MATLAB path avoids loading the released Intel-only binary.
vbopt.useMEX = 0;

individual_hmms = cell(n_sources, n_subjects);
individual_started = tic;
for source = 1:n_sources
    vbopt.seed = double(payload.seed) + 1000 * source;
    fitted = vbhmm_learn_batch(data(source, :), n_states, vbopt);
    individual_hmms(source, :) = fitted;
end
individual_runtime_seconds = toc(individual_started);
individual_models_observed = 0;
individual_models_below_requested_states = 0;
individual_models_with_empty_state = 0;
for source = 1:n_sources
    for subject = 1:n_subjects
        if ~isempty(individual_hmms{source, subject})
            individual_models_observed = individual_models_observed + 1;
            if length(individual_hmms{source, subject}.pdf) < n_states
                individual_models_below_requested_states = ...
                    individual_models_below_requested_states + 1;
            end
            if any(individual_hmms{source, subject}.N < 1e-3)
                individual_models_with_empty_state = ...
                    individual_models_with_empty_state + 1;
            end
        end
    end
end

vbhemopt = struct;
vbhemopt.tau = double(payload.virtual_length);
vbhemopt.m0 = double(payload.prior_mean(:));
% v0.80 hyperparameter gradients implement scalar (isotropic) W0 only.
% Use the dimension-average precision so the prior remains on the DGP scale.
vbhemopt.W0 = mean(double(payload.prior_precision(:)));
vbhemopt.v0 = 10;
vbhemopt.lambda0 = 1;
% This is the setting used by the released full VB co-clustering demo.
vbhemopt.alpha0 = 1e6;
vbhemopt.eta0 = 1;
vbhemopt.epsilon0 = 1;
vbhemopt.initmode = 'vbh3m';
vbhemopt.learn_hyps = 1;
vbhemopt.Nv = 10;
vbhemopt.trials = vbhem_trials;
vbhemopt.seed = double(payload.seed) + 9000;
vbhemopt.max_iter = 500;
vbhemopt.min_iter = 1;
vbhemopt.minDiff = 1e-5;
vbhemopt.termvalue = 1e-5;
vbhemopt.sortclusters = 'f';
vbhemopt.showplot = 0;
vbhemopt.verbose = 0;
vbhemopt.useMEX = 1;
vbhemopt.keep_K_models = 0;
vbhemopt.keep_suboptimal_hmms = 0;

group_state_counts = repmat(n_states, n_sources, 1);
vbhem_started = tic;
vbco = vbhem_cocluster(individual_hmms, n_clusters, group_state_counts, vbhemopt);
vbhem_runtime_seconds = toc(vbhem_started);
responsibilities = double(vbco.cogroup_hmms{1}.Z);
responsibilities = max(responsibilities, realmin);
responsibilities = responsibilities ./ sum(responsibilities, 2);

iterations = double(vbco.iter);
objective = double(vbco.LL);
hit_max_iter = iterations > vbhemopt.max_iter;
converged = isfinite(objective) && ~hit_max_iter;

model_template = struct('source', 0, 'cluster', 0, 'n_states', 0, ...
    'initial', [], 'transition', [], 'states', []);
models = repmat(model_template, n_sources * n_clusters, 1);
model_index = 0;
for source = 1:n_sources
    for cluster = 1:n_clusters
        model_index = model_index + 1;
        model = vbco.cogroup_hmms{source}.hmms{cluster};
        fitted_n_states = length(model.pdf);
        states = repmat(struct('mean', [], 'covariance', []), fitted_n_states, 1);
        for state = 1:fitted_n_states
            states(state).mean = double(model.pdf{state}.mean(:)');
            states(state).covariance = double(model.pdf{state}.cov);
        end
        models(model_index).source = source - 1;
        models(model_index).cluster = cluster - 1;
        models(model_index).n_states = fitted_n_states;
        models(model_index).initial = double(model.prior(:)');
        models(model_index).transition = double(model.trans);
        models(model_index).states = states;
    end
end

result.scenario = payload.scenario;
result.replication = payload.replication;
result.seed = payload.seed;
result.backend = 'MATLAB v0.80 vbhmm_learn_batch + vbhem_cocluster';
result.final_estimator = 'vbhem_cocluster';
result.initializer = 'vbh3m via vhem_cocluster';
result.individual_trials = individual_trials;
result.vbhem_trials = vbhem_trials;
result.vbhem_initmode = 'vbh3m';
result.individual_use_mex = false;
result.vhem_initializer_use_mex = false;
result.vbhem_use_mex = true;
result.individual_runtime_seconds = individual_runtime_seconds;
result.vbhem_runtime_seconds = vbhem_runtime_seconds;
result.individual_models_observed = individual_models_observed;
result.individual_models_below_requested_states = ...
    individual_models_below_requested_states;
result.individual_state_pruning_rate = ...
    individual_models_below_requested_states / max(individual_models_observed, 1);
result.individual_models_with_empty_state = individual_models_with_empty_state;
result.individual_empty_state_rate = ...
    individual_models_with_empty_state / max(individual_models_observed, 1);
result.global_responsibilities = responsibilities;
result.models = models;
result.requested_group_state_count = n_states;
result.fitted_group_state_counts = reshape([models.n_states], ...
    [n_clusters, n_sources])';
result.objective = objective;
result.iterations = iterations;
result.max_iter = vbhemopt.max_iter;
result.hit_max_iter = hit_max_iter;
result.converged = converged;
end
