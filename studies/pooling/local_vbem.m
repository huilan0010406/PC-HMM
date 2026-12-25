function local_vbem(reps,nworkers)
% Known-Z experiment. Native vbhmm_learn is the individual fit inside
% vbhmm_learn_batch. Each sequence is a separate T-by-2 matrix in a cell.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(root,'outputs','pooling');
tool=fullfile(root,'emhmm-toolbox');
addpath(genpath(fullfile(tool,'src')),'-begin');
if ~exist(fullfile(out,'vb'),'dir'), mkdir(fullfile(out,'vb')); end
if ~exist(fullfile(out,'jobs'),'dir'), mkdir(fullfile(out,'jobs')); end
funcs={'vbhmm_learn','vbhmm_em','vbhmm_fb','vbhmm_em_lb','vbhmm_init','vbhmm_standardize','vbhmm_permute','vbhmm_clip_hyps','emhmm_version'};
info = struct('MATLAB',version,'platform',computer,'toolbox',emhmm_version(),'workers',nworkers,'reps',reps);
for f=1:numel(funcs)
    path0=which(funcs{f}); assert(startsWith(path0,[tool filesep]));
    info.(funcs{f})=path0;
end
disp(info)
fid=fopen(fullfile(out,sprintf('vb/environment_%02d.json',reps(1))),'w');
fprintf(fid,'%s',jsonencode(info)); fclose(fid);
if nworkers>0
    cl=parcluster('Processes');
    cl.JobStorageLocation=fullfile(out,'jobs');
    pool=parpool(cl,nworkers);
end
for rep=reps
    tic0=tic;
    prefix=fullfile(out,sprintf('inputs/%02d',rep));
    meta=jsondecode(fileread([prefix '.json']));
    fid=fopen([prefix '.train'],'r','ieee-le');
    mat=fread(fid,[2,inf],'double')'; fclose(fid);
    assert(size(mat,1)==sum(meta.lengths));
    seq=mat2cell(mat,meta.lengths(:),2);
    fid=fopen([prefix '.z'],'r','ieee-le');
    group=fread(fid,[72,4],'int32')'+1; fclose(fid);
    tasks=cell(1,300);
    for j=1:300
        if j<=288
            s=ceil(j/72); ids=mod(j-1,72)+1; k=0;
        else
            s=ceil((j-288)/3); k=mod(j-289,3)+1; ids=find(group(s,:)==k);
        end
        % Single-trajectory tasks receive no group assignment.
        tasks{j}=struct('s',s,'k',k,'ids',ids,'seed',meta.seed+1000*s,...
            'Y',{reshape(seq((s-1)*72+ids),1,[])},'rep',rep,'j',j);
    end
    work=fullfile(out,sprintf('vb/rep%02d',rep));
    if ~exist(work,'dir'), mkdir(work); end
    % Include slow multi-sequence tasks at the start of the queue.
    tasks=tasks([289:300,1:288]);
    fprintf('START rep %d %s\n',rep,datestr(now,31));
    parfor (q=1:300,nworkers)
        t=tasks{q};
        filename=fullfile(work,sprintf('fit%03d.mat',t.j));
        if ~isfile(filename)
            fit_one(t,tool,filename);
        end
    end
    fprintf('DONE rep %d, 300 fits, %.3fs %s\n',rep,toc(tic0),datestr(now,31));
end
if nworkers>0, delete(pool); end
end

function fit_one(t,tool,filename)
for name={'vbhmm_learn','vbhmm_em','vbhmm_fb','vbhmm_init'}
    assert(startsWith(which(name{1}),[tool filesep]));
end
% Use the original prior formula locally within the data for each HMM.
% Concatenation is ONLY for these marginal moment calculations.
x=vertcat(t.Y{:});
o=struct('alpha0',.1,'epsilon0',.1,'beta0',1,'v0',5,...
    'mu0',mean(x,1)','W0',1./max(var(x,1,1)',1e-2),...
    'numtrials',100,'maxIter',100,'minDiff',1e-5,'seed',t.seed,...
    'learn_hyps',0,'initmode','random','showplot',0,'bgimage','',...
    'sortclusters','f','verbose',2,'useMEX',0,'verbose_prefix','');
start=tic;
trace=evalc('model=vbhmm_learn(t.Y,2,o);');
elapsed=toc(start);
% Native output gives per-trial iteration counts and the selected start.
parts=regexp(trace,'EM numiter=(\d+): L=([^;]+); dL=([^\s]+)','tokens');
pick=regexp(trace,'best run=(\d+);','tokens','once');
assert(numel(parts)==100 && ~isempty(pick),'Missing diagnostic text: %s',trace(1:min(250,end)))
sel=str2double(pick{1});
it=cellfun(@(p)str2double(p{1}),parts);
dl=cellfun(@(p)str2double(p{3}),parts);
bounds=cellfun(@(p)str2double(p{2}),parts);
diag=struct('best',sel,'niter',it(sel),'relative_change_display',dl(sel),...
    'all_iterations',it,'all_changes_display',dl,'all_bounds_display',bounds,...
    'n_gmm_fallback',numel(strfind(trace,'using shared covariance')),...
    'selected_at_cap',it(sel)==o.maxIter,'elapsed_seconds',elapsed);
assert(isfinite(model.LL) && isstruct(model.varpar));
assert(numel(model.gamma)==numel(t.Y));
assert(abs(sum(model.N1(:))-numel(t.Y))<1e-6);
assert(abs(sum(model.M(:))-(size(x,1)-numel(t.Y)))<1e-6);
initial=0;
for a=1:numel(t.Y)
    assert(size(model.gamma{a},2)==size(t.Y{a},1));
    initial=initial+model.gamma{a}(:,1);
end
assert(max(abs(initial(:)-model.N1(:)))<1e-7);
f=[filename '.partial.mat'];
save(f,'model','diag','o','t','trace','-v7');
movefile(f,filename);
end
