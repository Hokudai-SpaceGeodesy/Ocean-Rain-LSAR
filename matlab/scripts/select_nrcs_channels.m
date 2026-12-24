function [args, active, vv, hh, vvKey, hhKey, factorLabel] = select_nrcs_channels(args, model, shape, defaultObservations)
% Select the model fields corresponding to supplied observation channels.
if defaultObservations
    args.obs_vv = '210907_VV.mli.eqa';
    args.obs_hh = '210907_HH.mli.eqa';
end
active = [strlength(string(args.obs_vv)) > 0, strlength(string(args.obs_hh)) > 0];
assert(any(active), 'Supply at least one observation raster (obs_vv or obs_hh).');

gmf = isfield(model, 'nrcs_model') && ...
    strcmp(model.nrcs_model, 'isoguchi_shimada_2009_hh_bragg_vv');
defaults = [1.05 1.2514];
mode = 'both';
if gmf
    defaults = [1 1];
    mode = 'factor';
end
if isempty(args.vv_factor), args.vv_factor = defaults(1); end
if isempty(args.hh_factor), args.hh_factor = defaults(2); end
if isempty(args.correction_mode), args.correction_mode = mode; end

factorLabel = 'model * factor';
if gmf
    factors = [args.vv_factor args.hh_factor];
    factorLabel = 'GMF * factor';
    if all(factors(active) == 1), factorLabel = 'GMF'; end
end

kind = validatestring(args.model_kind, {'auto', 'equilibrium', 'transient'});
keys = {'vv_sigma0', 'hh_sigma0'};
transient = {'vv_sigma0_transient', 'hh_sigma0_transient'};
if strcmp(kind, 'transient') || ...
        (strcmp(kind, 'auto') && all(isfield(model, transient(active))))
    keys = transient;
end
values = cell(1, 2);
for i = 1:2
    if active(i)
        assert(isfield(model, keys{i}), 'Model MAT lacks %s.', keys{i});
        values{i} = single(model.(keys{i}));
        assert(isequal(size(values{i}), shape), 'Model %s has the wrong grid size.', keys{i});
    else
        keys{i} = '';
        values{i} = nan(shape, 'single');
    end
end
[vv, hh] = deal(values{:});
[vvKey, hhKey] = deal(keys{:});
end
