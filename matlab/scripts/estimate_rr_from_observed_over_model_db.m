function result = estimate_rr_from_observed_over_model_db(varargin)
%ESTIMATE_RR_FROM_OBSERVED_OVER_MODEL_DB Estimate rain rate from NRCS decrease.
%
% Supply obs_hh only for HH, obs_vv only for VV, or both for dual polarization.
% MATLAB counterpart of estimate_rr_from_observed_over_model_db.py.
% Negative 10*log10(observed/corrected-model) values are converted to RR by
% assuming beta_wind is independent of rain rate. For CP06, exp(-phi^2) is
% applied only to wind input; rain-enhanced viscous damping is isotropic and
% therefore factors out of the sum of the forward/reverse Bragg waves.

script_dir = fileparts(mfilename('fullpath'));  % matlab/scripts
matlab_dir = fileparts(script_dir);
repo_root = fileparts(matlab_dir);

default_model_dir = fullfile(matlab_dir, 'src');

p = inputParser;
addParameter(p, 'obs_vv', '');
addParameter(p, 'obs_hh', '');
addParameter(p, 'model', 'outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.mat');
addParameter(p, 'vv_factor', []);
addParameter(p, 'hh_factor', []);
addParameter(p, 'vv_uniform_sigma0', []);
addParameter(p, 'hh_uniform_sigma0', []);
addParameter(p, 'correction_mode', []);
addParameter(p, 'model_kind', 'auto');
addParameter(p, 'wind_input', 'auto');
addParameter(p, 'incidence_mode', 'auto');
addParameter(p, 'incidence', []);
addParameter(p, 'wavelength', []);
addParameter(p, 'tau_eff', []);
addParameter(p, 'max_rr', 150.0);
addParameter(p, 'n_rr', 2001);
addParameter(p, 'rr_vmax', 100.0);
addParameter(p, 'endian', 'big');
addParameter(p, 'land_mask', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'block', 1, @(x) isnumeric(x) && isscalar(x) && isreal(x) && ...
    isfinite(x) && x >= 1 && x == fix(x));
addParameter(p, 'geotiff_prefix', "");
addParameter(p, 'landsea', 'LANDSEA.MSM_5K');
addParameter(p, 'u', '21090715_u10.nc');
addParameter(p, 'model_dir', default_model_dir);
addParameter(p, 'max_plot_pixels', 1800);
addParameter(p, 'out', 'outputs/rr_from_nrcs_decrease_vv_hh_matlab.png');
addParameter(p, 'mat', 'outputs/rr_from_nrcs_decrease_vv_hh_matlab.mat');
parse(p, varargin{:});
args = p.Results;

addpath(char(args.model_dir));

model = load_model_mat(char(args.model));
lat = double(model.lat(:));
lon = double(model.lon(:));
shape = [numel(lat), numel(lon)];
block = double(args.block);
assert(block <= min(shape), 'block must fit both grid dimensions.');
output_shape = floor(shape / block);
if strlength(string(args.geotiff_prefix)) > 0
    assert(all(output_shape >= 2), 'GeoTIFF output requires at least two blocks along each grid axis.');
end
requested_incidence_mode = lower(char(args.incidence_mode));
if ~ismember(requested_incidence_mode, {'auto', 'constant', 'model-map'})
    error('incidence_mode must be auto, constant, or model-map');
end
if strcmp(requested_incidence_mode, 'auto')
    if ~isempty(args.incidence)
        incidence_mode = 'constant';
    elseif isfield(model, 'incidence_deg_map') && ...
            isfield(model, 'incidence_bins_deg') && numel(model.incidence_bins_deg) > 1
        incidence_mode = 'model-map';
    else
        incidence_mode = 'constant';
    end
else
    incidence_mode = requested_incidence_mode;
end
incidence = model_parameter(args.incidence, model, 'incidence_deg', 36.5);
if strcmp(incidence_mode, 'model-map')
    if ~isempty(args.incidence)
        error('incidence cannot be combined with incidence_mode=model-map');
    end
    if ~isfield(model, 'incidence_deg_map') || ~isfield(model, 'incidence_bins_deg')
        error(['incidence_mode=model-map requires incidence_deg_map and ' ...
            'incidence_bins_deg in the model MAT file']);
    end
    incidence_deg_map = single(model.incidence_deg_map);
    incidence_bins_deg = double(model.incidence_bins_deg(:).');
    if ~isequal(size(incidence_deg_map), shape)
        error('Model incidence_deg_map shape does not match the NRCS grid');
    end
    if numel(incidence_bins_deg) < 2 || any(diff(incidence_bins_deg) <= 0.0)
        error('Model incidence_bins_deg must contain at least two increasing angles');
    end
else
    if ~isscalar(incidence) || incidence <= 0.0 || incidence >= 90.0
        error('incidence must be between 0 and 90 degrees');
    end
    incidence_deg_map = [];
    incidence_bins_deg = incidence;
end
wavelength = model_parameter(args.wavelength, model, 'wavelength_m', 0.23);
tau_eff = model_parameter(args.tau_eff, model, 'tau_eff_s', 25.0);

defaultObservations = all(ismember({'obs_vv', 'obs_hh'}, p.UsingDefaults));
[args, active, model_vv_raw, model_hh_raw, vv_key, hh_key, factor_label] = ...
    select_nrcs_channels(args, model, shape, defaultObservations);
obs_vv = positive_sigma0(read_float32_grid(char(args.obs_vv), shape, args.endian));
obs_hh = positive_sigma0(read_float32_grid(char(args.obs_hh), shape, args.endian));
wind_input = resolve_wind_input(model, args.wind_input);
model_vv_raw = positive_sigma0(model_vv_raw);
model_hh_raw = positive_sigma0(model_hh_raw);
model_vv_factor = positive_sigma0(model_vv_raw .* args.vv_factor);
model_hh_factor = positive_sigma0(model_hh_raw .* args.hh_factor);

land = false(shape);
if args.land_mask
    land = land_mask_for_grid(char(args.landsea), char(args.u), lat, lon);
end
base_valid_vv = ~land & isfinite(obs_vv);
base_valid_hh = ~land & isfinite(obs_hh);
vv_uniform_value = args.vv_uniform_sigma0;
if isempty(vv_uniform_value)
    vv_uniform_value = median(double(model_vv_raw(base_valid_vv & isfinite(model_vv_raw) & model_vv_raw > 0)), 'omitnan') .* args.vv_factor;
end
hh_uniform_value = args.hh_uniform_sigma0;
if isempty(hh_uniform_value)
    hh_uniform_value = median(double(model_hh_raw(base_valid_hh & isfinite(model_hh_raw) & model_hh_raw > 0)), 'omitnan') .* args.hh_factor;
end
model_vv_uniform = single(vv_uniform_value) .* ones(shape, 'single');
model_hh_uniform = single(hh_uniform_value) .* ones(shape, 'single');

db_grid_by_incidence = NaN(numel(incidence_bins_deg), args.n_rr);
attenuation_by_incidence = NaN(numel(incidence_bins_deg), args.n_rr);
for iinc = 1:numel(incidence_bins_deg)
    [rr_grid, db_grid_by_incidence(iinc, :), ...
        attenuation_by_incidence(iinc, :)] = rr_lookup( ...
        incidence_bins_deg(iinc), wavelength, tau_eff, args.max_rr, args.n_rr);
end
if strcmp(incidence_mode, 'constant')
    db_grid = db_grid_by_incidence(1, :);
    attenuation_grid = attenuation_by_incidence(1, :);
else
    db_grid = db_grid_by_incidence;
    attenuation_grid = attenuation_by_incidence;
end
rr_conversion = 'direction_independent';
if strcmp(wind_input, 'cp06_eq6')
    if strcmp(incidence_mode, 'constant')
        validation_incidence = incidence;
    else
        validation_incidence = [];
    end
    validate_cp06_isotropic_model(model, validation_incidence, wavelength, tau_eff);
    rr_conversion = 'cp06_two_sided_isotropic_viscous_damping';
end
if strcmp(incidence_mode, 'model-map')
    rr_conversion = [rr_conversion, '_incidence_map'];
end
mode = lower(char(args.correction_mode));
rr_names = {};
rr_labels = {};
rr_arrays = {};
ratio_arrays = {};
if strcmp(mode, 'factor') || strcmp(mode, 'both')
    [ratio_vv_db, ratio_hh_db, rr_vv, rr_hh, rr_median] = ratio_and_rr( ...
        obs_vv, obs_hh, model_vv_factor, model_hh_factor, base_valid_vv, base_valid_hh, ...
        rr_grid, db_grid, incidence_bins_deg, incidence_deg_map);
    rr_names{end + 1} = 'factor';
    rr_labels{end + 1} = factor_label;
    ratio_arrays{end + 1} = ratio_vv_db;
    ratio_arrays{end + 1} = ratio_hh_db;
    rr_arrays{end + 1} = rr_vv;
    rr_arrays{end + 1} = rr_hh;
    if ~all(active), rr_median(:) = NaN; end
    rr_arrays{end + 1} = rr_median;
end
if strcmp(mode, 'uniform') || strcmp(mode, 'both')
    [ratio_vv_db, ratio_hh_db, rr_vv, rr_hh, rr_median] = ratio_and_rr( ...
        obs_vv, obs_hh, model_vv_uniform, model_hh_uniform, base_valid_vv, base_valid_hh, ...
        rr_grid, db_grid, incidence_bins_deg, incidence_deg_map);
    rr_names{end + 1} = 'uniform';
    rr_labels{end + 1} = 'uniform model';
    ratio_arrays{end + 1} = ratio_vv_db;
    ratio_arrays{end + 1} = ratio_hh_db;
    rr_arrays{end + 1} = rr_vv;
    rr_arrays{end + 1} = rr_hh;
    if ~all(active), rr_median(:) = NaN; end
    rr_arrays{end + 1} = rr_median;
end
if isempty(rr_names)
    error('correction_mode must be factor, uniform, or both');
end

output_lat = lat;
output_lon = lon;
output_arrays = rr_arrays;
if block > 1
    rows = 1:(block * output_shape(1));
    cols = 1:(block * output_shape(2));
    for i = 1:numel(rr_arrays)
        rates = rr_arrays{i};
        windows = reshape(rates(rows, cols), block, output_shape(1), block, output_shape(2));
        windows = reshape(permute(windows, [1 3 2 4]), block^2, []);
        output_arrays{i} = reshape(single(mean(double(windows), 1, 'omitnan')), output_shape);
    end
    output_lat = mean(reshape(lat(rows), block, []), 1).';
    output_lon = mean(reshape(lon(cols), block, []), 1).';
end
[lat_p, lon_p, arrays_p, step] = downsample_for_plot(output_lat, output_lon, ...
    output_arrays, args.max_plot_pixels);

out_path = char(args.out);
out_dir = fileparts(out_path);
if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
plot_rr(out_path, lon_p, lat_p, arrays_p, rr_names, rr_labels, args.rr_vmax, step, active, block);

result.lat = lat;
result.lon = lon;
result.rr_lookup = rr_grid;
result.ratio_db_lookup = db_grid;
result.attenuation_lookup = attenuation_grid;
result.valid_vv = base_valid_vv;
result.valid_hh = base_valid_hh;
result.vv_factor = args.vv_factor;
result.hh_factor = args.hh_factor;
result.vv_uniform_sigma0 = vv_uniform_value;
result.hh_uniform_sigma0 = hh_uniform_value;
result.correction_mode = mode;
result.vv_key = vv_key;
result.hh_key = hh_key;
polarizations = {'VV', 'HH'};
result.polarizations = polarizations(active);
result.incidence_deg = incidence;
result.incidence_mode = incidence_mode;
result.incidence_bins_deg = incidence_bins_deg;
if ~isempty(incidence_deg_map)
    result.incidence_deg_map = incidence_deg_map;
end
result.wavelength_m = wavelength;
result.tau_eff_s = tau_eff;
result.wind_input = wind_input;
result.rr_conversion = rr_conversion;
result.png = out_path;
result.land_mask_applied = args.land_mask;
result.geotiffs = strings(0, 1);
result.block = block;
result.output_shape = output_shape;
result.mat = char(args.mat);
result.base_db_at_max_rr = db_grid(:, end);
for i = 1:numel(rr_names)
    result.([rr_names{i}, '_ratio_vv_db']) = ratio_arrays{2 .* i - 1};
    result.([rr_names{i}, '_ratio_hh_db']) = ratio_arrays{2 .* i};
    result.([rr_names{i}, '_rr_vv']) = rr_arrays{3 .* i - 2};
    result.([rr_names{i}, '_rr_hh']) = rr_arrays{3 .* i - 1};
    result.([rr_names{i}, '_rr_median']) = rr_arrays{3 .* i};
    result.([rr_names{i}, '_rr_vv_summary']) = summary_stats(rr_arrays{3 .* i - 2});
    result.([rr_names{i}, '_rr_hh_summary']) = summary_stats(rr_arrays{3 .* i - 1});
    result.([rr_names{i}, '_rr_median_summary']) = summary_stats(rr_arrays{3 .* i});
    result.([rr_names{i}, '_negative_vv_fraction']) = mean(ratio_arrays{2 .* i - 1}(:) < 0.0, 'omitnan');
    result.([rr_names{i}, '_negative_hh_fraction']) = mean(ratio_arrays{2 .* i}(:) < 0.0, 'omitnan');
end
result.rr_vmax = args.rr_vmax;

mat_path = char(args.mat);
mat_dir = fileparts(mat_path);
if ~isempty(mat_dir) && exist(mat_dir, 'dir') ~= 7
    mkdir(mat_dir);
end
if strlength(string(args.geotiff_prefix)) > 0
    fields = struct();
    names = {'vv', 'hh', 'median'};
    for i = 1:numel(rr_names)
        for pol = find([active all(active)])
            key = sprintf('%s_rr_%s', rr_names{i}, names{pol});
            fields.(key) = output_arrays{3*(i-1)+pol};
        end
    end
    result.geotiffs = write_nrcs_geotiffs(args.geotiff_prefix, output_lat, output_lon, fields);
end
save(mat_path, 'result', '-v7.3');

fprintf('png: %s\n', result.png);
fprintf('mat: %s\n', result.mat);
fprintf('model: %s\n', char(args.model));
fprintf('vv key: %s\n', result.vv_key);
fprintf('hh key: %s\n', result.hh_key);
fprintf('correction mode: %s\n', result.correction_mode);
fprintf('wind input: %s\n', result.wind_input);
fprintf('RR conversion: %s\n', result.rr_conversion);
fprintf('incidence mode: %s\n', result.incidence_mode);
fprintf('incidence range: %.6g %.6g deg\n', ...
    incidence_bins_deg(1), incidence_bins_deg(end));
fprintf('vv_factor: %.12g\n', result.vv_factor);
fprintf('hh_factor: %.12g\n', result.hh_factor);
fprintf('vv_uniform_sigma0: %.12g\n', result.vv_uniform_sigma0);
fprintf('hh_uniform_sigma0: %.12g\n', result.hh_uniform_sigma0);
fprintf('base_db_at_max_rr range: %.8g %.8g dB\n', ...
    min(result.base_db_at_max_rr), max(result.base_db_at_max_rr));
for i = 1:numel(rr_names)
    fprintf('%s negative VV fraction: %.6f\n', rr_names{i}, result.([rr_names{i}, '_negative_vv_fraction']));
    fprintf('%s negative HH fraction: %.6f\n', rr_names{i}, result.([rr_names{i}, '_negative_hh_fraction']));
    fprintf('%s RR median p98: %.6g mm/h\n', rr_names{i}, getfield_default(result.([rr_names{i}, '_rr_median_summary']), 'p98', NaN));
end
end

function [rr, ratio_db, attenuation] = rr_lookup(incidence_deg, wavelength_m, tau_eff_s, max_rr, n_rr)
params = yurovskaya2013('params');
radar = bragg_nrcs('radar_params');
radar.wavelength = wavelength_m;
radar.electromagnetic_wavenumber = 2.0 .* pi ./ radar.wavelength;
k_bragg = bragg_nrcs('bragg_wavenumber', incidence_deg, 'radar', radar, 'degrees', true);
rr = linspace(0.0, max_rr, n_rr);
nu0 = yurovskaya2013('rain_effective_viscosity', k_bragg, 0.0, params);
nu = zeros(size(rr));
for i = 1:numel(rr)
    nu(i) = yurovskaya2013('rain_effective_viscosity', k_bragg, rr(i), params);
end
delta_beta_rate = -4.0 .* (nu - nu0) .* k_bragg.^2;
ratio_db = 10.0 ./ log(10.0) .* delta_beta_rate .* tau_eff_s;
attenuation = -delta_beta_rate .* tau_eff_s;
end

function wind_input = resolve_wind_input(model, requested)
requested = lower(char(requested));
if strcmp(requested, 'auto')
    if ~isfield(model, 'wind_input')
        error('wind_input=auto requires wind_input in the model MAT file');
    end
    wind_input = lower(char(model.wind_input));
else
    wind_input = requested;
end
if ~ismember(wind_input, {'yurovskaya_a2', 'cp06_eq6', 'gmf_msm'})
    error('wind_input must be auto, yurovskaya_a2, cp06_eq6, or gmf_msm');
end
end

function value = model_parameter(requested, model, field, fallback)
if ~isempty(requested)
    value = double(requested);
elseif isfield(model, field)
    value = double(model.(field));
else
    value = fallback;
end
end

function validate_cp06_isotropic_model(model, incidence_deg, wavelength_m, tau_eff_s)
required = {'cp06_c_beta_model', 'cp06_viscous_damping'};
missing = required(~cellfun(@(name) isfield(model, name), required));
if ~isempty(missing)
    error(['CP06 isotropic-viscous RR inversion requires a model regenerated ' ...
        'with the current recompute script; missing fields: %s'], strjoin(missing, ', '));
end
if ~startsWith(char(model.cp06_c_beta_model), '2*rho_air')
    error('Model does not use the current CP06 C_beta(k,z0) implementation');
end
if ~strcmp(char(model.cp06_viscous_damping), 'isotropic_no_direction_factor')
    error('Model does not use isotropic CP06 viscous damping');
end
if ~isempty(incidence_deg)
    validate_model_parameter(model, 'incidence_deg', incidence_deg, 'incidence');
end
validate_model_parameter(model, 'wavelength_m', wavelength_m, 'wavelength');
validate_model_parameter(model, 'tau_eff_s', tau_eff_s, 'tau_eff');
end

function validate_model_parameter(model, field, requested, label)
if ~isfield(model, field)
    return
end
model_value = double(model.(field));
tolerance = 1.0e-9 * max([1.0, abs(requested), abs(model_value)]);
if abs(model_value - requested) > tolerance
    error('%s %.12g must match model %s %.12g to recover two-sided weights', ...
        label, requested, field, model_value);
end
end

function rr = db_to_rr(ratio_db, rr_grid, db_grid)
rr = NaN(size(ratio_db), 'single');
finite = isfinite(ratio_db);
no_rain = finite & ratio_db >= 0.0;
rain = finite & ratio_db < 0.0;
rr(no_rain) = 0.0;
x = -double(db_grid(:));
y = double(rr_grid(:));
[x, unique_idx] = unique(x, 'stable');
y = y(unique_idx);
deficit = -double(ratio_db(rain));
rr(rain) = single(interp1(x, y, deficit, 'linear', 'extrap'));
rr(rr < 0.0) = 0.0;
rr(rr > rr_grid(end)) = single(rr_grid(end));
end

function rr = db_to_rr_incidence_map(ratio_db, rr_grid, ...
        db_grid_by_incidence, incidence_bins_deg, incidence_deg_map)
if ~isequal(size(incidence_deg_map), size(ratio_db))
    error('incidence_deg_map shape does not match the observed/model ratio grid');
end
if size(db_grid_by_incidence, 1) ~= numel(incidence_bins_deg) || ...
        size(db_grid_by_incidence, 2) ~= numel(rr_grid)
    error('RR conversion table shape is inconsistent with incidence bins');
end
if numel(incidence_bins_deg) == 1
    rr = db_to_rr(ratio_db, rr_grid, db_grid_by_incidence(1, :));
    return
end

rr = NaN(size(ratio_db), 'single');
finite = isfinite(ratio_db) & isfinite(incidence_deg_map);
rr(finite & ratio_db >= 0.0) = 0.0;
rain = finite & ratio_db < 0.0;
for i = 1:(numel(incidence_bins_deg) - 1)
    if i == numel(incidence_bins_deg) - 1
        selected = rain & incidence_deg_map >= incidence_bins_deg(i) & ...
            incidence_deg_map <= incidence_bins_deg(i + 1);
    else
        selected = rain & incidence_deg_map >= incidence_bins_deg(i) & ...
            incidence_deg_map < incidence_bins_deg(i + 1);
    end
    if ~any(selected, 'all')
        continue
    end
    deficit = -double(ratio_db(selected));
    rr_lower = interp_deficit_to_rr(deficit, rr_grid, db_grid_by_incidence(i, :));
    rr_upper = interp_deficit_to_rr(deficit, rr_grid, db_grid_by_incidence(i + 1, :));
    weight = (double(incidence_deg_map(selected)) - incidence_bins_deg(i)) ./ ...
        (incidence_bins_deg(i + 1) - incidence_bins_deg(i));
    rr(selected) = single(rr_lower + weight .* (rr_upper - rr_lower));
end
end

function rr = interp_deficit_to_rr(deficit, rr_grid, db_grid)
x = -double(db_grid(:));
y = double(rr_grid(:));
[x, unique_idx] = unique(x, 'stable');
y = y(unique_idx);
rr = interp1(x, y, deficit, 'linear', 'extrap');
rr = min(max(rr, 0.0), rr_grid(end));
end

function rr_med = median_rr(rr_vv, rr_hh)
rr_med = NaN(size(rr_vv), 'single');
both = isfinite(rr_vv) & isfinite(rr_hh);
vv_only = isfinite(rr_vv) & ~isfinite(rr_hh);
hh_only = ~isfinite(rr_vv) & isfinite(rr_hh);
rr_med(both) = 0.5 .* (rr_vv(both) + rr_hh(both));
rr_med(vv_only) = rr_vv(vv_only);
rr_med(hh_only) = rr_hh(hh_only);
end

function [ratio_vv_db, ratio_hh_db, rr_vv, rr_hh, rr_median] = ratio_and_rr( ...
    obs_vv, obs_hh, model_vv, model_hh, base_valid_vv, base_valid_hh, ...
    rr_grid, db_grid, incidence_bins_deg, incidence_deg_map)
valid_vv = base_valid_vv & isfinite(model_vv) & model_vv > 0;
valid_hh = base_valid_hh & isfinite(model_hh) & model_hh > 0;
ratio_vv_db = NaN(size(obs_vv), 'single');
ratio_hh_db = NaN(size(obs_hh), 'single');
ratio_vv_db(valid_vv) = single(10.0 .* log10(double(obs_vv(valid_vv)) ./ double(model_vv(valid_vv))));
ratio_hh_db(valid_hh) = single(10.0 .* log10(double(obs_hh(valid_hh)) ./ double(model_hh(valid_hh))));
if isempty(incidence_deg_map)
    rr_vv = db_to_rr(ratio_vv_db, rr_grid, db_grid);
    rr_hh = db_to_rr(ratio_hh_db, rr_grid, db_grid);
else
    rr_vv = db_to_rr_incidence_map(ratio_vv_db, rr_grid, db_grid, ...
        incidence_bins_deg, incidence_deg_map);
    rr_hh = db_to_rr_incidence_map(ratio_hh_db, rr_grid, db_grid, ...
        incidence_bins_deg, incidence_deg_map);
end
rr_median = median_rr(rr_vv, rr_hh);
end

function plot_rr(path, lon, lat, arrays, names, labels, vmax, step, active, block)
ncols = numel(names);
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 860 .* ncols 1300]);
selected = [active all(active)];
layout = tiledlayout(fig, nnz(selected), ncols, 'TileSpacing', 'compact', 'Padding', 'compact');
titles = {'RR from VV NRCS decrease', 'RR from HH NRCS decrease', 'Median RR from VV/HH'};
for i = 1:ncols
    for pol = find(selected)
        row = nnz(selected(1:pol));
        nexttile(layout, (row-1)*ncols + i);
        plot_rr_panel(lon, lat, arrays{3*(i-1)+pol}, ...
            sprintf('%s (%s) [mm/h]', titles{pol}, labels{i}), vmax);
    end
end
averaging = '';
if block > 1, averaging = sprintf(', %dx%d block mean', block, block); end
sgtitle(sprintf('Rain-rate estimate from negative observed/model NRCS ratio%s, plot decimation %dx', ...
    averaging, step));
print(fig, path, '-dpng', '-r180');
close(fig);
end

function plot_rr_panel(lon, lat, data, title_text, vmax)
h = imagesc(lon, lat, data);
set(gca, 'YDir', 'normal');
set(h, 'AlphaData', isfinite(data));
axis image;
xlabel('longitude [degE]');
ylabel('latitude [degN]');
title(title_text);
colormap(gca, turbo(256));
clim([0.0, vmax]);
colorbar;
set(gca, 'Color', 'w');
end

function model = load_model_mat(path)
S = load(path);
if isfield(S, 'result')
    model = S.result;
else
    model = S;
end
if ~isfield(model, 'lat') || ~isfield(model, 'lon')
    error('Model MAT must contain lat and lon fields');
end
end

function arr = read_float32_grid(path, shape, endian)
if isempty(path)
    arr = nan(shape, 'single');
    return
end
switch lower(char(endian))
    case 'big'
        machinefmt = 'ieee-be';
    case 'little'
        machinefmt = 'ieee-le';
    case 'native'
        machinefmt = 'native';
    otherwise
        error('endian must be big, little, or native');
end
fid = fopen(path, 'r', machinefmt);
if fid < 0
    error('Could not open %s', path);
end
cleanup = onCleanup(@() fclose(fid));
raw = fread(fid, prod(shape), 'float32=>single');
if numel(raw) ~= prod(shape)
    error('%s has %d float32 values; expected %d', path, numel(raw), prod(shape));
end
arr = reshape(raw, shape(2), shape(1)).';
end

function out = positive_sigma0(a)
out = single(a);
out(out <= 0.0 | ~isfinite(out)) = NaN;
end

function land = land_mask_for_grid(landsea_path, u_nc_path, target_lat, target_lon)
src_lat = double(ncread(u_nc_path, 'latitude'));
src_lon = double(ncread(u_nc_path, 'longitude'));
fid = fopen(landsea_path, 'r', 'ieee-be');
if fid < 0
    error('Could not open land-sea mask: %s', landsea_path);
end
cleanup = onCleanup(@() fclose(fid));
raw = fread(fid, numel(src_lat) * numel(src_lon), 'float32=>double');
if numel(raw) ~= numel(src_lat) * numel(src_lon)
    error('LANDSEA mask has %d values, expected %d', numel(raw), numel(src_lat) * numel(src_lon));
end
land_src = reshape(raw, numel(src_lon), numel(src_lat)).';
land_src = flipud(land_src) > 0.5;
land = interpolate_mask_chunked(src_lat, src_lon, land_src, target_lat, target_lon, 256);
end

function out = interpolate_mask_chunked(src_lat, src_lon, mask, target_lat, target_lon, rows_per_chunk)
F = griddedInterpolant({src_lat(:), src_lon(:)}, double(mask), 'nearest', 'none');
out = false(numel(target_lat), numel(target_lon));
for i0 = 1:rows_per_chunk:numel(target_lat)
    i1 = min(i0 + rows_per_chunk - 1, numel(target_lat));
    [lon_grid, lat_grid] = meshgrid(target_lon, target_lat(i0:i1));
    values = F(lat_grid, lon_grid);
    values(~isfinite(values)) = 0.0;
    out(i0:i1, :) = values > 0.5;
end
end

function [lat_p, lon_p, arrays_p, step] = downsample_for_plot(lat, lon, arrays, max_pixels)
step = max(1, ceil(max(numel(lat), numel(lon)) ./ double(max_pixels)));
lat_p = lat(1:step:end);
lon_p = lon(1:step:end);
arrays_p = cell(size(arrays));
for i = 1:numel(arrays)
    arrays_p{i} = arrays{i}(1:step:end, 1:step:end);
end
end

function s = summary_stats(a)
vals = double(a(isfinite(a)));
if isempty(vals)
    s.finite_fraction = 0.0;
    return
end
s.finite_fraction = numel(vals) ./ numel(a);
s.min = min(vals);
s.p2 = prctile(vals, 2);
s.median = median(vals);
s.p98 = prctile(vals, 98);
s.max = max(vals);
end

function value = getfield_default(s, field, default_value)
if isfield(s, field)
    value = s.(field);
else
    value = default_value;
end
end
