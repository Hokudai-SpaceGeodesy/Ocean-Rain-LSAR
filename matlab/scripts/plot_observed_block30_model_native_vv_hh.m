function result = plot_observed_block30_model_native_vv_hh(varargin)
%PLOT_OBSERVED_BLOCK30_MODEL_NATIVE_VV_HH Plot observed block means and model.
%
% MATLAB counterpart of plot_observed_block30_model_native_vv_hh.py.
% Observed VV/HH sigma0 binary files are block-averaged, while modeled
% VV/HH sigma0 are shown on the native high-resolution grid.
% Supply obs_hh only for HH, obs_vv only for VV, or both for dual polarization.
% GMF MAT files provide equilibrium/baseline sigma0.

script_dir = fileparts(mfilename('fullpath'));  % matlab/scripts
matlab_dir = fileparts(script_dir);
repo_root = fileparts(matlab_dir);

default_vis_dir = fullfile(repo_root, 'outputs', 'vis');

p = inputParser;
addParameter(p, 'obs_hh', '');
addParameter(p, 'obs_vv', '');
addParameter(p, 'model_mat', 'outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.mat');
addParameter(p, 'endian', 'big');
addParameter(p, 'block', 30);
addParameter(p, 'model_kind', 'equilibrium');
addParameter(p, 'png', 'outputs/observed_block30_model_native_vv_hh_linear_matlab.png');
addParameter(p, 'mat', 'outputs/observed_block30_model_native_vv_hh_linear_matlab.mat');
addParameter(p, 'vis_dir', default_vis_dir);
addParameter(p, 'html_name', 'observed-block30-model-native-vv-hh-linear-matlab.html');
parse(p, varargin{:});
args = p.Results;
if all(ismember({'obs_vv', 'obs_hh'}, p.UsingDefaults))
    args.obs_vv = '210907_VV.mli.eqa';
    args.obs_hh = '210907_HH.mli.eqa';
end
active = [strlength(string(args.obs_vv)) > 0, strlength(string(args.obs_hh)) > 0];
assert(any(active), 'Supply at least one observation raster (obs_vv or obs_hh).');

model = load_result_struct(args.model_mat);
model_lat = double(model.lat(:));
model_lon = double(model.lon(:));
shape = [numel(model_lat), numel(model_lon)];
block = double(args.block);
if ~isscalar(block) || ~isfinite(block) || block < 1 || fix(block) ~= block
    error('block must be a positive integer');
end
assert(all(shape >= block), 'block must fit within both dimensions of the observed grid.');

obs_paths = {args.obs_vv, args.obs_hh};
[keys, model_kind] = choose_model_fields(model, args.model_kind, active);
wind_label = model_wind_label(model);
model_label = sprintf('%s %s sigma0', wind_label, model_kind);
if strcmp(wind_label, 'gmf_msm') && strcmp(model_kind, 'equilibrium')
    model_label = 'GMF baseline NRCS';
end

obs_lat = block_coords(model_lat, block);
obs_lon = block_coords(model_lon, block);
obs_shape = [numel(obs_lat), numel(obs_lon)];
obs_means = {nan(obs_shape, 'single'), nan(obs_shape, 'single')};
obs_counts = {zeros(obs_shape, 'single'), zeros(obs_shape, 'single')};
model_fields = {[], []};
valid_fractions = [0, 0];
limits = {[0, 1], [0, 1]};
observed_domain_mask = true(obs_shape);
for pol = find(active)
    observation = positive_sigma0(read_float32_grid(char(obs_paths{pol}), shape, args.endian));
    [obs_means{pol}, obs_counts{pol}] = block_nanmean(observation, block);
    model_fields{pol} = positive_sigma0(model.(keys{pol}));
    assert(isequal(size(model_fields{pol}), shape), 'Model %s has the wrong grid size.', keys{pol});
    valid_fractions(pol) = nnz(isfinite(observation)) / numel(observation);
    limits{pol} = combined_limits(obs_means{pol}, model_fields{pol}, [2, 98]);
    observed_domain_mask = observed_domain_mask & isfinite(obs_means{pol});
end
[obs_vv_mean, obs_hh_mean] = deal(obs_means{:});
[obs_vv_count, obs_hh_count] = deal(obs_counts{:});
[model_vv, model_hh] = deal(model_fields{:});
[vv_lim, hh_lim] = deal(limits{:});
[vv_key, hh_key] = deal(keys{:});

png_path = char(args.png);
png_dir = fileparts(png_path);
if ~isempty(png_dir) && exist(png_dir, 'dir') ~= 7
    mkdir(png_dir);
end
make_plot(png_path, obs_lon, obs_lat, model_lon, model_lat, ...
    obs_means, model_fields, limits, block, model_label, observed_domain_mask, active);

html_path = fullfile(char(args.vis_dir), char(args.html_name));
if exist(char(args.vis_dir), 'dir') ~= 7
    mkdir(char(args.vis_dir));
end
make_html(html_path, png_path, block);

result.input_shape = shape;
result.observed_block = block;
result.observed_block_shape = size(obs_vv_mean);
result.model_shape = shape;
result.endian = char(args.endian);
result.model_wind_input = wind_label;
result.model_kind = model_kind;
polarizations = {'VV', 'HH'};
result.polarizations = polarizations(active);
result.vv_key = vv_key;
result.hh_key = hh_key;
result.observed_lat = obs_lat;
result.observed_lon = obs_lon;
result.model_lat = model_lat;
result.model_lon = model_lon;
result.observed_vv_mean = obs_vv_mean;
result.observed_hh_mean = obs_hh_mean;
result.observed_vv_count = obs_vv_count;
result.observed_hh_count = obs_hh_count;
result.observed_domain_mask = observed_domain_mask;
result.model_vv_native = model_vv;
result.model_hh_native = model_hh;
result.vv_color_limits = vv_lim;
result.hh_color_limits = hh_lim;
result.observed_vv_valid_pixel_fraction = valid_fractions(1);
result.observed_hh_valid_pixel_fraction = valid_fractions(2);
result.observed_vv_mean_summary = summary_stats(obs_vv_mean);
result.observed_hh_mean_summary = summary_stats(obs_hh_mean);
result.modeled_vv_native_summary = summary_stats(model_vv);
result.modeled_hh_native_summary = summary_stats(model_hh);
result.png = png_path;
result.mat = char(args.mat);
result.html = html_path;

mat_path = char(args.mat);
mat_dir = fileparts(mat_path);
if ~isempty(mat_dir) && exist(mat_dir, 'dir') ~= 7
    mkdir(mat_dir);
end
save(mat_path, 'result', '-v7.3');

fprintf('input shape: %d x %d\n', shape(1), shape(2));
fprintf('observed block: %d\n', block);
fprintf('observed block shape: %d x %d\n', size(obs_vv_mean, 1), size(obs_vv_mean, 2));
fprintf('model shape: %d x %d\n', shape(1), shape(2));
fprintf('model wind input: %s\n', wind_label);
fprintf('model fields: %s, %s\n', vv_key, hh_key);
fprintf('VV color limits: %.8g %.8g\n', vv_lim(1), vv_lim(2));
fprintf('HH color limits: %.8g %.8g\n', hh_lim(1), hh_lim(2));
fprintf('observed VV valid pixel fraction: %.6f\n', result.observed_vv_valid_pixel_fraction);
fprintf('observed HH valid pixel fraction: %.6f\n', result.observed_hh_valid_pixel_fraction);
fprintf('saved PNG: %s\n', result.png);
fprintf('saved MAT: %s\n', result.mat);
fprintf('saved HTML: %s\n', result.html);
end

function model = load_result_struct(path)
loaded = load(char(path));
if isfield(loaded, 'result')
    model = loaded.result;
else
    model = loaded;
end
if ~isfield(model, 'lat') || ~isfield(model, 'lon')
    error('Model MAT must contain lat and lon fields');
end
end

function [keys, model_kind] = choose_model_fields(model, model_kind, active)
model_kind = validatestring(model_kind, {'auto', 'equilibrium', 'transient'});
keys = {'vv_sigma0', 'hh_sigma0'};
transient_keys = {'vv_sigma0_transient', 'hh_sigma0_transient'};
if strcmp(model_kind, 'auto')
    model_kind = 'equilibrium';
    if all(isfield(model, transient_keys(active)))
        model_kind = 'transient';
    end
end
if strcmp(model_kind, 'transient'), keys = transient_keys; end
for pol = find(active)
    assert(isfield(model, keys{pol}), 'Model MAT lacks %s.', keys{pol});
end
keys(~active) = {''};
end

function label = model_wind_label(model)
if isfield(model, 'nrcs_model') && strcmp(model.nrcs_model, 'isoguchi_shimada_2009_hh_bragg_vv')
    label = 'gmf_msm';
elseif isfield(model, 'wind_input')
    label = char(string(model.wind_input));
elseif isfield(model, 'model_wind_input')
    label = char(string(model.model_wind_input));
else
    label = 'model';
end
end

function arr = read_float32_grid(path, shape, endian)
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
    error('Could not open observed data file: %s', path);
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

function [out, count] = block_nanmean(a, block)
nr = floor(size(a, 1) / block) * block;
nc = floor(size(a, 2) / block) * block;
cropped = a(1:nr, 1:nc);
br = nr / block;
bc = nc / block;
x = reshape(cropped, block, br, block, bc);
finite = isfinite(x);
x(~finite) = 0;
count = single(reshape(sum(sum(finite, 1), 3), br, bc));
total = reshape(sum(sum(double(x), 1), 3), br, bc);
out = single(total ./ double(count));
out(count == 0) = NaN;
end

function coords = block_coords(values, block)
n = floor(numel(values) / block) * block;
x = reshape(double(values(1:n)), block, n / block);
coords = mean(x, 1).';
end

function limits = combined_limits(obs, model, percentiles)
obs = obs(:);
model = model(:);
vals = [double(obs(isfinite(obs))); double(model(isfinite(model)))];
if isempty(vals)
    limits = [0.0, 1.0];
    return
end
limits = prctile(vals, percentiles);
if any(~isfinite(limits)) || abs(limits(2) - limits(1)) <= eps(max(abs(limits)))
    center = median(vals, 'omitnan');
    pad = max(abs(center) .* 0.05, 1.0e-6);
    limits = [center - pad, center + pad];
end
end

function make_plot(path, obs_lon, obs_lat, model_lon, model_lat, ...
    observations, model_fields, limits, block, model_label, observed_domain_mask, active)
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1280 460*nnz(active)]);
tiledlayout(fig, nnz(active), 2, 'TileSpacing', 'compact', 'Padding', 'compact');
polarizations = {'VV', 'HH'};
for pol = find(active)
    plot_panel(obs_lon, obs_lat, observations{pol}, ...
        sprintf('Observed %s %dx%d mean [linear]', polarizations{pol}, block, block), ...
        limits{pol}, [], [], []);
    plot_panel(model_lon, model_lat, model_fields{pol}, ...
        sprintf('Modeled %s native grid (%s) [linear]', polarizations{pol}, model_label), ...
        limits{pol}, obs_lon, obs_lat, observed_domain_mask);
end
sgtitle(sprintf('Observed %dx%d mean and modeled native-grid sigma0 (%s), linear scale', ...
    block, block, model_label));
print(fig, path, '-dpng', '-r170');
close(fig);
end

function ax = plot_panel(lon, lat, data, title_text, limits, outline_lon, outline_lat, outline_mask)
ax = nexttile;
h = imagesc(lon, lat, data);
set(gca, 'YDir', 'normal');
set(h, 'AlphaData', isfinite(data));
axis image;
xlabel('longitude [degE]');
ylabel('latitude [degN]');
title(title_text, 'Interpreter', 'none');
colormap(gca, parula(256));
caxis(limits);
colorbar;
set(gca, 'Color', 'w');
if all(size(outline_mask) >= 2)
    mask = double(outline_mask);
    if max(mask(:), [], 'omitnan') > 0.5 && min(mask(:), [], 'omitnan') < 0.5
        hold(ax, 'on');
        contour(ax, outline_lon, outline_lat, mask, [0.5 0.5], ...
            'Color', 'k', 'LineWidth', 2.8);
        contour(ax, outline_lon, outline_lat, mask, [0.5 0.5], ...
            'Color', 'w', 'LineWidth', 1.7);
        hold(ax, 'off');
    end
end
end

function make_html(path, png_path, block)
fid = fopen(png_path, 'r');
if fid < 0
    error('Could not open PNG file: %s', png_path);
end
cleanup = onCleanup(@() fclose(fid));
bytes = fread(fid, inf, 'uint8=>uint8');
encoded = matlab.net.base64encode(bytes);
html = sprintf(['<div id="observed-block%d-model-native-vv-hh-outline" style="width:100%%;">\n' ...
    '  <figure style="margin:0;">\n' ...
    '    <img alt="Observed block averages and native modeled sigma0 in linear scale" ' ...
    'src="data:image/png;base64,%s" style="display:block;width:100%%;height:auto;border:1px solid var(--border);border-radius:8px;" />\n' ...
    '  </figure>\n' ...
    '</div>\n'], block, encoded);
out_dir = fileparts(path);
if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
fid_out = fopen(path, 'w', 'n', 'UTF-8');
if fid_out < 0
    error('Could not open HTML file: %s', path);
end
cleanup_out = onCleanup(@() fclose(fid_out));
fwrite(fid_out, html, 'char');
end

function s = summary_stats(a)
vals = double(a(isfinite(a)));
if isempty(vals)
    s.finite_fraction = 0.0;
    s.min = NaN;
    s.p2 = NaN;
    s.median = NaN;
    s.p98 = NaN;
    s.max = NaN;
    return
end
s.finite_fraction = numel(vals) ./ numel(a);
s.min = min(vals);
s.p2 = prctile(vals, 2);
s.median = median(vals);
s.p98 = prctile(vals, 98);
s.max = max(vals);
end
