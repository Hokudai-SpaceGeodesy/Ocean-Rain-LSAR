function result = plot_observed_block30_model_native_vv_hh(varargin)
%PLOT_OBSERVED_BLOCK30_MODEL_NATIVE_VV_HH Plot observed block means and model.
%
% MATLAB counterpart of plot_observed_block30_model_native_vv_hh.py.
% Observed VV/HH sigma0 binary files are block-averaged, while modeled
% VV/HH sigma0 are shown on the native high-resolution grid.

script_dir = fileparts(mfilename('fullpath'));  % matlab/scripts
matlab_dir = fileparts(script_dir);
repo_root = fileparts(matlab_dir);

default_vis_dir = fullfile(repo_root, 'outputs', 'vis');

p = inputParser;
addParameter(p, 'obs_hh', '210907_HH.mli.eqa');
addParameter(p, 'obs_vv', '210907_VV.mli.eqa');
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

model = load_result_struct(args.model_mat);
model_lat = double(model.lat(:));
model_lon = double(model.lon(:));
shape = [numel(model_lat), numel(model_lon)];
block = double(args.block);
if block < 1 || fix(block) ~= block
    error('block must be a positive integer');
end

obs_hh = positive_sigma0(read_float32_grid(char(args.obs_hh), shape, args.endian));
obs_vv = positive_sigma0(read_float32_grid(char(args.obs_vv), shape, args.endian));
[vv_key, hh_key, model_label] = choose_model_fields(model, args.model_kind);
model_hh = positive_sigma0(single(model.(hh_key)));
model_vv = positive_sigma0(single(model.(vv_key)));
wind_label = model_wind_label(model);

[obs_hh_mean, obs_hh_count] = block_nanmean(obs_hh, block);
[obs_vv_mean, obs_vv_count] = block_nanmean(obs_vv, block);
obs_lat = block_coords(model_lat, block);
obs_lon = block_coords(model_lon, block);
observed_domain_mask = isfinite(obs_vv_mean) & isfinite(obs_hh_mean);

vv_lim = combined_limits(obs_vv_mean, model_vv, [2, 98]);
hh_lim = combined_limits(obs_hh_mean, model_hh, [2, 98]);

png_path = char(args.png);
png_dir = fileparts(png_path);
if ~isempty(png_dir) && exist(png_dir, 'dir') ~= 7
    mkdir(png_dir);
end
make_plot(png_path, obs_lon, obs_lat, model_lon, model_lat, ...
    obs_vv_mean, obs_hh_mean, model_vv, model_hh, vv_lim, hh_lim, ...
    block, sprintf('%s %s', wind_label, model_label), observed_domain_mask);

html_path = fullfile(char(args.vis_dir), char(args.html_name));
if exist(char(args.vis_dir), 'dir') ~= 7
    mkdir(char(args.vis_dir));
end
make_html(html_path, png_path, block);

result.input_shape = shape;
result.observed_block = block;
result.observed_block_shape = size(obs_vv_mean);
result.model_shape = size(model_vv);
result.endian = char(args.endian);
result.model_wind_input = wind_label;
result.model_kind = char(args.model_kind);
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
result.observed_vv_valid_pixel_fraction = nnz(isfinite(obs_vv)) ./ numel(obs_vv);
result.observed_hh_valid_pixel_fraction = nnz(isfinite(obs_hh)) ./ numel(obs_hh);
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
fprintf('model shape: %d x %d\n', size(model_vv, 1), size(model_vv, 2));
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

function [vv_key, hh_key, label] = choose_model_fields(model, model_kind)
model_kind = lower(char(model_kind));
if strcmp(model_kind, 'auto')
    if isfield(model, 'vv_sigma0_transient')
        model_kind = 'transient';
    else
        model_kind = 'equilibrium';
    end
end
switch model_kind
    case 'transient'
        vv_key = 'vv_sigma0_transient';
        hh_key = 'hh_sigma0_transient';
        label = 'transient sigma0';
    case 'equilibrium'
        vv_key = 'vv_sigma0';
        hh_key = 'hh_sigma0';
        label = 'equilibrium sigma0';
    otherwise
        error('model_kind must be auto, equilibrium, or transient');
end
if ~isfield(model, vv_key) || ~isfield(model, hh_key)
    error('Requested model fields are not present in model MAT file');
end
end

function label = model_wind_label(model)
if isfield(model, 'wind_input')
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
count = single(squeeze(sum(sum(finite, 1), 3)));
total = squeeze(sum(sum(double(x), 1), 3));
out = single(total ./ double(count));
out(count == 0) = NaN;
end

function coords = block_coords(values, block)
n = floor(numel(values) / block) * block;
x = reshape(double(values(1:n)), block, n / block);
coords = mean(x, 1).';
end

function limits = combined_limits(obs, model, percentiles)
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
    obs_vv, obs_hh, model_vv, model_hh, vv_lim, hh_lim, block, model_label, observed_domain_mask)
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1280 920]);
tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
plot_panel(obs_lon, obs_lat, obs_vv, sprintf('Observed VV %dx%d mean [linear]', block, block), vv_lim, [], [], []);
plot_panel(model_lon, model_lat, model_vv, sprintf('Modeled VV native grid (%s) [linear]', model_label), ...
    vv_lim, obs_lon, obs_lat, observed_domain_mask);
plot_panel(obs_lon, obs_lat, obs_hh, sprintf('Observed HH %dx%d mean [linear]', block, block), hh_lim, [], [], []);
plot_panel(model_lon, model_lat, model_hh, sprintf('Modeled HH native grid (%s) [linear]', model_label), ...
    hh_lim, obs_lon, obs_lat, observed_domain_mask);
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
if ~isempty(outline_mask)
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
    '    <img alt="Observed block averaged and native modeled VV and HH sigma0 in linear scale" ' ...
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
