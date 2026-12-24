function result = plot_observed_over_corrected_model_db_vv_hh(varargin)
%PLOT_OBSERVED_OVER_CORRECTED_MODEL_DB_VV_HH Plot observed/model sigma0 ratio.
%
% Supply obs_hh only for HH, obs_vv only for VV, or both for dual polarization.
% MATLAB counterpart of plot_observed_over_corrected_model_db_vv_hh.py.
% The model input is a MAT file containing either a result struct or flat
% fields with lat/lon and sigma0 arrays.  If transient sigma0 fields exist,
% they are used automatically.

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
addParameter(p, 'endian', 'big');
addParameter(p, 'land_mask', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'block', 1, @(x) isnumeric(x) && isscalar(x) && isreal(x) && ...
    isfinite(x) && x >= 1 && x == fix(x));
addParameter(p, 'geotiff_prefix', "");
addParameter(p, 'landsea', 'LANDSEA.MSM_5K');
addParameter(p, 'u', '21090715_u10.nc');
addParameter(p, 'max_plot_pixels', 1800);
addParameter(p, 'limit_percentile', 98.0);
addParameter(p, 'db_limit', []);
addParameter(p, 'out', 'outputs/observed_over_corrected_model_db_vv_hh_matlab.png');
parse(p, varargin{:});
args = p.Results;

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

defaultObservations = all(ismember({'obs_vv', 'obs_hh'}, p.UsingDefaults));
[args, active, model_vv_raw, model_hh_raw, vv_key, hh_key, factor_label] = ...
    select_nrcs_channels(args, model, shape, defaultObservations);
obs_vv = positive_sigma0(read_float32_grid(char(args.obs_vv), shape, args.endian));
obs_hh = positive_sigma0(read_float32_grid(char(args.obs_hh), shape, args.endian));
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

mode = lower(char(args.correction_mode));
ratio_names = {};
ratio_labels = {};
ratio_arrays = {};
if strcmp(mode, 'factor') || strcmp(mode, 'both')
    valid_vv = base_valid_vv & isfinite(model_vv_factor) & model_vv_factor > 0;
    valid_hh = base_valid_hh & isfinite(model_hh_factor) & model_hh_factor > 0;
    ratio_vv_db = NaN(shape, 'single');
    ratio_hh_db = NaN(shape, 'single');
    ratio_vv_db(valid_vv) = single(10.0 .* log10(double(obs_vv(valid_vv)) ./ double(model_vv_factor(valid_vv))));
    ratio_hh_db(valid_hh) = single(10.0 .* log10(double(obs_hh(valid_hh)) ./ double(model_hh_factor(valid_hh))));
    ratio_names{end + 1} = 'factor'; %#ok<AGROW>
    ratio_labels{end + 1} = factor_label; %#ok<AGROW>
    ratio_arrays{end + 1} = ratio_vv_db; %#ok<AGROW>
    ratio_arrays{end + 1} = ratio_hh_db; %#ok<AGROW>
end
if strcmp(mode, 'uniform') || strcmp(mode, 'both')
    valid_vv = base_valid_vv & isfinite(model_vv_uniform) & model_vv_uniform > 0;
    valid_hh = base_valid_hh & isfinite(model_hh_uniform) & model_hh_uniform > 0;
    ratio_vv_db = NaN(shape, 'single');
    ratio_hh_db = NaN(shape, 'single');
    ratio_vv_db(valid_vv) = single(10.0 .* log10(double(obs_vv(valid_vv)) ./ double(model_vv_uniform(valid_vv))));
    ratio_hh_db(valid_hh) = single(10.0 .* log10(double(obs_hh(valid_hh)) ./ double(model_hh_uniform(valid_hh))));
    ratio_names{end + 1} = 'uniform'; %#ok<AGROW>
    ratio_labels{end + 1} = 'uniform model'; %#ok<AGROW>
    ratio_arrays{end + 1} = ratio_vv_db; %#ok<AGROW>
    ratio_arrays{end + 1} = ratio_hh_db; %#ok<AGROW>
end
if isempty(ratio_names)
    error('correction_mode must be factor, uniform, or both');
end

if block > 1
    rows = 1:(block * output_shape(1));
    cols = 1:(block * output_shape(2));
    for i = 1:numel(ratio_arrays)
        values = ratio_arrays{i};
        windows = reshape(values(rows, cols), block, output_shape(1), block, output_shape(2));
        % Joint mean over valid pixels across both block dimensions.
        windows = reshape(permute(windows, [1 3 2 4]), block^2, []);
        windows(~isfinite(windows)) = NaN;
        ratio_arrays{i} = reshape(single(mean(double(windows), 1, 'omitnan')), output_shape);
    end
    lat = mean(reshape(lat(rows), block, []), 1).';
    lon = mean(reshape(lon(cols), block, []), 1).';
end

if isempty(args.db_limit)
    limit = symmetric_limit(ratio_arrays, args.limit_percentile);
else
    limit = double(args.db_limit);
end

[lat_p, lon_p, arrays_p, step] = downsample_for_plot(lat, lon, ...
    ratio_arrays, args.max_plot_pixels);

out_path = char(args.out);
out_dir = fileparts(out_path);
if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

ncols = numel(ratio_names);
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 840 .* ncols 1000]);
layout = tiledlayout(fig, nnz(active), ncols, 'TileSpacing', 'compact', 'Padding', 'compact');
channels = {'VV', 'HH'};
for i = 1:ncols
    for pol = find(active)
        row = nnz(active(1:pol));
        nexttile(layout, (row-1)*ncols + i);
        plot_db_panel(lon_p, lat_p, arrays_p{2*(i-1)+pol}, ...
            sprintf('10 log10(Observed / %s) %s [dB]', ratio_labels{i}, channels{pol}), limit);
    end
end
averaging = '';
if block > 1, averaging = sprintf(', %dx%d block mean', block, block); end
sgtitle(sprintf('Observed/model ratio in dB%s, common scale +/-%.3g dB, plot decimation %dx', ...
    averaging, limit, step));
print(fig, out_path, '-dpng', '-r180');
close(fig);

result.png = out_path;
result.land_mask_applied = args.land_mask;
result.geotiffs = strings(0, 1);
result.model = char(args.model);
result.vv_key = vv_key;
result.hh_key = hh_key;
polarizations = {'VV', 'HH'};
result.polarizations = polarizations(active);
result.correction_mode = mode;
result.vv_factor = args.vv_factor;
result.hh_factor = args.hh_factor;
result.vv_uniform_sigma0 = vv_uniform_value;
result.hh_uniform_sigma0 = hh_uniform_value;
result.db_color_limits = [-limit, limit];
result.valid_vv_fraction = mean(base_valid_vv(:));
result.valid_hh_fraction = mean(base_valid_hh(:));
result.block = block;
result.output_shape = output_shape;
result.plot_decimation = step;
for i = 1:ncols
    result.([ratio_names{i}, '_vv_db_summary']) = summary_stats(ratio_arrays{2 .* i - 1});
    result.([ratio_names{i}, '_hh_db_summary']) = summary_stats(ratio_arrays{2 .* i});
end

if strlength(string(args.geotiff_prefix)) > 0
    fields = struct();
    for i = 1:ncols
        for pol = find(active)
            key = sprintf('%s_ratio_%s_db', ratio_names{i}, lower(polarizations{pol}));
            fields.(key) = ratio_arrays{2*(i-1)+pol};
        end
    end
    result.geotiffs = write_nrcs_geotiffs(args.geotiff_prefix, lat, lon, fields);
end

fprintf('png: %s\n', result.png);
fprintf('model: %s\n', result.model);
fprintf('vv key: %s\n', result.vv_key);
fprintf('hh key: %s\n', result.hh_key);
fprintf('correction mode: %s\n', result.correction_mode);
fprintf('vv_factor: %.12g\n', result.vv_factor);
fprintf('hh_factor: %.12g\n', result.hh_factor);
fprintf('vv_uniform_sigma0: %.12g\n', result.vv_uniform_sigma0);
fprintf('hh_uniform_sigma0: %.12g\n', result.hh_uniform_sigma0);
fprintf('db color limits: %.6g %.6g\n', result.db_color_limits(1), result.db_color_limits(2));
fprintf('valid VV fraction: %.6f\n', result.valid_vv_fraction);
fprintf('valid HH fraction: %.6f\n', result.valid_hh_fraction);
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

function limit = symmetric_limit(arrays, percentile)
vals = [];
for i = 1:numel(arrays)
    a = arrays{i};
    vals = [vals; abs(double(a(isfinite(a))))]; %#ok<AGROW>
end
if isempty(vals)
    limit = 1.0;
else
    limit = prctile(vals, percentile);
    if ~isfinite(limit) || limit <= 0.0
        limit = 1.0;
    end
end
end

function plot_db_panel(lon, lat, data, title_text, limit)
h = imagesc(lon, lat, data);
set(gca, 'YDir', 'normal');
set(h, 'AlphaData', isfinite(data));
axis image;
xlabel('longitude [degE]');
ylabel('latitude [degN]');
title(title_text);
colormap(gca, redblue_colormap(256));
caxis([-limit, limit]);
colorbar;
set(gca, 'Color', 'w');
end

function cmap = redblue_colormap(n)
if nargin < 1
    n = 256;
end
x = linspace(0, 1, n).';
blue = [49, 54, 149] ./ 255;
white = [1, 1, 1];
red = [165, 0, 38] ./ 255;
cmap = zeros(n, 3);
for i = 1:n
    if x(i) < 0.5
        t = x(i) ./ 0.5;
        cmap(i, :) = (1 - t) .* blue + t .* white;
    else
        t = (x(i) - 0.5) ./ 0.5;
        cmap(i, :) = (1 - t) .* white + t .* red;
    end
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
