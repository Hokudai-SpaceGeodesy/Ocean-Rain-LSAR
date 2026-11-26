function result = plot_nrcs_from_wind_netcdf(varargin)
%PLOT_NRCS_FROM_WIND_NETCDF Sea-only rain-free tilted L-band NRCS from u/v NetCDF.
%
% MATLAB counterpart of plot_nrcs_from_wind_netcdf.py.  It reads 10 m
% eastward/northward wind NetCDF files, downsamples by stride, applies the
% MSM 5 km land-sea mask, computes rain-free L-band VV/HH NRCS with long-wave
% tilt, then writes a PNG and MAT file.
%
% Example:
%   result = plot_nrcs_from_wind_netcdf();

default_model_dir = ['/Users/furuya/Documents/Codex/2026-05-09/' ...
    'yurovskaya-et-al-2013-appendix-b'];

p = inputParser;
addParameter(p, 'u_file', '21090715_u10.nc');
addParameter(p, 'v_file', '21090715_v10.nc');
addParameter(p, 'u_var', '');
addParameter(p, 'v_var', '');
addParameter(p, 'stride', 2);
addParameter(p, 'incidence', 31.0);
addParameter(p, 'radar_azimuth', 77.5);
addParameter(p, 'wavelength', 0.23);
addParameter(p, 'u10_step', 0.25);
addParameter(p, 'azimuth_step', 5.0);
addParameter(p, 'landsea', 'LANDSEA.MSM_5K');
addParameter(p, 'model_dir', default_model_dir);
addParameter(p, 'outdir', 'outputs');
addParameter(p, 'tilt_num_points', 101);
addParameter(p, 'tilt_k_max', 10.0);
addParameter(p, 'inverse_wave_age_tilt', 1.5);
addParameter(p, 'wind_input', 'yurovskaya_a2');
parse(p, varargin{:});
args = p.Results;
args.wind_input = lower(char(args.wind_input));
if ~ismember(args.wind_input, {'yurovskaya_a2', 'cp06_eq6'})
    error('wind_input must be yurovskaya_a2 or cp06_eq6');
end

addpath(char(args.model_dir));
if exist(args.outdir, 'dir') ~= 7
    mkdir(args.outdir);
end

[u_full, lat, lon, u_var_name] = read_wind_2d(args.u_file, args.u_var, 'u');
[v_full, lat_v, lon_v, v_var_name] = read_wind_2d(args.v_file, args.v_var, 'v');
if numel(lat) ~= numel(lat_v) || any(lat(:) ~= lat_v(:)) || ...
        numel(lon) ~= numel(lon_v) || any(lon(:) ~= lon_v(:))
    error('u and v grids do not match');
end

stride = double(args.stride);
u = double(u_full(1:stride:end, 1:stride:end));
v = double(v_full(1:stride:end, 1:stride:end));
lat_ds = double(lat(1:stride:end));
lon_ds = double(lon(1:stride:end));

speed = hypot(u, v);
downwind_deg = mod(rad2deg(atan2(u, v)) + 360.0, 360.0);
relative_azimuth_deg = wrap_180(args.radar_azimuth - downwind_deg);

u10_max = max(speed(:), [], 'omitnan');
u10_bins = 0:args.u10_step:(ceil(u10_max ./ args.u10_step) .* args.u10_step + args.u10_step);
azimuth_bins_deg = -180.0:args.azimuth_step:180.0;

fprintf('Building lookup: %d wind bins x %d azimuth bins\n', ...
    numel(u10_bins), numel(azimuth_bins_deg));
[vv_lookup, hh_lookup, tilt_mss_lookup] = build_lookup( ...
    u10_bins, azimuth_bins_deg, args.incidence, args.wavelength, ...
    args.tilt_num_points, args.tilt_k_max, args.inverse_wave_age_tilt, ...
    args.wind_input);

iu = nearest_indices(speed, u10_bins);
ia = nearest_indices(relative_azimuth_deg, azimuth_bins_deg);
vv_sigma0 = vv_lookup(sub2ind(size(vv_lookup), iu, ia));
hh_sigma0 = hh_lookup(sub2ind(size(hh_lookup), iu, ia));
vv_sigma0_db = db_from_sigma0(vv_sigma0);
hh_sigma0_db = db_from_sigma0(hh_sigma0);

sea_mask = true(size(speed));
if ~isempty(args.landsea) && exist(char(args.landsea), 'file') == 2
    sea_mask = read_landsea_mask(char(args.landsea), size(u_full), stride);
end

speed_plot = speed;
vv_plot = vv_sigma0_db;
hh_plot = hh_sigma0_db;
speed_plot(~sea_mask) = NaN;
vv_plot(~sea_mask) = NaN;
hh_plot(~sea_mask) = NaN;

result.u_var = u_var_name;
result.v_var = v_var_name;
result.lat = lat_ds;
result.lon = lon_ds;
result.u = u;
result.v = v;
result.speed = speed;
result.downwind_deg = downwind_deg;
result.relative_azimuth_deg = relative_azimuth_deg;
result.vv_sigma0 = vv_sigma0;
result.hh_sigma0 = hh_sigma0;
result.vv_sigma0_db = vv_sigma0_db;
result.hh_sigma0_db = hh_sigma0_db;
result.sea_mask = sea_mask;
result.u10_bins = u10_bins;
result.azimuth_bins_deg = azimuth_bins_deg;
result.vv_lookup = vv_lookup;
result.hh_lookup = hh_lookup;
result.tilt_mss_lookup = tilt_mss_lookup;
result.incidence_deg = args.incidence;
result.radar_azimuth_deg = args.radar_azimuth;
result.wavelength_m = args.wavelength;
result.wind_input = args.wind_input;
result.bragg_directions = 'two_sided_mean';

suffix = '_sea_masked';
wind_suffix = '';
if ~strcmp(args.wind_input, 'yurovskaya_a2')
    wind_suffix = ['_', args.wind_input];
end
mat_path = fullfile(args.outdir, ['nrcs_lband_japan_21090715_stride2' suffix wind_suffix '_matlab.mat']);
png_path = fullfile(args.outdir, ['nrcs_lband_japan_21090715_stride2' suffix wind_suffix '_matlab.png']);
save(mat_path, 'result', '-v7.3');
make_plot(png_path, lon_ds, lat_ds, speed_plot, vv_plot, hh_plot);

fprintf('u variable: %s\n', u_var_name);
fprintf('v variable: %s\n', v_var_name);
fprintf('grid: %d x %d\n', size(speed, 1), size(speed, 2));
fprintf('sea fraction: %.6f\n', mean(sea_mask(:)));
fprintf('U10 range: %.6g %.6g m/s\n', min(speed(:), [], 'omitnan'), max(speed(:), [], 'omitnan'));
fprintf('sea-only VV dB range: %.6g %.6g\n', min(vv_plot(:), [], 'omitnan'), max(vv_plot(:), [], 'omitnan'));
fprintf('sea-only HH dB range: %.6g %.6g\n', min(hh_plot(:), [], 'omitnan'), max(hh_plot(:), [], 'omitnan'));
fprintf('wind_input: %s\n', args.wind_input);
fprintf('saved MAT: %s\n', mat_path);
fprintf('saved PNG: %s\n', png_path);
end

function [data_lat_lon, lat, lon, var_name] = read_wind_2d(path, requested_var, prefix)
info = ncinfo(path);
names = {info.Variables.Name};
if isempty(requested_var)
    data_names = {};
    for i = 1:numel(info.Variables)
        if numel(info.Variables(i).Size) >= 2 && ...
                ~any(strcmp(info.Variables(i).Name, {'latitude', 'longitude', 'time'}))
            data_names{end + 1} = info.Variables(i).Name; %#ok<AGROW>
        end
    end
    if numel(data_names) == 1
        var_name = data_names{1};
    else
        match = startsWith(lower(data_names), lower(prefix));
        if any(match)
            var_name = data_names{find(match, 1)};
        else
            error('Could not infer %s variable in %s', prefix, path);
        end
    end
else
    var_name = char(requested_var);
end
if ~any(strcmp(names, var_name))
    error('Variable %s not found in %s', var_name, path);
end

lat = double(ncread(path, 'latitude'));
lon = double(ncread(path, 'longitude'));
raw = ncread(path, var_name);
raw = squeeze(raw);
if isequal(size(raw), [numel(lon), numel(lat)])
    data_lat_lon = raw.';
elseif isequal(size(raw), [numel(lat), numel(lon)])
    data_lat_lon = raw;
else
    error('Unexpected variable shape for %s: %s', var_name, mat2str(size(raw)));
end
end

function [vv, hh, mss_lookup] = build_lookup( ...
    u10_bins, azimuth_bins_deg, incidence_deg, wavelength_m, ...
    tilt_num_points, tilt_k_max, inverse_wave_age_tilt, wind_input)
theta0 = deg2rad(incidence_deg);
kem = 2.0 .* pi ./ wavelength_m;
bragg_constant = 16.0 .* pi;
params = yurovskaya2013('params');

phi = linspace(0.0, 2.0 .* pi, 361);
k = logspace(log10(2.0), log10(3000.0), 800).';
logk = log(k);
tilt_k = logspace(log10(1.0e-3), log10(tilt_k_max), 600).';
azimuth_rad = deg2rad(azimuth_bins_deg);

vv = NaN(numel(u10_bins), numel(azimuth_bins_deg));
hh = vv;
mss_lookup = zeros(size(vv));

for iu = 1:numel(u10_bins)
    u10 = u10_bins(iu);
    if u10 < 0.05
        continue
    end
    spec = yurovskaya2013('spectrum', k, ...
        'phi', phi, ...
        'u10', u10, ...
        'rain_rate_mm_per_h', 0.0, ...
        'wind_input', wind_input);
    [phi_ext, b_ext] = periodic_spectrum_grid(phi, spec.B);
    long_out = yurovskaya2013('donelan_long_wave_spectrum', tilt_k, phi, ...
        'u10', u10, ...
        'inverse_wave_age', inverse_wave_age_tilt, ...
        'params', params);
    s_long = long_out.S_long;

    for ia = 1:numel(azimuth_rad)
        look = azimuth_rad(ia);
        angle = angle_wrap(phi - look);
        integrand = tilt_k.^2 .* s_long .* cos(angle).^2;
        by_k = trapz(phi, integrand, 2);
        mss = trapz(tilt_k, by_k);
        mss_lookup(iu, ia) = mss;
        [slopes, weights] = tilt_weights(mss, tilt_num_points, 5.0);
        sigma_vv = 0.0;
        sigma_hh = 0.0;
        for islope = 1:numel(slopes)
            theta = theta0 - slopes(islope);
            if theta <= 0.0 || theta >= 0.5 .* pi
                continue
            end
            kb = 2.0 .* kem .* sin(theta);
            b_forward = interp2(phi_ext, logk, b_ext, ...
                mod(look, 2.0 .* pi), log(kb), 'linear', 0.0);
            b_reverse = interp2(phi_ext, logk, b_ext, ...
                mod(look + pi, 2.0 .* pi), log(kb), 'linear', 0.0);
            b = 0.5 .* (b_forward + b_reverse);
            height = max(b, 0.0) ./ kb.^4;
            gvv = pol_factor(theta, 'VV');
            ghh = pol_factor(theta, 'HH');
            common = weights(islope) .* bragg_constant .* kem.^4 .* ...
                cos(theta).^4 .* height;
            sigma_vv = sigma_vv + common .* abs(gvv).^2;
            sigma_hh = sigma_hh + common .* abs(ghh).^2;
        end
        vv(iu, ia) = sigma_vv;
        hh(iu, ia) = sigma_hh;
    end
    if mod(iu, 10) == 0 || iu == numel(u10_bins)
        fprintf('  lookup wind bin %d/%d\n', iu, numel(u10_bins));
    end
end
end

function [phi_ext, values_ext] = periodic_spectrum_grid(phi, values)
phi_mod = mod(phi(:).', 2.0 .* pi);
[phi_sorted, order] = sort(phi_mod);
values_sorted = values(:, order);
[phi_unique, unique_idx] = unique(phi_sorted, 'stable');
values_unique = values_sorted(:, unique_idx);
phi_ext = [phi_unique, phi_unique(1) + 2.0 .* pi];
values_ext = [values_unique, values_unique(:, 1)];
end

function [slopes, weights] = tilt_weights(mss, num_points, grid_std)
if mss <= 0.0
    slopes = 0.0;
    weights = 1.0;
    return
end
count = max(double(num_points), 3);
if mod(count, 2) == 0
    count = count + 1;
end
slope_std = sqrt(mss);
slopes = linspace(-grid_std .* slope_std, grid_std .* slope_std, count);
pdf = exp(-0.5 .* (slopes ./ slope_std).^2);
trapz_weights = ones(size(slopes));
trapz_weights(1) = 0.5;
trapz_weights(end) = 0.5;
weights = pdf .* trapz_weights .* (slopes(2) - slopes(1));
weights = weights ./ sum(weights);
end

function gpol = pol_factor(theta, polarization)
epsr = 70.0 - 40.0i;
sin_theta = sin(theta);
cos_theta = cos(theta);
root = sqrt(epsr - sin_theta.^2);
switch lower(polarization)
    case 'hh'
        gpol = (epsr - 1.0) ./ (cos_theta + root).^2;
    case 'vv'
        numerator = (epsr - 1.0) .* (epsr .* (1.0 + sin_theta.^2) - sin_theta.^2);
        gpol = numerator ./ (epsr .* cos_theta + root).^2;
    otherwise
        error('polarization must be VV or HH');
end
end

function db = db_from_sigma0(sigma0)
db = NaN(size(sigma0));
mask = sigma0 > 0.0;
db(mask) = 10.0 .* log10(sigma0(mask));
end

function idx = nearest_indices(values, bins)
idx = interp1(bins, 1:numel(bins), values, 'nearest', 'extrap');
idx = min(max(round(idx), 1), numel(bins));
end

function sea_mask = read_landsea_mask(path, full_shape, stride)
fid = fopen(path, 'r', 'ieee-be');
if fid < 0
    error('Could not open land-sea mask: %s', path);
end
cleanup = onCleanup(@() fclose(fid));
raw = fread(fid, prod(full_shape), 'float32=>double');
if numel(raw) ~= prod(full_shape)
    error('LANDSEA mask has %d values, expected %d', numel(raw), prod(full_shape));
end
land_fraction = reshape(raw, full_shape(2), full_shape(1)).';
land_fraction = flipud(land_fraction);
land_mask = land_fraction(1:stride:end, 1:stride:end) > 0.5;
sea_mask = ~land_mask;
end

function make_plot(path, lon, lat, speed, vv_db, hh_db)
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1450 500]);
tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
plot_panel(lon, lat, speed, 'U10 [m/s]', parula(256), []);
plot_panel(lon, lat, vv_db, 'VV NRCS [dB]', hot(256), percentile_limits(vv_db));
plot_panel(lon, lat, hh_db, 'HH NRCS [dB]', hot(256), percentile_limits(hh_db));
sgtitle('Sea-only rain-free tilted L-band NRCS, incidence 31 deg, radar azimuth 77.5 deg');
print(fig, path, '-dpng', '-r180');
close(fig);
end

function plot_panel(lon, lat, data, label, cmap, limits)
nexttile;
h = imagesc(lon, lat, data);
set(gca, 'YDir', 'normal');
set(h, 'AlphaData', isfinite(data));
axis image;
xlabel('longitude [degE]');
ylabel('latitude [degN]');
title(label);
colormap(gca, cmap);
if ~isempty(limits)
    caxis(limits);
end
colorbar;
set(gca, 'Color', 'w');
end

function limits = percentile_limits(data)
values = data(isfinite(data));
if isempty(values)
    limits = [];
else
    limits = prctile(values, [2, 98]);
    if any(~isfinite(limits)) || limits(2) <= limits(1)
        center = median(values, 'omitnan');
        pad = max(abs(center) .* 0.05, 1.0e-6);
        limits = [center - pad, center + pad];
    end
end
end

function angle = wrap_180(angle_deg)
angle = mod(angle_deg + 180.0, 360.0) - 180.0;
end

function a = angle_wrap(a)
a = mod(a + pi, 2.0 .* pi) - pi;
end
