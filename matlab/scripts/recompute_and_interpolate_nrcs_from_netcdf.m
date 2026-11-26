function result = recompute_and_interpolate_nrcs_from_netcdf(varargin)
%RECOMPUTE_AND_INTERPOLATE_NRCS_FROM_NETCDF Recompute regional NRCS and interpolate.
%
% MATLAB counterpart of recompute_and_interpolate_nrcs_from_netcdf.py.
% It reads the full-resolution NetCDF u/v wind fields, recomputes rain-free
% tilted L-band VV/HH NRCS on the nearby 5 km source grid, then interpolates
% the result onto the requested high-resolution latitude/longitude grid.
%
% By default, land and sea are both kept.  Set 'mask_land', true to use
% LANDSEA.MSM_5K and write NaN over land.
%
% Example:
%   result = recompute_and_interpolate_nrcs_from_netcdf( ...
%       'nw_lat', 33.5, 'nw_lon', 129.15, ...
%       'nlat', 4968, 'nlon', 3213, ...
%       'dlat', 0.000278, 'dlon', 0.000278, ...
%       'out_prefix', 'outputs/nrcs_hires_kyushu210907_matlab');
%
% Range-varying incidence example:
%   result = recompute_and_interpolate_nrcs_from_netcdf( ...
%       'incidence_mode', 'range-azimuth', ...
%       'near_incidence', 26.0, 'far_incidence', 32.0, ...
%       'radar_azimuth', 77.5, ...
%       'nw_lat', 33.5, 'nw_lon', 129.15, ...
%       'nlat', 4968, 'nlon', 3213, ...
%       'dlat', 0.000278, 'dlon', 0.000278, ...
%       'out_prefix', 'outputs/nrcs_hires_variable_incidence');

script_dir = fileparts(mfilename('fullpath'));  % matlab/scripts
matlab_dir = fileparts(script_dir);
repo_root = fileparts(matlab_dir);

default_model_dir = fullfile(matlab_dir, 'src');

p = inputParser;
addParameter(p, 'u_file', '21090715_u10.nc');
addParameter(p, 'v_file', '21090715_v10.nc');
addParameter(p, 'u_var', '');
addParameter(p, 'v_var', '');
addParameter(p, 'landsea', 'LANDSEA.MSM_5K');
addParameter(p, 'mask_land', false);
addParameter(p, 'nw_lat', 33.5);
addParameter(p, 'nw_lon', 129.15);
addParameter(p, 'nlat', 4968);
addParameter(p, 'nlon', 3213);
addParameter(p, 'dlat', 0.000278);
addParameter(p, 'dlon', 0.000278);
addParameter(p, 'out_prefix', 'outputs/nrcs_hires_kyushu210907_matlab');
addParameter(p, 'incidence', 36.5);
addParameter(p, 'incidence_mode', 'constant');
addParameter(p, 'near_incidence', []);
addParameter(p, 'far_incidence', []);
addParameter(p, 'range_azimuth', []);
addParameter(p, 'incidence_samples', 3);
addParameter(p, 'radar_azimuth', 77.5);
addParameter(p, 'wavelength', 0.23);
addParameter(p, 'u10_step', 0.25);
addParameter(p, 'azimuth_step', 5.0);
addParameter(p, 'model_dir', default_model_dir);
addParameter(p, 'rows_per_chunk', 256);
addParameter(p, 'tilt_num_points', 101);
addParameter(p, 'tilt_k_max', 10.0);
addParameter(p, 'inverse_wave_age_tilt', 1.5);
addParameter(p, 'long_wave_direction_offset_deg', 0.0);
addParameter(p, 'wind_input', 'yurovskaya_a2');
addParameter(p, 'tau_eff', 0.0);
parse(p, varargin{:});
args = p.Results;
args.wind_input = lower(char(args.wind_input));
args.incidence_mode = lower(char(args.incidence_mode));
if ~ismember(args.wind_input, {'yurovskaya_a2', 'cp06_eq6'})
    error('wind_input must be yurovskaya_a2 or cp06_eq6');
end
if ~ismember(args.incidence_mode, {'constant', 'range-azimuth'})
    error('incidence_mode must be constant or range-azimuth');
end
if strcmp(args.incidence_mode, 'range-azimuth')
    if isempty(args.near_incidence) || isempty(args.far_incidence)
        error(['near_incidence and far_incidence are required when ' ...
            'incidence_mode is range-azimuth']);
    end
    if ~(isscalar(args.near_incidence) && isscalar(args.far_incidence) && ...
            args.near_incidence > 0.0 && ...
            args.near_incidence < args.far_incidence && ...
            args.far_incidence < 90.0)
        error('Require 0 < near_incidence < far_incidence < 90');
    end
    if ~isscalar(args.incidence_samples) || args.incidence_samples < 2 || ...
            args.incidence_samples ~= round(args.incidence_samples)
        error('incidence_samples must be an integer of at least 2');
    end
elseif ~isscalar(args.incidence) || args.incidence <= 0.0 || args.incidence >= 90.0
    error('incidence must be between 0 and 90 degrees');
end
if isempty(args.range_azimuth)
    range_azimuth_deg = args.radar_azimuth;
else
    range_azimuth_deg = args.range_azimuth;
end
if ~isscalar(range_azimuth_deg) || ~isfinite(range_azimuth_deg)
    error('range_azimuth must be a finite numeric scalar');
end
if ~isscalar(args.long_wave_direction_offset_deg) || ...
        ~isnumeric(args.long_wave_direction_offset_deg) || ...
        ~isfinite(args.long_wave_direction_offset_deg)
    error('long_wave_direction_offset_deg must be a finite numeric scalar');
end

addpath(char(args.model_dir));
[out_dir, ~, ~] = fileparts(char(args.out_prefix));
if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

target_lat = args.nw_lat - (0:double(args.nlat) - 1) .* abs(args.dlat);
target_lon = args.nw_lon + (0:double(args.nlon) - 1) .* abs(args.dlon);

[u_full, full_lat, full_lon, u_var_name] = read_wind_2d(args.u_file, args.u_var, 'u');
[v_full, full_lat_v, full_lon_v, v_var_name] = read_wind_2d(args.v_file, args.v_var, 'v');
if numel(full_lat) ~= numel(full_lat_v) || any(full_lat(:) ~= full_lat_v(:)) || ...
        numel(full_lon) ~= numel(full_lon_v) || any(full_lon(:) ~= full_lon_v(:))
    error('u and v grids do not match');
end

[ilat, ilon] = source_indices(full_lat, full_lon, target_lat, target_lon, 2);
src_lat = double(full_lat(ilat));
src_lon = double(full_lon(ilon));
u = double(u_full(ilat, ilon));
v = double(v_full(ilat, ilon));
speed = hypot(u, v);
downwind_deg = mod(rad2deg(atan2(u, v)) + 360.0, 360.0);
relative_azimuth_deg = wrap_180(args.radar_azimuth - downwind_deg);

if strcmp(args.incidence_mode, 'range-azimuth')
    source_incidence_deg = range_incidence_grid(src_lat, src_lon, ...
        args.near_incidence, args.far_incidence, range_azimuth_deg, ...
        target_lat, target_lon);
    incidence_deg_map = range_incidence_grid(target_lat, target_lon, ...
        args.near_incidence, args.far_incidence, range_azimuth_deg, ...
        target_lat, target_lon);
    incidence_bins_deg = linspace(args.near_incidence, args.far_incidence, ...
        args.incidence_samples);
else
    source_incidence_deg = single(ones(size(speed)) .* args.incidence);
    incidence_deg_map = single(ones(numel(target_lat), numel(target_lon)) .* args.incidence);
    incidence_bins_deg = args.incidence;
end

if args.mask_land
    valid_source_mask = read_valid_mask(char(args.landsea), size(u_full), ilat, ilon);
else
    valid_source_mask = true(size(speed));
end

u10_max = max(speed(:), [], 'omitnan');
u10_bins = 0:args.u10_step:(ceil(u10_max ./ args.u10_step) .* args.u10_step + args.u10_step);
azimuth_bins_deg = -180.0:args.azimuth_step:180.0;

iu = nearest_indices(speed, u10_bins);
ia = nearest_indices(relative_azimuth_deg, azimuth_bins_deg);
source_shape = [size(speed), numel(incidence_bins_deg)];
lookup_shape = [numel(u10_bins), numel(azimuth_bins_deg), numel(incidence_bins_deg)];
vv_source_planes = NaN(source_shape);
hh_source_planes = NaN(source_shape);
vv_transient_source_planes = NaN(source_shape);
hh_transient_source_planes = NaN(source_shape);
vv_beta_eff_source_planes = NaN(source_shape);
hh_beta_eff_source_planes = NaN(source_shape);
vv_lookup_by_incidence = NaN(lookup_shape);
hh_lookup_by_incidence = NaN(lookup_shape);
vv_transient_lookup_by_incidence = NaN(lookup_shape);
hh_transient_lookup_by_incidence = NaN(lookup_shape);
vv_beta_eff_lookup_by_incidence = NaN(lookup_shape);
hh_beta_eff_lookup_by_incidence = NaN(lookup_shape);
tilt_mss_lookup_by_incidence = NaN(lookup_shape);

fprintf('Building lookup: %d wind bins x %d azimuth bins x %d incidence bins\n', ...
    numel(u10_bins), numel(azimuth_bins_deg), numel(incidence_bins_deg));
for iinc = 1:numel(incidence_bins_deg)
    fprintf('Incidence LUT %d/%d: %.6g deg\n', iinc, ...
        numel(incidence_bins_deg), incidence_bins_deg(iinc));
    [vv_plane, hh_plane, vv_transient_plane, hh_transient_plane, ...
        vv_beta_eff_plane, hh_beta_eff_plane, tilt_mss_plane] = build_lookup( ...
        u10_bins, azimuth_bins_deg, incidence_bins_deg(iinc), args.wavelength, ...
        args.tilt_num_points, args.tilt_k_max, args.inverse_wave_age_tilt, ...
        args.long_wave_direction_offset_deg, args.wind_input, args.tau_eff);
    vv_lookup_by_incidence(:, :, iinc) = vv_plane;
    hh_lookup_by_incidence(:, :, iinc) = hh_plane;
    vv_transient_lookup_by_incidence(:, :, iinc) = vv_transient_plane;
    hh_transient_lookup_by_incidence(:, :, iinc) = hh_transient_plane;
    vv_beta_eff_lookup_by_incidence(:, :, iinc) = vv_beta_eff_plane;
    hh_beta_eff_lookup_by_incidence(:, :, iinc) = hh_beta_eff_plane;
    tilt_mss_lookup_by_incidence(:, :, iinc) = tilt_mss_plane;
    source_index = sub2ind(size(vv_plane), iu, ia);
    vv_source_planes(:, :, iinc) = vv_plane(source_index);
    hh_source_planes(:, :, iinc) = hh_plane(source_index);
    vv_transient_source_planes(:, :, iinc) = vv_transient_plane(source_index);
    hh_transient_source_planes(:, :, iinc) = hh_transient_plane(source_index);
    vv_beta_eff_source_planes(:, :, iinc) = vv_beta_eff_plane(source_index);
    hh_beta_eff_source_planes(:, :, iinc) = hh_beta_eff_plane(source_index);
end

vv_source = interpolate_incidence_stack(vv_source_planes, ...
    incidence_bins_deg, source_incidence_deg);
hh_source = interpolate_incidence_stack(hh_source_planes, ...
    incidence_bins_deg, source_incidence_deg);
vv_transient_source = interpolate_incidence_stack(vv_transient_source_planes, ...
    incidence_bins_deg, source_incidence_deg);
hh_transient_source = interpolate_incidence_stack(hh_transient_source_planes, ...
    incidence_bins_deg, source_incidence_deg);
vv_beta_eff_source = interpolate_incidence_stack(vv_beta_eff_source_planes, ...
    incidence_bins_deg, source_incidence_deg);
hh_beta_eff_source = interpolate_incidence_stack(hh_beta_eff_source_planes, ...
    incidence_bins_deg, source_incidence_deg);

[~, center_incidence_index] = min(abs(incidence_bins_deg - mean(incidence_bins_deg)));
vv_lookup = vv_lookup_by_incidence(:, :, center_incidence_index);
hh_lookup = hh_lookup_by_incidence(:, :, center_incidence_index);
vv_transient_lookup = vv_transient_lookup_by_incidence(:, :, center_incidence_index);
hh_transient_lookup = hh_transient_lookup_by_incidence(:, :, center_incidence_index);
vv_beta_eff_lookup = vv_beta_eff_lookup_by_incidence(:, :, center_incidence_index);
hh_beta_eff_lookup = hh_beta_eff_lookup_by_incidence(:, :, center_incidence_index);
tilt_mss_lookup = tilt_mss_lookup_by_incidence(:, :, center_incidence_index);
vv_transient_factor_source = vv_transient_source ./ vv_source;
hh_transient_factor_source = hh_transient_source ./ hh_source;
vv_transient_factor_source(~isfinite(vv_transient_factor_source)) = NaN;
hh_transient_factor_source(~isfinite(hh_transient_factor_source)) = NaN;

fprintf('Interpolating to %d x %d target pixels\n', args.nlat, args.nlon);
speed_hi = interpolate_chunked(src_lat, src_lon, speed, target_lat, target_lon, ...
    'linear', args.rows_per_chunk);
vv_sigma0 = interpolate_chunked(src_lat, src_lon, vv_source, target_lat, target_lon, ...
    'linear', args.rows_per_chunk);
hh_sigma0 = interpolate_chunked(src_lat, src_lon, hh_source, target_lat, target_lon, ...
    'linear', args.rows_per_chunk);
vv_sigma0_transient = interpolate_chunked(src_lat, src_lon, vv_transient_source, ...
    target_lat, target_lon, 'linear', args.rows_per_chunk);
hh_sigma0_transient = interpolate_chunked(src_lat, src_lon, hh_transient_source, ...
    target_lat, target_lon, 'linear', args.rows_per_chunk);
vv_beta_eff_1_s = interpolate_chunked(src_lat, src_lon, vv_beta_eff_source, ...
    target_lat, target_lon, 'linear', args.rows_per_chunk);
hh_beta_eff_1_s = interpolate_chunked(src_lat, src_lon, hh_beta_eff_source, ...
    target_lat, target_lon, 'linear', args.rows_per_chunk);
vv_transient_factor = interpolate_chunked(src_lat, src_lon, vv_transient_factor_source, ...
    target_lat, target_lon, 'linear', args.rows_per_chunk);
hh_transient_factor = interpolate_chunked(src_lat, src_lon, hh_transient_factor_source, ...
    target_lat, target_lon, 'linear', args.rows_per_chunk);

if args.mask_land
    valid_mask = interpolate_chunked(src_lat, src_lon, double(valid_source_mask), ...
        target_lat, target_lon, 'nearest', args.rows_per_chunk) > 0.5;
    speed_hi(~valid_mask) = NaN;
    vv_sigma0(~valid_mask) = NaN;
    hh_sigma0(~valid_mask) = NaN;
    vv_sigma0_transient(~valid_mask) = NaN;
    hh_sigma0_transient(~valid_mask) = NaN;
    vv_beta_eff_1_s(~valid_mask) = NaN;
    hh_beta_eff_1_s(~valid_mask) = NaN;
    vv_transient_factor(~valid_mask) = NaN;
    hh_transient_factor(~valid_mask) = NaN;
else
    valid_mask = true(size(speed_hi));
end

vv_sigma0_db = db_from_sigma0(vv_sigma0);
hh_sigma0_db = db_from_sigma0(hh_sigma0);
vv_sigma0_transient_db = db_from_sigma0(vv_sigma0_transient);
hh_sigma0_transient_db = db_from_sigma0(hh_sigma0_transient);

result.u_var = u_var_name;
result.v_var = v_var_name;
result.lat = target_lat;
result.lon = target_lon;
result.speed = speed_hi;
result.vv_sigma0 = vv_sigma0;
result.hh_sigma0 = hh_sigma0;
result.vv_sigma0_db = vv_sigma0_db;
result.hh_sigma0_db = hh_sigma0_db;
result.beta_eff_1_s = vv_beta_eff_1_s;
result.vv_beta_eff_1_s = vv_beta_eff_1_s;
result.hh_beta_eff_1_s = hh_beta_eff_1_s;
result.transient_factor = vv_transient_factor;
result.vv_transient_factor = vv_transient_factor;
result.hh_transient_factor = hh_transient_factor;
result.vv_sigma0_transient = vv_sigma0_transient;
result.hh_sigma0_transient = hh_sigma0_transient;
result.vv_sigma0_transient_db = vv_sigma0_transient_db;
result.hh_sigma0_transient_db = hh_sigma0_transient_db;
result.valid_mask = valid_mask;
result.source_lat = src_lat;
result.source_lon = src_lon;
result.source_speed = single(speed);
result.source_valid_mask = valid_source_mask;
result.source_vv_sigma0 = single(vv_source);
result.source_hh_sigma0 = single(hh_source);
result.source_beta_eff_1_s = single(vv_beta_eff_source);
result.source_vv_beta_eff_1_s = single(vv_beta_eff_source);
result.source_hh_beta_eff_1_s = single(hh_beta_eff_source);
result.source_transient_factor = single(vv_transient_factor_source);
result.source_vv_transient_factor = single(vv_transient_factor_source);
result.source_hh_transient_factor = single(hh_transient_factor_source);
result.source_vv_sigma0_transient = single(vv_transient_source);
result.source_hh_sigma0_transient = single(hh_transient_source);
result.incidence_deg_map = incidence_deg_map;
result.source_incidence_deg = source_incidence_deg;
result.relative_azimuth_deg = single(relative_azimuth_deg);
result.u10_bins = u10_bins;
result.azimuth_bins_deg = azimuth_bins_deg;
result.incidence_bins_deg = incidence_bins_deg;
result.vv_lookup = single(vv_lookup);
result.hh_lookup = single(hh_lookup);
result.vv_lookup_by_incidence = single(vv_lookup_by_incidence);
result.hh_lookup_by_incidence = single(hh_lookup_by_incidence);
result.beta_eff_lookup = single(vv_beta_eff_lookup);
result.vv_beta_eff_lookup = single(vv_beta_eff_lookup);
result.hh_beta_eff_lookup = single(hh_beta_eff_lookup);
result.vv_transient_lookup = single(vv_transient_lookup);
result.hh_transient_lookup = single(hh_transient_lookup);
result.tilt_mss_lookup = single(tilt_mss_lookup);
result.incidence_deg = mean(incidence_bins_deg);
result.incidence_mode = args.incidence_mode;
result.near_incidence_deg = incidence_bins_deg(1);
result.far_incidence_deg = incidence_bins_deg(end);
result.range_azimuth_deg = range_azimuth_deg;
result.radar_azimuth_deg = args.radar_azimuth;
result.wavelength_m = args.wavelength;
result.dlat = args.dlat;
result.dlon = args.dlon;
result.mask_land = logical(args.mask_land);
result.wind_input = args.wind_input;
result.cp06_c_beta_model = '2*rho_air/rho_water/kappa*ln(pi/(k*zc))';
result.cp06_zc_model = 'z0*exp(kappa*c/ustar)';
result.cp06_z0_model = '0.011*ustar^2/g';
result.cp06_direction_factor = 'exp(-wrapped_phi_rad^2)';
result.cp06_viscous_damping = 'isotropic_no_direction_factor';
result.bragg_directions = 'two_sided_mean';
result.transient_directions = 'two_sided_componentwise';
result.tau_eff_s = args.tau_eff;
result.inverse_wave_age_tilt = args.inverse_wave_age_tilt;
result.long_wave_direction_offset_deg = args.long_wave_direction_offset_deg;

mat_path = [char(args.out_prefix), '.mat'];
png_path = [char(args.out_prefix), '.png'];
save(mat_path, 'result', '-v7.3');
if args.tau_eff > 0.0
    make_plot(png_path, target_lon, target_lat, speed_hi, ...
        vv_sigma0_transient, hh_sigma0_transient);
else
    make_plot(png_path, target_lon, target_lat, speed_hi, vv_sigma0, hh_sigma0);
end

fprintf('u variable: %s\n', u_var_name);
fprintf('v variable: %s\n', v_var_name);
fprintf('target grid: %d x %d\n', args.nlat, args.nlon);
fprintf('source grid: %d x %d\n', size(speed, 1), size(speed, 2));
fprintf('mask_land: %d\n', logical(args.mask_land));
fprintf('wind_input: %s\n', args.wind_input);
fprintf('incidence_mode: %s\n', args.incidence_mode);
fprintf('incidence range: %.6g %.6g deg (%d samples)\n', ...
    incidence_bins_deg(1), incidence_bins_deg(end), numel(incidence_bins_deg));
fprintf('range_azimuth_deg: %.6g\n', range_azimuth_deg);
fprintf('tau_eff_s: %.6g\n', args.tau_eff);
fprintf('valid fraction: %.6f\n', mean(valid_mask(:)));
fprintf('VV dB range: %.6g %.6g\n', min(vv_sigma0_db(:), [], 'omitnan'), max(vv_sigma0_db(:), [], 'omitnan'));
fprintf('HH dB range: %.6g %.6g\n', min(hh_sigma0_db(:), [], 'omitnan'), max(hh_sigma0_db(:), [], 'omitnan'));
fprintf('VV transient dB range: %.6g %.6g\n', min(vv_sigma0_transient_db(:), [], 'omitnan'), max(vv_sigma0_transient_db(:), [], 'omitnan'));
fprintf('HH transient dB range: %.6g %.6g\n', min(hh_sigma0_transient_db(:), [], 'omitnan'), max(hh_sigma0_transient_db(:), [], 'omitnan'));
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
raw = squeeze(ncread(path, var_name));
if isequal(size(raw), [numel(lon), numel(lat)])
    data_lat_lon = raw.';
elseif isequal(size(raw), [numel(lat), numel(lon)])
    data_lat_lon = raw;
else
    error('Unexpected variable shape for %s: %s', var_name, mat2str(size(raw)));
end
end

function incidence = range_incidence_grid(lat, lon, near_incidence, ...
        far_incidence, range_azimuth_deg, reference_lat, reference_lon)
lat = double(lat(:));
lon = double(lon(:)).';
reference_lat = double(reference_lat(:));
reference_lon = double(reference_lon(:)).';
lat0 = 0.5 .* (reference_lat(1) + reference_lat(end));
lon0 = 0.5 .* (reference_lon(1) + reference_lon(end));
azimuth = deg2rad(range_azimuth_deg);

ref_north = (reference_lat - lat0) .* cos(azimuth);
ref_east = (reference_lon - lon0) .* cos(deg2rad(lat0)) .* sin(azimuth);
s_min = min(ref_north) + min(ref_east);
s_max = max(ref_north) + max(ref_east);
if ~(s_max > s_min)
    error('Cannot construct an incidence gradient on a zero-size range axis');
end

north = (lat - lat0) .* cos(azimuth);
east = (lon - lon0) .* cos(deg2rad(lat0)) .* sin(azimuth);
fraction = (north + east - s_min) ./ (s_max - s_min);
fraction = min(max(fraction, 0.0), 1.0);
incidence = single(near_incidence + ...
    (far_incidence - near_incidence) .* fraction);
end

function out = interpolate_incidence_stack(stack, incidence_bins_deg, incidence_deg)
if numel(incidence_bins_deg) == 1
    out = stack(:, :, 1);
    return
end
out = NaN(size(incidence_deg));
for i = 1:(numel(incidence_bins_deg) - 1)
    if i == numel(incidence_bins_deg) - 1
        mask = incidence_deg >= incidence_bins_deg(i) & ...
            incidence_deg <= incidence_bins_deg(i + 1);
    else
        mask = incidence_deg >= incidence_bins_deg(i) & ...
            incidence_deg < incidence_bins_deg(i + 1);
    end
    weight = (double(incidence_deg(mask)) - incidence_bins_deg(i)) ./ ...
        (incidence_bins_deg(i + 1) - incidence_bins_deg(i));
    lower_plane = stack(:, :, i);
    upper_plane = stack(:, :, i + 1);
    out(mask) = lower_plane(mask) + weight .* ...
        (upper_plane(mask) - lower_plane(mask));
end
end

function [ilat, ilon] = source_indices(lat, lon, target_lat, target_lon, margin)
lat_min = min(target_lat);
lat_max = max(target_lat);
lon_min = min(target_lon);
lon_max = max(target_lon);
ilat0 = find(lat >= lat_min & lat <= lat_max);
ilon0 = find(lon >= lon_min & lon <= lon_max);
if isempty(ilat0) && lat_min <= max(lat) && lat_max >= min(lat)
    [~, nearest_lat] = min(abs(lat - 0.5 .* (lat_min + lat_max)));
    ilat0 = nearest_lat;
end
if isempty(ilon0) && lon_min <= max(lon) && lon_max >= min(lon)
    [~, nearest_lon] = min(abs(lon - 0.5 .* (lon_min + lon_max)));
    ilon0 = nearest_lon;
end
if isempty(ilat0) || isempty(ilon0)
    error('Target grid does not overlap source grid');
end
i0 = max(min(ilat0) - margin, 1);
i1 = min(max(ilat0) + margin, numel(lat));
j0 = max(min(ilon0) - margin, 1);
j1 = min(max(ilon0) + margin, numel(lon));
ilat = i0:i1;
ilon = j0:j1;
end

function out = interpolate_chunked(src_lat, src_lon, field, target_lat, target_lon, method, rows_per_chunk)
if strcmpi(method, 'nearest')
    F = griddedInterpolant({src_lat(:), src_lon(:)}, double(field), 'nearest', 'none');
else
    F = griddedInterpolant({src_lat(:), src_lon(:)}, double(field), 'linear', 'none');
end
out = zeros(numel(target_lat), numel(target_lon), 'single');
for i0 = 1:rows_per_chunk:numel(target_lat)
    i1 = min(i0 + rows_per_chunk - 1, numel(target_lat));
    [lon_grid, lat_grid] = meshgrid(target_lon, target_lat(i0:i1));
    out(i0:i1, :) = single(F(lat_grid, lon_grid));
end
end

function valid = read_valid_mask(path, full_shape, ilat, ilon)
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
land_mask = land_fraction(ilat, ilon) > 0.5;
valid = ~land_mask;
end

function [vv, hh, vv_transient, hh_transient, vv_beta_eff, hh_beta_eff, mss_lookup] = build_lookup( ...
    u10_bins, azimuth_bins_deg, incidence_deg, wavelength_m, ...
    tilt_num_points, tilt_k_max, inverse_wave_age_tilt, ...
    long_wave_direction_offset_deg, wind_input, tau_eff)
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
vv_transient = vv;
hh_transient = vv;
vv_beta_eff = vv;
hh_beta_eff = vv;
mss_lookup = zeros(size(vv));

for iu = 1:numel(u10_bins)
    u10 = u10_bins(iu);
    if u10 < 0.05
        continue
    end
    ustar = yurovskaya2013('friction_velocity_from_u10', u10);
    spec = yurovskaya2013('spectrum', k, ...
        'phi', phi, ...
        'u10', u10, ...
        'rain_rate_mm_per_h', 0.0, ...
        'wind_input', wind_input);
    [phi_ext, b_ext] = periodic_spectrum_grid(phi, spec.B);
    long_out = yurovskaya2013('donelan_long_wave_spectrum', tilt_k, phi, ...
        'u10', u10, ...
        'inverse_wave_age', inverse_wave_age_tilt, ...
        'wind_direction', deg2rad(long_wave_direction_offset_deg), ...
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
        sigma_vv_transient = 0.0;
        sigma_hh_transient = 0.0;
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
            b_forward = max(b_forward, 0.0);
            b_reverse = max(b_reverse, 0.0);
            height_forward = b_forward ./ kb.^4;
            height_reverse = b_reverse ./ kb.^4;
            beta_forward = beta_rate_at_bragg(kb, look, ustar, wind_input, params);
            beta_reverse = beta_rate_at_bragg(kb, look + pi, ustar, wind_input, params);
            gvv = pol_factor(theta, 'VV');
            ghh = pol_factor(theta, 'HH');
            common = weights(islope) .* bragg_constant .* kem.^4 .* ...
                cos(theta).^4;
            sigma_vv_forward = common .* abs(gvv).^2 .* height_forward;
            sigma_vv_reverse = common .* abs(gvv).^2 .* height_reverse;
            sigma_hh_forward = common .* abs(ghh).^2 .* height_forward;
            sigma_hh_reverse = common .* abs(ghh).^2 .* height_reverse;
            sigma_vv = sigma_vv + 0.5 .* (sigma_vv_forward + sigma_vv_reverse);
            sigma_hh = sigma_hh + 0.5 .* (sigma_hh_forward + sigma_hh_reverse);
            sigma_vv_transient = sigma_vv_transient + 0.5 .* ( ...
                sigma_vv_forward .* exp(beta_forward .* tau_eff) + ...
                sigma_vv_reverse .* exp(beta_reverse .* tau_eff));
            sigma_hh_transient = sigma_hh_transient + 0.5 .* ( ...
                sigma_hh_forward .* exp(beta_forward .* tau_eff) + ...
                sigma_hh_reverse .* exp(beta_reverse .* tau_eff));
        end
        vv(iu, ia) = sigma_vv;
        hh(iu, ia) = sigma_hh;
        vv_transient(iu, ia) = sigma_vv_transient;
        hh_transient(iu, ia) = sigma_hh_transient;
        if tau_eff > 0.0
            if sigma_vv > 0.0 && sigma_vv_transient > 0.0
                vv_beta_eff(iu, ia) = log(sigma_vv_transient ./ sigma_vv) ./ tau_eff;
            end
            if sigma_hh > 0.0 && sigma_hh_transient > 0.0
                hh_beta_eff(iu, ia) = log(sigma_hh_transient ./ sigma_hh) ./ tau_eff;
            end
        else
            kb0 = 2.0 .* kem .* sin(theta0);
            beta_mean = 0.5 .* ( ...
                beta_rate_at_bragg(kb0, look, ustar, wind_input, params) + ...
                beta_rate_at_bragg(kb0, look + pi, ustar, wind_input, params));
            vv_beta_eff(iu, ia) = beta_mean;
            hh_beta_eff(iu, ia) = beta_mean;
        end
    end
    if mod(iu, 10) == 0 || iu == numel(u10_bins)
        fprintf('  lookup wind bin %d/%d\n', iu, numel(u10_bins));
    end
end
end

function beta_rate = beta_rate_at_bragg(kb, look, ustar, wind_input, params)
c = yurovskaya2013('phase_speed', kb, params);
if strcmp(wind_input, 'cp06_eq6')
    c_beta_cp06 = yurovskaya2013('cp06_growth_coefficient', kb, ustar, ...
        'params', params);
    direction_factor = yurovskaya2013('cp06_direction_factor', look);
    beta_eff = c_beta_cp06 .* ustar.^2 ./ c.^2 .* direction_factor - ...
        4.0 .* params.nu_water .* kb.^2 ./ yurovskaya2013('omega', kb, params);
else
    uk = yurovskaya2013('wind_at_height_inverse_k', kb, ustar);
    cos_phi = cos(look);
    beta_wind = params.c_beta .* (1.0 + cos_phi.^2) .* ustar .* ...
        (uk .* cos_phi - c) ./ c.^2;
    beta_eff = beta_wind - 4.0 .* params.nu_water .* kb.^2 ./ ...
        yurovskaya2013('omega', kb, params);
end
omega_b = yurovskaya2013('omega', kb, params);
beta_rate = omega_b .* beta_eff;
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

function idx = nearest_indices(values, bins)
idx = interp1(bins, 1:numel(bins), values, 'nearest', 'extrap');
idx = min(max(round(idx), 1), numel(bins));
end

function db = db_from_sigma0(sigma0)
db = NaN(size(sigma0), 'single');
mask = sigma0 > 0.0;
db(mask) = single(10.0 .* log10(double(sigma0(mask))));
end

function make_plot(path, lon, lat, speed, vv_sigma0, hh_sigma0)
step = max(1, ceil(max(numel(lat), numel(lon)) ./ 1600));
plot_lat = lat(1:step:end);
plot_lon = lon(1:step:end);
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1450 500]);
tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
plot_panel(plot_lon, plot_lat, speed(1:step:end, 1:step:end), 'U10 [m/s]', parula(256), []);
plot_panel(plot_lon, plot_lat, vv_sigma0(1:step:end, 1:step:end), 'VV sigma0 [linear]', hot(256), percentile_limits(vv_sigma0));
plot_panel(plot_lon, plot_lat, hh_sigma0(1:step:end, 1:step:end), 'HH sigma0 [linear]', hot(256), percentile_limits(hh_sigma0));
sgtitle(sprintf('Recomputed 5 km wind to high-resolution L-band NRCS (plot decimation %dx)', step));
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
    limits = prctile(double(values(:)), [2, 98]);
    if any(~isfinite(limits)) || limits(2) <= limits(1)
        center = median(double(values(:)), 'omitnan');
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
