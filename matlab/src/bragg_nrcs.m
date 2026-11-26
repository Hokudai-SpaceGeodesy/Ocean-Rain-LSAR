function varargout = bragg_nrcs(action, varargin)
%BRAGG_NRCS  First-order Bragg NRCS utilities.
%
% Dispatcher-style MATLAB port of bragg_nrcs.py.
%
% Example
% -------
% k = logspace(log10(2), log10(3000), 800).';
% phi = linspace(0, 2*pi, 361);
% spec = yurovskaya2013('spectrum', k, 'phi', phi, 'ustar', 0.5, ...
%     'rain_rate_mm_per_h', 40);
% nrcs = bragg_nrcs('nrcs_from_spectrum', spec, 35, 'polarization', 'VV', ...
%     'bragg_directions', 'two_sided_mean', ...
%     'include_ring_waves', true, 'rain_rate_mm_per_h', 40);

if nargin < 1
    action = 'radar_params';
end

switch lower(action)
    case 'radar_params'
        varargout{1} = radar_params();
    case 'ring_wave_params'
        varargout{1} = ring_wave_params();
    case 'breaking_wave_params'
        varargout{1} = breaking_wave_params();
    case 'bragg_wavenumber'
        varargout{1} = bragg_wavenumber(varargin{:});
    case 'bragg_polarization_factor'
        varargout{1} = bragg_polarization_factor(varargin{:});
    case 'whitecap_fraction'
        varargout{1} = whitecap_fraction(varargin{:});
    case 'breaking_wave_nrcs'
        varargout{1} = breaking_wave_nrcs(varargin{:});
    case 'long_wave_slope_variance'
        varargout{1} = long_wave_slope_variance(varargin{:});
    case 'ring_wave_height_spectrum'
        varargout{1} = ring_wave_height_spectrum(varargin{:});
    case 'bragg_effective_growth_rate'
        varargout{1} = bragg_effective_growth_rate(varargin{:});
    case 'apply_effective_time_modulation'
        varargout{1} = apply_effective_time_modulation(varargin{:});
    case 'nrcs_from_spectrum'
        varargout{1} = nrcs_from_spectrum(varargin{:});
    case 'nrcs_polarizations'
        varargout{1} = nrcs_polarizations(varargin{:});
    otherwise
        error('bragg_nrcs:UnknownAction', 'Unknown action: %s', action);
end
end

function radar = radar_params()
radar.wavelength = 0.23;
radar.relative_permittivity = 70.0 - 40.0i;
radar.bragg_constant = 16.0 .* pi;
radar.electromagnetic_wavenumber = 2.0 .* pi ./ radar.wavelength;
end

function ring = ring_wave_params()
ring.start_time = 0.2;
ring.max_age = 4.0;
ring.impulse_diameter_ratio = 5.5;
ring.num_drop_bins = 512;
end

function breaking = breaking_wave_params()
breaking.whitecap_coefficient = 3.84e-6;
breaking.whitecap_exponent = 3.41;
breaking.wind_threshold = 0.0;
breaking.max_whitecap_fraction = 0.5;
breaking.reference_nrcs_db = -5.0;
breaking.incidence_power = 1.0;
breaking.upwind_modulation = 0.0;
breaking.vv_scale = 1.0;
breaking.hh_scale = 1.0;
end

function radar = merge_radar(radar)
base = radar_params();
if nargin < 1 || isempty(radar)
    radar = base;
    return
end
names = fieldnames(base);
for i = 1:numel(names)
    if ~isfield(radar, names{i}) || isempty(radar.(names{i}))
        radar.(names{i}) = base.(names{i});
    end
end
radar.electromagnetic_wavenumber = 2.0 .* pi ./ radar.wavelength;
end

function ring = merge_ring(ring)
base = ring_wave_params();
if nargin < 1 || isempty(ring)
    ring = base;
    return
end
names = fieldnames(base);
for i = 1:numel(names)
    if ~isfield(ring, names{i}) || isempty(ring.(names{i}))
        ring.(names{i}) = base.(names{i});
    end
end
end

function breaking = merge_breaking(breaking)
base = breaking_wave_params();
if nargin < 1 || isempty(breaking)
    breaking = base;
    return
end
names = fieldnames(base);
for i = 1:numel(names)
    if ~isfield(breaking, names{i}) || isempty(breaking.(names{i}))
        breaking.(names{i}) = base.(names{i});
    end
end
end

function kb = bragg_wavenumber(incidence_angle, varargin)
p = inputParser;
addParameter(p, 'radar', radar_params());
addParameter(p, 'degrees', true);
parse(p, varargin{:});
radar = merge_radar(p.Results.radar);
theta = incidence_angle;
if p.Results.degrees
    theta = deg2rad(theta);
end
kb = 2.0 .* radar.electromagnetic_wavenumber .* sin(theta);
end

function gpol = bragg_polarization_factor(incidence_angle, polarization, varargin)
p = inputParser;
addParameter(p, 'radar', radar_params());
addParameter(p, 'degrees', true);
parse(p, varargin{:});
radar = merge_radar(p.Results.radar);
theta = incidence_angle;
if p.Results.degrees
    theta = deg2rad(theta);
end
epsr = radar.relative_permittivity;
sin_theta = sin(theta);
cos_theta = cos(theta);
root = sqrt(epsr - sin_theta.^2);
pol = lower(polarization);
switch pol
    case 'hh'
        gpol = (epsr - 1.0) ./ (cos_theta + root).^2;
    case 'vv'
        numerator = (epsr - 1.0) .* (epsr .* (1.0 + sin_theta.^2) - sin_theta.^2);
        gpol = numerator ./ (epsr .* cos_theta + root).^2;
    otherwise
        error('polarization must be VV or HH');
end
end

function wcap = whitecap_fraction(u10, varargin)
p = inputParser;
addParameter(p, 'params', breaking_wave_params());
parse(p, varargin{:});
breaking = merge_breaking(p.Results.params);
wind_excess = max(u10 - breaking.wind_threshold, 0.0);
wcap = breaking.whitecap_coefficient .* wind_excess .^ breaking.whitecap_exponent;
wcap = min(max(wcap, 0.0), breaking.max_whitecap_fraction);
end

function out = breaking_wave_nrcs(incidence_angle, varargin)
p = inputParser;
addParameter(p, 'u10', []);
addParameter(p, 'polarization', '');
addParameter(p, 'look_azimuth', 0.0);
addParameter(p, 'params', breaking_wave_params());
addParameter(p, 'degrees', true);
parse(p, varargin{:});
if isempty(p.Results.u10)
    error('u10 is required');
end
if isempty(p.Results.polarization)
    error('polarization is required');
end
breaking = merge_breaking(p.Results.params);
theta = incidence_angle;
if p.Results.degrees
    theta = deg2rad(theta);
end
pol = lower(p.Results.polarization);
switch pol
    case 'vv'
        pol_scale = breaking.vv_scale;
    case 'hh'
        pol_scale = breaking.hh_scale;
    otherwise
        error('polarization must be VV or HH');
end
wcap = whitecap_fraction(p.Results.u10, 'params', breaking);
sigma_ref = 10.0 .^ (breaking.reference_nrcs_db ./ 10.0);
incidence_shape = max(cos(theta), 0.0) .^ breaking.incidence_power;
azimuth_shape = 1.0 + breaking.upwind_modulation .* cos(p.Results.look_azimuth).^2;
sigma0 = wcap .* sigma_ref .* incidence_shape .* azimuth_shape .* pol_scale;
sigma0_db = -inf(size(sigma0));
mask = sigma0 > 0.0;
sigma0_db(mask) = 10.0 .* log10(sigma0(mask));
out.sigma0 = sigma0;
out.sigma0_db = sigma0_db;
out.whitecap_fraction = wcap;
end

function mss = long_wave_slope_variance(spectrum_out, varargin)
p = inputParser;
addParameter(p, 'look_azimuth', 0.0);
addParameter(p, 'u10', []);
addParameter(p, 'inverse_wave_age', 1.0);
addParameter(p, 'kp_max', []);
addParameter(p, 'max_tilt_wavenumber', 10.0);
addParameter(p, 'num_tilt_wavenumbers', 600);
addParameter(p, 'model_params', yurovskaya2013('params'));
parse(p, varargin{:});
params = p.Results.model_params;
phi = spectrum_out.phi(:).';
if isfield(spectrum_out, 'S_long')
    k = spectrum_out.k(:);
    s_long = spectrum_out.S_long;
    if ~isempty(p.Results.max_tilt_wavenumber)
        keep = k <= p.Results.max_tilt_wavenumber;
        k = k(keep);
        s_long = s_long(keep, :);
    end
else
    if isempty(p.Results.u10)
        error('u10 is required for long-wave tilt when spectrum_out has no S_long');
    end
    if isempty(p.Results.max_tilt_wavenumber)
        k_upper = max(spectrum_out.k(:));
    else
        k_upper = p.Results.max_tilt_wavenumber;
    end
    k = logspace(log10(1.0e-3), log10(k_upper), p.Results.num_tilt_wavenumbers).';
    long_out = yurovskaya2013('donelan_long_wave_spectrum', k, phi, ...
        'u10', p.Results.u10, ...
        'inverse_wave_age', p.Results.inverse_wave_age, ...
        'kp_max', p.Results.kp_max, ...
        'params', params);
    s_long = long_out.S_long;
end
if isempty(k)
    mss = 0.0;
    return
end
angle = angle_wrap(phi - p.Results.look_azimuth);
directional_weight = cos(angle).^2;
integrand = k.^2 .* s_long .* directional_weight;
by_k = trapz(phi, integrand, 2);
mss = trapz(k, by_k);
end

function sring = ring_wave_height_spectrum(k, rain_rate_mm_per_h, varargin)
p = inputParser;
addParameter(p, 'model_params', yurovskaya2013('params'));
addParameter(p, 'ring_params', ring_wave_params());
parse(p, varargin{:});
params = p.Results.model_params;
ring = merge_ring(p.Results.ring_params);
k = k(:);
rr = rain_rate_mm_per_h;
if rr <= 0.0
    sring = zeros(size(k));
    return
end
d = linspace(params.rain_drop_min_diameter, params.rain_drop_max_diameter, ...
    ring.num_drop_bins).';
n_d = yurovskaya2013('marshall_palmer_dsd', d, rr);
w_drop = yurovskaya2013('drop_terminal_velocity', d);
rimp = ring.impulse_diameter_ratio;
d_impulse = rimp .* d;
kd = k .* (d_impulse.') ./ 2.0;
bessel = besselj(2, kd);
impulse_factor = rimp.^(-4);
drop_integrand = n_d.' .* w_drop.' .* (d.').^3 .* bessel.^2;
drop_integral = impulse_factor .* trapz(d, drop_integrand, 2);
nu_r = yurovskaya2013('rain_effective_viscosity', k, rr, params);
decay_rate = 4.0 .* nu_r .* k.^2;
time_integral = (exp(-decay_rate .* ring.start_time) - ...
    exp(-decay_rate .* ring.max_age)) ./ max(2.0 .* decay_rate, realmin);
sring = 64.0 .* yurovskaya2013('omega', k, params).^2 ./ ...
    (9.0 .* params.g.^2 .* k.^4) .* drop_integral .* time_integral;
end

function beta_rate = bragg_effective_growth_rate(incidence_angle, varargin)
p = inputParser;
addParameter(p, 'ustar', []);
addParameter(p, 'rain_rate_mm_per_h', 0.0);
addParameter(p, 'look_azimuth', 0.0);
addParameter(p, 'radar', radar_params());
addParameter(p, 'model_params', yurovskaya2013('params'));
addParameter(p, 'zero_wind_input', false);
addParameter(p, 'wind_input', 'yurovskaya_a2');
addParameter(p, 'bragg_directions', 'two_sided_mean');
addParameter(p, 'degrees', true);
parse(p, varargin{:});
if isempty(p.Results.ustar)
    error('ustar is required');
end
params = p.Results.model_params;
wind_input = lower(char(p.Results.wind_input));
if ~ismember(wind_input, {'yurovskaya_a2', 'cp06_eq6'})
    error('wind_input must be yurovskaya_a2 or cp06_eq6');
end
bragg_directions = lower(char(p.Results.bragg_directions));
if ~ismember(bragg_directions, {'one_sided', 'two_sided_mean'})
    error('bragg_directions must be one_sided or two_sided_mean');
end
kb = bragg_wavenumber(incidence_angle, 'radar', p.Results.radar, ...
    'degrees', p.Results.degrees);
valid = kb > 0.0;
k_safe = kb;
k_safe(~valid) = 1.0;
if p.Results.zero_wind_input
    zero_wind_input = true;
else
    zero_wind_input = false;
end
c = yurovskaya2013('phase_speed', k_safe(:), params);
if strcmp(wind_input, 'cp06_eq6')
    c_beta_cp06 = yurovskaya2013('cp06_growth_coefficient', k_safe(:), ...
        p.Results.ustar, 'params', params);
    cp06_base = c_beta_cp06 .* p.Results.ustar.^2 ./ c.^2;
    if zero_wind_input, cp06_base(:) = 0.0; end
else
    if zero_wind_input
        beta_wind = zeros(size(k_safe(:)));
    else
        uk = yurovskaya2013('wind_at_height_inverse_k', k_safe(:), p.Results.ustar);
        cos_phi = cos(p.Results.look_azimuth);
        beta_forward = params.c_beta .* (1.0 + cos_phi.^2) .* p.Results.ustar .* ...
            (uk .* cos_phi - c) ./ c.^2;
        if strcmp(bragg_directions, 'two_sided_mean')
            cos_reverse = -cos_phi;
            beta_reverse = params.c_beta .* (1.0 + cos_reverse.^2) .* p.Results.ustar .* ...
                (uk .* cos_reverse - c) ./ c.^2;
            beta_wind = 0.5 .* (beta_forward + beta_reverse);
        else
            beta_wind = beta_forward;
        end
    end
end
if p.Results.rain_rate_mm_per_h > 0.0
    nu = yurovskaya2013('rain_effective_viscosity', k_safe(:), ...
        p.Results.rain_rate_mm_per_h, params);
else
    nu = ones(size(k_safe(:))) .* params.nu_water;
end
viscous = 4.0 .* nu .* k_safe(:).^2 ./ yurovskaya2013('omega', k_safe(:), params);
if strcmp(wind_input, 'cp06_eq6')
    beta_forward = cp06_base .* ...
        yurovskaya2013('cp06_direction_factor', p.Results.look_azimuth);
    if strcmp(bragg_directions, 'two_sided_mean')
        beta_reverse = cp06_base .* ...
            yurovskaya2013('cp06_direction_factor', p.Results.look_azimuth + pi);
        beta_eff = 0.5 .* (beta_forward + beta_reverse) - viscous;
    else
        beta_eff = beta_forward - viscous;
    end
else
    beta_eff = beta_wind - viscous;
end
beta_rate = yurovskaya2013('omega', k_safe(:), params) .* beta_eff;
beta_rate(~valid(:)) = NaN;
beta_rate = reshape(beta_rate, size(kb));
end

function out = apply_effective_time_modulation(sigma0, beta_rate, tau_eff)
sigma0_mod = sigma0 .* exp(beta_rate .* tau_eff);
sigma0_mod_db = -inf(size(sigma0_mod));
mask = sigma0_mod > 0.0;
sigma0_mod_db(mask) = 10.0 .* log10(sigma0_mod(mask));
out.sigma0_mod = sigma0_mod;
out.sigma0_mod_db = sigma0_mod_db;
end

function out = interp_directional_spectrum(k, phi, values, k_target, phi_target, fill_value)
k = k(:);
phi = mod(phi(:).', 2.0 .* pi);
[phi_sorted, order] = sort(phi);
values_sorted = values(:, order);
[phi_sorted, unique_order] = unique(phi_sorted, 'stable');
values_sorted = values_sorted(:, unique_order);
phi_extended = [phi_sorted, phi_sorted(1) + 2.0 .* pi];
values_extended = [values_sorted, values_sorted(:, 1)];
k_target = k_target(:);
phi_target = mod(phi_target(:), 2.0 .* pi);
out = zeros(size(k_target));
logk = log(k);
for idx = 1:numel(k_target)
    if k_target(idx) < k(1) || k_target(idx) > k(end)
        out(idx) = fill_value;
        continue
    end
    by_k = interp1(phi_extended, values_extended.', phi_target(idx), 'linear').';
    out(idx) = interp1(logk, by_k, log(k_target(idx)), 'linear');
end
end

function [sigma0, b_bragg, height_spectrum] = bragg_sigma0_for_theta( ...
    spectrum_out, theta, polarization, look_azimuth, component, radar, ...
    include_ring_waves, rain_rate_mm_per_h, model_params, ring_params, ...
    fill_value, bragg_directions)
kb = bragg_wavenumber(theta, 'radar', radar, 'degrees', false);
valid = (kb > 0.0) & (theta > 0.0) & (theta < 0.5 .* pi);
kb_safe = kb;
kb_safe(~valid) = spectrum_out.k(1);
phi_target = ones(numel(kb_safe), 1) .* look_azimuth;
b_bragg = combine_bragg_directions(spectrum_out, component, kb_safe, ...
    phi_target, bragg_directions, fill_value);
b_bragg(~valid(:)) = fill_value;
height_spectrum = b_bragg ./ kb_safe(:).^4;
height_spectrum(~valid(:)) = fill_value;
if include_ring_waves
    height_spectrum = height_spectrum + ring_wave_height_spectrum(kb_safe(:), ...
        rain_rate_mm_per_h, 'model_params', model_params, ...
        'ring_params', ring_params);
    height_spectrum(~valid(:)) = fill_value;
end
gpol = bragg_polarization_factor(theta, polarization, 'radar', radar, ...
    'degrees', false);
sigma0 = radar.bragg_constant .* radar.electromagnetic_wavenumber.^4 .* ...
    cos(theta(:)).^4 .* abs(gpol(:)).^2 .* height_spectrum;
sigma0 = reshape(sigma0, size(kb));
b_bragg = reshape(b_bragg, size(kb));
height_spectrum = reshape(height_spectrum, size(kb));
end

function b_bragg = combine_bragg_directions( ...
    spectrum_out, component, k_sample, phi_target, bragg_directions, fill_value)
b_forward = interp_directional_spectrum(spectrum_out.k, spectrum_out.phi, ...
    spectrum_out.(component), k_sample, phi_target, fill_value);
mode = lower(char(bragg_directions));
if strcmp(mode, 'one_sided')
    b_bragg = b_forward;
    return
end

b_reverse = interp_directional_spectrum(spectrum_out.k, spectrum_out.phi, ...
    spectrum_out.(component), k_sample, phi_target + pi, fill_value);
switch mode
    case 'two_sided_sum'
        b_bragg = b_forward + b_reverse;
    case 'two_sided_mean'
        b_bragg = 0.5 .* (b_forward + b_reverse);
    otherwise
        error('bragg_nrcs:InvalidBraggDirections', ...
            ['bragg_directions must be one_sided, two_sided_sum, ' ...
             'or two_sided_mean']);
end
end

function [nodes, weights] = gauss_hermite(n)
% Nodes and weights for integral exp(-x^2) f(x) dx.
n = double(n);
if n < 1
    error('n must be positive');
end
if n == 1
    nodes = 0.0;
    weights = sqrt(pi);
    return
end
offdiag = sqrt((1:n-1) ./ 2.0);
J = diag(offdiag, 1) + diag(offdiag, -1);
[V, D] = eig(J);
nodes = diag(D);
[nodes, order] = sort(nodes);
V = V(:, order);
weights = sqrt(pi) .* (V(1, :).^2).';
nodes = nodes(:);
end

function sigma0_avg = gaussian_tilt_average( ...
    spectrum_out, theta, tilt_mss, polarization, look_azimuth, component, ...
    radar, include_ring_waves, rain_rate_mm_per_h, model_params, ring_params, ...
    fill_value, bragg_directions, method, num_points, grid_std)
tilt_mss = max(double(tilt_mss), 0.0);
if tilt_mss <= 0.0
    sigma0_avg = bragg_sigma0_for_theta(spectrum_out, theta, polarization, ...
        look_azimuth, component, radar, include_ring_waves, ...
        rain_rate_mm_per_h, model_params, ring_params, fill_value, ...
        bragg_directions);
    return
end

method = lower(method);
switch method
    case 'hermite'
        [nodes, weights] = gauss_hermite(num_points);
        slopes = sqrt(2.0 .* tilt_mss) .* nodes;
        norm_weights = weights ./ sqrt(pi);
    case 'grid'
        count = max(double(num_points), 3);
        if mod(count, 2) == 0
            count = count + 1;
        end
        slope_std = sqrt(tilt_mss);
        slopes = linspace(-double(grid_std) .* slope_std, ...
            double(grid_std) .* slope_std, count).';
        pdf = exp(-0.5 .* (slopes ./ slope_std).^2);
        trapz_weights = ones(size(slopes));
        trapz_weights(1) = 0.5;
        trapz_weights(end) = 0.5;
        delta = slopes(2) - slopes(1);
        norm_weights = pdf .* trapz_weights .* delta;
        norm_weights = norm_weights ./ sum(norm_weights);
    otherwise
        error('tilt_integration must be grid or hermite');
end

sigma0_avg = zeros(size(theta));
for i = 1:numel(slopes)
    local_theta = theta - slopes(i);
    sigma_local = bragg_sigma0_for_theta(spectrum_out, local_theta, ...
        polarization, look_azimuth, component, radar, include_ring_waves, ...
        rain_rate_mm_per_h, model_params, ring_params, 0.0, bragg_directions);
    sigma_local(~isfinite(sigma_local)) = 0.0;
    sigma0_avg = sigma0_avg + norm_weights(i) .* sigma_local;
end
end

function out = nrcs_from_spectrum(spectrum_out, incidence_angle, varargin)
p = inputParser;
addParameter(p, 'polarization', '');
addParameter(p, 'look_azimuth', 0.0);
addParameter(p, 'component', 'B');
addParameter(p, 'radar', radar_params());
addParameter(p, 'include_ring_waves', false);
addParameter(p, 'rain_rate_mm_per_h', 0.0);
addParameter(p, 'model_params', yurovskaya2013('params'));
addParameter(p, 'ring_params', ring_wave_params());
addParameter(p, 'include_breaking_waves', false);
addParameter(p, 'u10_breaking', []);
addParameter(p, 'breaking_params', breaking_wave_params());
addParameter(p, 'include_long_wave_tilt', false);
addParameter(p, 'u10_tilt', []);
addParameter(p, 'inverse_wave_age_tilt', 1.0);
addParameter(p, 'kp_max_tilt', []);
addParameter(p, 'tilt_mss', []);
addParameter(p, 'tilt_k_max', 10.0);
addParameter(p, 'tilt_num_points', 101);
addParameter(p, 'tilt_integration', 'grid');
addParameter(p, 'tilt_grid_std', 5.0);
addParameter(p, 'bragg_directions', 'two_sided_mean');
addParameter(p, 'degrees', true);
addParameter(p, 'fill_value', NaN);
parse(p, varargin{:});
if isempty(p.Results.polarization)
    error('polarization is required');
end
radar = merge_radar(p.Results.radar);
ring = merge_ring(p.Results.ring_params);
theta = incidence_angle;
if p.Results.degrees
    theta = deg2rad(theta);
end
kb = bragg_wavenumber(theta, 'radar', radar, 'degrees', false);
[sigma0_untilted, b_bragg, height_spectrum] = bragg_sigma0_for_theta( ...
    spectrum_out, theta, p.Results.polarization, p.Results.look_azimuth, ...
    p.Results.component, radar, p.Results.include_ring_waves, ...
    p.Results.rain_rate_mm_per_h, p.Results.model_params, ring, ...
    p.Results.fill_value, p.Results.bragg_directions);

if p.Results.include_long_wave_tilt
    tilt_mss = p.Results.tilt_mss;
    if isempty(tilt_mss)
        tilt_mss = long_wave_slope_variance(spectrum_out, ...
            'look_azimuth', p.Results.look_azimuth, ...
            'u10', p.Results.u10_tilt, ...
            'inverse_wave_age', p.Results.inverse_wave_age_tilt, ...
            'kp_max', p.Results.kp_max_tilt, ...
            'max_tilt_wavenumber', p.Results.tilt_k_max, ...
            'model_params', p.Results.model_params);
    end
    sigma0_bragg = gaussian_tilt_average(spectrum_out, theta, tilt_mss, ...
        p.Results.polarization, p.Results.look_azimuth, p.Results.component, ...
        radar, p.Results.include_ring_waves, p.Results.rain_rate_mm_per_h, ...
        p.Results.model_params, ring, 0.0, p.Results.bragg_directions, ...
        p.Results.tilt_integration, p.Results.tilt_num_points, ...
        p.Results.tilt_grid_std);
else
    tilt_mss = 0.0;
    sigma0_bragg = sigma0_untilted;
end

if p.Results.include_breaking_waves
    if isempty(p.Results.u10_breaking)
        error('u10_breaking is required when include_breaking_waves is true');
    end
    breaking = breaking_wave_nrcs(theta, ...
        'u10', p.Results.u10_breaking, ...
        'polarization', p.Results.polarization, ...
        'look_azimuth', p.Results.look_azimuth, ...
        'params', p.Results.breaking_params, ...
        'degrees', false);
    sigma0_breaking = breaking.sigma0;
    whitecap = ones(size(sigma0_breaking)) .* breaking.whitecap_fraction;
else
    sigma0_breaking = zeros(size(sigma0_bragg));
    whitecap = zeros(size(sigma0_bragg));
end
sigma0 = sigma0_bragg + sigma0_breaking;
sigma0_db = db_from_sigma0(sigma0);
sigma0_bragg_db = db_from_sigma0(sigma0_bragg);
sigma0_breaking_db = db_from_sigma0(sigma0_breaking);

ring_height = zeros(size(kb(:)));
if p.Results.include_ring_waves
    valid_ring = kb > 0.0;
    kb_safe = kb(:);
    kb_safe(~valid_ring(:)) = spectrum_out.k(1);
    ring_height(valid_ring(:)) = ring_wave_height_spectrum(kb_safe(valid_ring(:)), ...
        p.Results.rain_rate_mm_per_h, 'model_params', p.Results.model_params, ...
        'ring_params', ring);
end
out.sigma0 = reshape(sigma0, size(kb));
out.sigma0_db = reshape(sigma0_db, size(kb));
out.sigma0_bragg = reshape(sigma0_bragg, size(kb));
out.sigma0_bragg_db = reshape(sigma0_bragg_db, size(kb));
out.sigma0_breaking = reshape(sigma0_breaking, size(kb));
out.sigma0_breaking_db = reshape(sigma0_breaking_db, size(kb));
out.whitecap_fraction = reshape(whitecap, size(kb));
out.sigma0_untilted = reshape(sigma0_untilted, size(kb));
out.tilt_mss = ones(size(kb)) .* tilt_mss;
out.k_bragg = kb;
out.bragg_saturation = reshape(b_bragg, size(kb));
out.height_spectrum = reshape(height_spectrum, size(kb));
out.ring_height_spectrum = reshape(ring_height, size(kb));
out.bragg_directions = lower(char(p.Results.bragg_directions));
end

function db = db_from_sigma0(sigma0)
db = -inf(size(sigma0));
mask = sigma0 > 0.0;
db(mask) = 10.0 .* log10(sigma0(mask));
end

function a = angle_wrap(a)
a = mod(a + pi, 2.0 .* pi) - pi;
end

function out = nrcs_polarizations(spectrum_out, incidence_angle, varargin)
vv = nrcs_from_spectrum(spectrum_out, incidence_angle, varargin{:}, ...
    'polarization', 'VV');
hh = nrcs_from_spectrum(spectrum_out, incidence_angle, varargin{:}, ...
    'polarization', 'HH');
out.VV = vv;
out.HH = hh;
end
