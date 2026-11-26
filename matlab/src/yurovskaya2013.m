function varargout = yurovskaya2013(action, varargin)
%YUROVSKAYA2013  Yurovskaya et al. (2013) short-wave spectrum utilities.
%
% Dispatcher-style MATLAB port of yurovskaya2013.py.
%
% Examples
% --------
% k = logspace(log10(5), log10(3000), 700).';
% phi = linspace(0, 2*pi, 361);
% out = yurovskaya2013('spectrum', k, 'phi', phi, 'ustar', 0.5, ...
%     'rain_rate_mm_per_h', 40);
%
% Available actions include:
%   'params', 'spectrum', 'omnidirectional', 'friction_velocity_from_u10',
%   'wind_at_height_inverse_k', 'omega', 'phase_speed',
%   'roughness_length_from_ustar', 'cp06_growth_coefficient',
%   'cp06_direction_factor',
%   'rain_effective_viscosity', 'rain_layer_eddy_viscosity',
%   'marshall_palmer_dsd', 'drop_terminal_velocity', 'beta_growth',
%   'effective_beta', 'donelan_long_wave_spectrum',
%   'blend_long_short_spectrum'.

if nargin < 1
    action = 'params';
end

switch lower(action)
    case 'params'
        varargout{1} = default_params();
    case 'spectrum'
        varargout{1} = spectrum(varargin{:});
    case 'omnidirectional'
        varargout{1} = omnidirectional(varargin{:});
    case 'friction_velocity_from_u10'
        varargout{1} = friction_velocity_from_u10(varargin{:});
    case 'wind_at_height_inverse_k'
        varargout{1} = wind_at_height_inverse_k(varargin{:});
    case 'roughness_length_from_ustar'
        varargout{1} = roughness_length_from_ustar(varargin{:});
    case 'cp06_growth_coefficient'
        varargout{1} = cp06_growth_coefficient(varargin{:});
    case 'cp06_direction_factor'
        varargout{1} = cp06_direction_factor(varargin{:});
    case 'omega'
        varargout{1} = omega(varargin{:});
    case 'phase_speed'
        varargout{1} = phase_speed(varargin{:});
    case 'tuning_f'
        varargout{1} = tuning_f(varargin{:});
    case 'n_exponent'
        varargout{1} = n_exponent(varargin{:});
    case 'alpha_threshold'
        varargout{1} = alpha_threshold(varargin{:});
    case 'marshall_palmer_dsd'
        varargout{1} = marshall_palmer_dsd(varargin{:});
    case 'drop_terminal_velocity'
        varargout{1} = drop_terminal_velocity(varargin{:});
    case 'rain_layer_eddy_viscosity'
        varargout{1} = rain_layer_eddy_viscosity(varargin{:});
    case 'rain_effective_viscosity'
        varargout{1} = rain_effective_viscosity(varargin{:});
    case 'beta_growth'
        varargout{1} = beta_growth(varargin{:});
    case 'effective_beta'
        varargout{1} = effective_beta(varargin{:});
    case 'donelan_long_wave_spectrum'
        varargout{1} = donelan_long_wave_spectrum(varargin{:});
    case 'blend_long_short_spectrum'
        varargout{1} = blend_long_short_spectrum(varargin{:});
    otherwise
        error('yurovskaya2013:UnknownAction', 'Unknown action: %s', action);
end
end

function params = default_params()
params.g = 9.81;
params.rho_water = 1025.0;
params.rho_air = 1.225;
params.surface_tension = 0.074;
params.nu_water = 1.0e-6;
params.c_beta = 1.2e-3;
params.c_beta_mean = 0.03;
params.von_karman = 0.4;
params.charnock_constant = 0.011;
params.cp06_c_beta_scale = 2.0;
params.c_break = 4.5e-3;
params.ng = 10.0;
params.alpha0 = 1.5e-3;
params.k_transition_factor = 0.25;
params.pc_low_factor = 1.5;
params.newton_iterations = 3;
params.rain_mixed_layer_depth = 0.19;
params.rain_eddy_constant = 0.2095;
params.rain_drop_min_diameter = 0.2e-3;
params.rain_drop_max_diameter = 8.0e-3;
params.rain_viscosity_floor = true;
params.gamma = params.surface_tension / params.rho_water;
params.k_star = sqrt(params.g / params.gamma);
params.k_break = params.k_transition_factor * params.k_star;
end

function params = merge_params(params)
base = default_params();
if nargin < 1 || isempty(params)
    params = base;
    return
end
names = fieldnames(base);
for i = 1:numel(names)
    if ~isfield(params, names{i}) || isempty(params.(names{i}))
        params.(names{i}) = base.(names{i});
    end
end
params.gamma = params.surface_tension / params.rho_water;
params.k_star = sqrt(params.g / params.gamma);
params.k_break = params.k_transition_factor * params.k_star;
end

function ustar = friction_velocity_from_u10(u10)
cd = (0.8 + 0.065 .* u10) .* 1.0e-3;
ustar = sqrt(cd) .* u10;
end

function z0 = roughness_length_from_ustar(ustar, varargin)
if nargin >= 2, params = merge_params(varargin{1}); else, params = default_params(); end
if ustar <= 0.0
    z0 = 0.0;
else
    z0 = params.charnock_constant .* ustar.^2 ./ params.g;
end
end

function c_beta = cp06_growth_coefficient(k, ustar, varargin)
p = inputParser;
addParameter(p, 'params', default_params());
addParameter(p, 'z0', []);
parse(p, varargin{:});
params = merge_params(p.Results.params);
k = k(:);
if ustar <= 0.0
    c_beta = zeros(size(k));
    return
end
z0 = p.Results.z0;
if isempty(z0), z0 = roughness_length_from_ustar(ustar, params); end
if z0 <= 0.0, error('z0 must be positive'); end
c = phase_speed(k, params);
log_pi_over_kzc = log(pi ./ (k .* z0)) - params.von_karman .* c ./ ustar;
c_beta = params.cp06_c_beta_scale .* (params.rho_air ./ params.rho_water) .* ...
    log_pi_over_kzc ./ params.von_karman;
end

function factor = cp06_direction_factor(phi)
wrapped = angle(exp(1i .* phi));
factor = exp(-(wrapped.^2));
end

function uk = wind_at_height_inverse_k(k, ustar, varargin)
p = inputParser;
addParameter(p, 'z0', []);
addParameter(p, 'kappa', 0.4);
parse(p, varargin{:});
k = k(:);
if ustar <= 0.0
    uk = zeros(size(k));
    return
end
z0 = p.Results.z0;
if isempty(z0)
    z0 = 0.011 * ustar.^2 / 9.81;
end
z = 1.0 ./ max(k, realmin);
uk = (ustar / p.Results.kappa) .* max(log(z ./ z0), 0.0);
end

function w = omega(k, params)
if nargin < 2, params = default_params(); end
params = merge_params(params);
w = sqrt(params.g .* k + params.gamma .* k.^3);
end

function c = phase_speed(k, params)
if nargin < 2, params = default_params(); end
c = omega(k, params) ./ k;
end

function f = tuning_f(k, cutoff, params)
if nargin < 3, params = default_params(); end
params = merge_params(params);
if nargin < 2 || isempty(cutoff)
    cutoff = params.k_break;
end
f = 0.5 .* (1.0 + tanh(2.0 .* (log(k) - log(cutoff))));
end

function n = n_exponent(k, params)
if nargin < 2, params = default_params(); end
params = merge_params(params);
f = tuning_f(k, [], params);
inv_n = (1.0 - 1.0 ./ params.ng) .* f + 1.0 ./ params.ng;
n = 1.0 ./ inv_n;
end

function alpha = alpha_threshold(k, params)
if nargin < 2, params = default_params(); end
params = merge_params(params);
n = n_exponent(k, params);
alpha = params.alpha0 .* params.c_beta_mean .^ (-1.0 ./ n);
end

function n_d = marshall_palmer_dsd(diameter, rain_rate_mm_per_h)
diameter = diameter(:);
rr = rain_rate_mm_per_h;
if rr <= 0.0
    n_d = zeros(size(diameter));
    return
end
diameter_mm = diameter .* 1.0e3;
lambda_per_mm = 4.1 .* rr .^ (-0.21);
n_d = 8.0e6 .* exp(-lambda_per_mm .* diameter_mm);
end

function w = drop_terminal_velocity(diameter)
diameter_mm = diameter .* 1.0e3;
w = 9.43 .* (1.0 - exp(-(diameter_mm ./ 1.77) .^ 1.147));
end

function nu_e = rain_layer_eddy_viscosity(rain_rate_mm_per_h, varargin)
p = inputParser;
addParameter(p, 'params', default_params());
addParameter(p, 'num_drop_bins', 512);
parse(p, varargin{:});
params = merge_params(p.Results.params);
rr = rain_rate_mm_per_h;
if rr <= 0.0
    nu_e = params.nu_water;
    return
end
d = linspace(params.rain_drop_min_diameter, params.rain_drop_max_diameter, ...
    p.Results.num_drop_bins).';
n_d = marshall_palmer_dsd(d, rr);
w = drop_terminal_velocity(d);
energy_flux_by_diameter = n_d .* (pi / 12.0) .* params.rho_water .* d.^3 .* w.^3;
energy_length_weight = energy_flux_by_diameter .* d;
velocity_scale = (trapz(d, energy_length_weight) ./ ...
    (params.rho_water .* params.rain_mixed_layer_depth)) .^ (1.0 / 3.0);
denom = max(trapz(d, energy_length_weight), realmin);
length_scale = trapz(d, energy_length_weight .* d) ./ denom;
nu_e = params.rain_eddy_constant .* length_scale .* velocity_scale;
if params.rain_viscosity_floor
    nu_e = max(params.nu_water, nu_e);
end
end

function nu_r = rain_effective_viscosity(k, rain_rate_mm_per_h, params)
if nargin < 3, params = default_params(); end
params = merge_params(params);
k = k(:);
nu_e = rain_layer_eddy_viscosity(rain_rate_mm_per_h, 'params', params);
weight = exp(-2.0 .* k .* params.rain_mixed_layer_depth);
nu_r = nu_e .* (1.0 - weight) + params.nu_water .* weight;
end

function nu = viscosity_array(k, params, rain_rate_mm_per_h, viscosity)
k = k(:);
if ~isempty(viscosity) && ~isempty(rain_rate_mm_per_h)
    error('pass either viscosity or rain_rate_mm_per_h, not both');
end
if ~isempty(viscosity)
    if isscalar(viscosity)
        nu = ones(size(k)) .* viscosity;
    else
        nu = viscosity(:);
        if numel(nu) ~= numel(k)
            error('viscosity must be scalar or have the same length as k');
        end
    end
elseif ~isempty(rain_rate_mm_per_h)
    nu = rain_effective_viscosity(k, rain_rate_mm_per_h, params);
else
    nu = ones(size(k)) .* params.nu_water;
end
end

function beta = beta_growth(k, phi, ustar, varargin)
p = inputParser;
addParameter(p, 'params', default_params());
addParameter(p, 'uk', []);
addParameter(p, 'wind_input', 'yurovskaya_a2');
parse(p, varargin{:});
params = merge_params(p.Results.params);
k = k(:);
phi = phi(:).';
wind_input = lower(char(p.Results.wind_input));
if ~ismember(wind_input, {'yurovskaya_a2', 'cp06_eq6'})
    error('wind_input must be yurovskaya_a2 or cp06_eq6');
end
uk = p.Results.uk;
if isempty(uk)
    uk = wind_at_height_inverse_k(k, ustar);
else
    uk = uk(:);
end
c = phase_speed(k, params);
if strcmp(wind_input, 'cp06_eq6')
    c_beta_cp06 = cp06_growth_coefficient(k, ustar, 'params', params);
    beta = c_beta_cp06 .* ustar.^2 ./ c.^2 .* cp06_direction_factor(phi);
    return
end
cos_phi = cos(phi);
angular_factor = 1.0 + cos_phi.^2;
beta = params.c_beta .* angular_factor .* ustar .* ...
    (uk .* cos_phi - c) ./ c.^2;
end

function beta_eff = effective_beta(k, phi, ustar, varargin)
p = inputParser;
addParameter(p, 'params', default_params());
addParameter(p, 'uk', []);
addParameter(p, 'viscosity', []);
addParameter(p, 'wind_input', 'yurovskaya_a2');
parse(p, varargin{:});
params = merge_params(p.Results.params);
k = k(:);
nu = p.Results.viscosity;
if isempty(nu), nu = params.nu_water; end
if isscalar(nu), nu = ones(size(k)) .* nu; else, nu = nu(:); end
beta_wind = beta_growth(k, phi, ustar, 'params', params, 'uk', p.Results.uk, ...
    'wind_input', p.Results.wind_input);
viscous = 4.0 .* nu .* k.^2 ./ omega(k, params);
beta_eff = beta_wind - viscous;
end

function chi = pc_filter(k, params)
if nargin < 2, params = default_params(); end
params = merge_params(params);
kpc_low = params.pc_low_factor .* params.k_star;
kpc_high = params.k_star.^2 ./ params.k_break;
chi = tuning_f(k, kpc_low, params) - tuning_f(k, kpc_high, params);
end

function out = donelan_long_wave_spectrum(k, phi, varargin)
p = inputParser;
addParameter(p, 'u10', []);
addParameter(p, 'inverse_wave_age', 1.0);
addParameter(p, 'kp_max', []);
addParameter(p, 'wind_direction', 0.0);
addParameter(p, 'params', default_params());
parse(p, varargin{:});
if isempty(p.Results.u10)
    error('u10 is required');
end
params = merge_params(p.Results.params);
k = k(:);
phi = phi(:).';
if p.Results.u10 <= 0.0
    out.B_long = zeros(numel(k), numel(phi));
    out.S_long = out.B_long;
    out.B0_long = zeros(size(k));
    out.kp = NaN;
    return
end
inverse_wave_age = p.Results.inverse_wave_age;
cp = p.Results.u10 ./ inverse_wave_age;
kp_uncapped = params.g ./ cp.^2;
if isempty(p.Results.kp_max)
    kp = kp_uncapped;
else
    kp = min(kp_uncapped, p.Results.kp_max);
end
omega_p = sqrt(params.g .* kp);
w = sqrt(params.g .* k);
x = max(w ./ omega_p, realmin);
alpha = 0.006 .* inverse_wave_age.^0.55;
if inverse_wave_age <= 1.0
    gamma_peak = 1.7;
else
    gamma_peak = min(1.7 + 6.0 .* log10(inverse_wave_age), 6.0);
end
sigma = 0.08 .* (1.0 + 4.0 .* inverse_wave_age.^(-3));
peak_shape = exp(-((x - 1.0).^2) ./ (2.0 .* sigma.^2));
energy_omega = alpha .* params.g.^2 ./ (omega_p .* w.^4) .* ...
    exp(-(omega_p ./ w).^4) .* gamma_peak.^peak_shape;
domega_dk = 0.5 .* params.g ./ w;
s0_k = energy_omega .* domega_dk;
b0_long = k.^4 .* s0_k;
spread_beta = zeros(size(x));
mask1 = x < 0.95;
mask2 = x >= 0.95 & x < 1.6;
spread_beta(mask1) = 2.61 .* max(x(mask1), 0.56).^1.3;
spread_beta(mask2) = 2.28 .* x(mask2).^(-1.3);
spread_beta(~mask1 & ~mask2) = 1.24;
angle = angle_wrap(phi - p.Results.wind_direction);
directional = 0.5 .* spread_beta .* sech(spread_beta .* angle).^2;
normv = trapz(phi, directional, 2);
directional = directional ./ max(normv, realmin);
out.B_long = b0_long .* directional;
out.S_long = out.B_long ./ k.^4;
out.B0_long = b0_long;
out.kp = kp;
out.kp_uncapped = kp_uncapped;
out.kp_max = p.Results.kp_max;
end

function out = blend_long_short_spectrum(short_out, varargin)
p = inputParser;
addParameter(p, 'u10', []);
addParameter(p, 'inverse_wave_age', 1.0);
addParameter(p, 'kp_max', []);
addParameter(p, 'k_cut_factor', 10.0);
addParameter(p, 'blend_width', 3.0);
addParameter(p, 'wind_direction', 0.0);
addParameter(p, 'params', default_params());
parse(p, varargin{:});
if isempty(p.Results.u10)
    error('u10 is required');
end
long_out = donelan_long_wave_spectrum(short_out.k, short_out.phi, ...
    'u10', p.Results.u10, ...
    'inverse_wave_age', p.Results.inverse_wave_age, ...
    'kp_max', p.Results.kp_max, ...
    'wind_direction', p.Results.wind_direction, ...
    'params', p.Results.params);
kp = long_out.kp;
if isfinite(kp) && kp > 0.0
    k_cut = p.Results.k_cut_factor .* kp;
    w_long = 0.5 .* (1.0 - tanh(p.Results.blend_width .* log(short_out.k ./ k_cut)));
else
    k_cut = NaN;
    w_long = zeros(size(short_out.k));
end
out = short_out;
out.B_short = short_out.B;
out.B_long = long_out.B_long;
out.B_total = w_long .* long_out.B_long + (1.0 - w_long) .* short_out.B;
out.B = out.B_total;
out.long_weight = w_long;
out.kp_long = kp;
out.kp_long_uncapped = long_out.kp_uncapped;
out.kp_long_max = long_out.kp_max;
out.k_cut_long_short = k_cut;
end

function y = sech(x)
y = 1.0 ./ cosh(x);
end

function a = angle_wrap(a)
a = mod(a + pi, 2.0 .* pi) - pi;
end

function out = interp_logk(values, k_grid, k_target)
log_grid = log(k_grid(:));
log_target = log(k_target(:));
out = zeros(numel(k_target), size(values, 2));
for j = 1:size(values, 2)
    out(:, j) = interp1(log_grid, values(:, j), log_target, 'linear', 0.0);
end
end

function source = breaking_source_wind(k, phi, bw, beta_eff, params)
k = k(:);
phi = phi(:).';
logk = log(k);
dphi = 2.0 .* pi ./ numel(phi);
integrand = omega(k, params) .* max(beta_eff, 0.0) .* max(bw, 0.0);
source = zeros(size(bw));
for i = 1:numel(k)
    upper = min(k(i) ./ 10.0, params.k_break);
    if upper <= k(1)
        continue
    end
    mask = k <= upper;
    if nnz(mask) < 2
        continue
    end
    integral = trapz(logk(mask), sum(integrand(mask, :), 2) .* dphi);
    source(i, :) = params.c_break .* integral ./ omega(k(i), params);
end
end

function [bw, qwb] = solve_bw(k, phi, ustar, params, uk, viscosity, wind_input)
beta_eff = effective_beta(k, phi, ustar, 'params', params, 'uk', uk, ...
    'viscosity', viscosity, 'wind_input', wind_input);
n = n_exponent(k, params);
alpha = alpha_threshold(k, params);
bw = max(alpha .* max(beta_eff, 0.0) .^ (1.0 ./ n), 0.0);

for iter = 1:params.newton_iterations
    qwb = breaking_source_wind(k, phi, bw, beta_eff, params);
    b_down = alpha .* max(beta_eff, 0.0) .^ (1.0 ./ n);
    b_cross = alpha .^ (n ./ (n + 1.0)) .* max(qwb, 0.0) .^ (1.0 ./ (n + 1.0));
    b_up = zeros(size(beta_eff));
    mask = beta_eff < 0.0;
    b_up(mask) = -qwb(mask) ./ min(beta_eff(mask), -1.0e-30);
    first_guess = max(b_down, min(b_cross, b_up));
    bw = max(bw, first_guess .* (bw <= 0.0));
    q = beta_eff .* bw - bw .* (bw ./ alpha) .^ n + qwb;
    dq = beta_eff - (n + 1.0) .* (bw ./ alpha) .^ n;
    dq_safe = dq;
    dq_safe(abs(dq_safe) <= 1.0e-30) = -1.0e-30;
    bw = max(bw - q ./ dq_safe, 0.0);
end
qwb = breaking_source_wind(k, phi, bw, beta_eff, params);
end

function qpc = parasitic_source(k, bw, params)
k_carrier = params.k_star.^2 ./ k(:);
bw_at_k = interp_logk(bw, k, k_carrier);
alpha_at_k = alpha_threshold(k_carrier, params);
n_at_k = n_exponent(k_carrier, params);
qpc = pc_filter(k, params) .* bw_at_k .* (bw_at_k ./ alpha_at_k) .^ n_at_k;
end

function out = spectrum(k, varargin)
p = inputParser;
addParameter(p, 'phi', []);
addParameter(p, 'u10', []);
addParameter(p, 'ustar', []);
addParameter(p, 'uk', []);
addParameter(p, 'rain_rate_mm_per_h', []);
addParameter(p, 'viscosity', []);
addParameter(p, 'params', default_params());
addParameter(p, 'wind_input', 'yurovskaya_a2');
parse(p, varargin{:});
params = merge_params(p.Results.params);
wind_input = lower(char(p.Results.wind_input));
if ~ismember(wind_input, {'yurovskaya_a2', 'cp06_eq6'})
    error('wind_input must be yurovskaya_a2 or cp06_eq6');
end
k = k(:);
if any(k <= 0.0) || any(diff(k) <= 0.0)
    error('k must be a strictly increasing positive vector');
end
phi = p.Results.phi;
if isempty(phi)
    phi = linspace(0.0, 2.0 .* pi, 360 + 1);
    phi = phi(1:end-1);
else
    phi = phi(:).';
end
ustar = p.Results.ustar;
if isempty(ustar)
    if isempty(p.Results.u10)
        error('pass either u10 or ustar');
    end
    ustar = friction_velocity_from_u10(p.Results.u10);
end
uk = p.Results.uk;
if ~isempty(uk)
    uk = uk(:);
    if numel(uk) ~= numel(k)
        error('uk must have the same length as k');
    end
end
nu = viscosity_array(k, params, p.Results.rain_rate_mm_per_h, p.Results.viscosity);
[bw, qwb] = solve_bw(k, phi, ustar, params, uk, nu, wind_input);
qpc = parasitic_source(k, bw, params);
alpha = alpha_threshold(k, params);
visc = 4.0 .* nu .* k.^2 ./ omega(k, params);
bpc = 0.5 .* alpha .* (-visc + sqrt(visc.^2 + 4.0 .* qpc ./ alpha));

out.k = k;
out.phi = phi;
out.Bw = bw;
out.Bpc = bpc;
out.B = bw + bpc;
out.Qwb = qwb;
out.Qpc = qpc;
out.n = n_exponent(k, params);
out.alpha = alpha_threshold(k, params);
out.chi = pc_filter(k, params);
out.viscosity = nu;
out.wind_input = wind_input;
end

function bo = omnidirectional(component, phi)
bo = trapz(phi, component, 2);
end
