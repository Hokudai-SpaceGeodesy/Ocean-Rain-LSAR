function result = plot_corrected_model_vv_hh(varargin)
%PLOT_CORRECTED_MODEL_VV_HH Plot original, factor-corrected, and uniform model.
%
% MATLAB counterpart of plot_corrected_model_vv_hh.py.  The uniform model is
% model_uniform = median(block-mean model in observed domain) * factor unless
% vv_uniform_sigma0 / hh_uniform_sigma0 are supplied explicitly.

p = inputParser;
addParameter(p, 'model_mat', 'outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.mat');
addParameter(p, 'comparison_mat', 'outputs/observed_block10_model_cp06_native_vv_hh_linear_outline.mat');
addParameter(p, 'model_kind', 'auto');
addParameter(p, 'vv_factor', []);
addParameter(p, 'hh_factor', []);
addParameter(p, 'vv_uniform_sigma0', []);
addParameter(p, 'hh_uniform_sigma0', []);
addParameter(p, 'out', 'outputs/model_cp06_corrected_vv_hh_linear_matlab.png');
parse(p, varargin{:});
args = p.Results;

model = load_result_struct(args.model_mat);
comparison = load_result_struct(args.comparison_mat);
block = double(comparison.block);
domain_mask = logical(comparison.observed_domain_mask);
[vv_key, hh_key, model_label] = choose_model_fields(model, args.model_kind);

vv = positive_sigma0(single(model.(vv_key)));
hh = positive_sigma0(single(model.(hh_key)));
vv_block = block_mean(vv, block);
hh_block = block_mean(hh, block);

vv_factor = args.vv_factor;
if isempty(vv_factor)
    vv_factor = median_factor(single(comparison.observed_vv_mean), vv_block, domain_mask);
end
hh_factor = args.hh_factor;
if isempty(hh_factor)
    hh_factor = median_factor(single(comparison.observed_hh_mean), hh_block, domain_mask);
end

vv_corr = positive_sigma0(vv .* single(vv_factor));
hh_corr = positive_sigma0(hh .* single(hh_factor));

vv_uniform_value = args.vv_uniform_sigma0;
if isempty(vv_uniform_value)
    vv_uniform_value = masked_median(vv_block, domain_mask) .* vv_factor;
end
hh_uniform_value = args.hh_uniform_sigma0;
if isempty(hh_uniform_value)
    hh_uniform_value = masked_median(hh_block, domain_mask) .* hh_factor;
end
vv_uniform = single(vv_uniform_value) .* ones(size(vv), 'single');
hh_uniform = single(hh_uniform_value) .* ones(size(hh), 'single');

lat = double(model.lat(:));
lon = double(model.lon(:));
vv_lim = color_limits({vv, vv_corr, vv_uniform});
hh_lim = color_limits({hh, hh_corr, hh_uniform});

out_path = char(args.out);
out_dir = fileparts(out_path);
if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1650 1000]);
tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
plot_panel(lon, lat, vv, 'VV model before correction', vv_lim);
plot_panel(lon, lat, vv_corr, sprintf('VV model corrected x %.6g', vv_factor), vv_lim);
plot_panel(lon, lat, vv_uniform, sprintf('VV uniform corrected = %.6g', vv_uniform_value), vv_lim);
plot_panel(lon, lat, hh, 'HH model before correction', hh_lim);
plot_panel(lon, lat, hh_corr, sprintf('HH model corrected x %.6g', hh_factor), hh_lim);
plot_panel(lon, lat, hh_uniform, sprintf('HH uniform corrected = %.6g', hh_uniform_value), hh_lim);

tau_eff = get_struct_scalar(model, 'tau_eff_s', 0.0);
sgtitle(sprintf('%s model sigma0 before/after linear and uniform bias correction, tau=%g s', ...
    model_label, tau_eff), 'Interpreter', 'none');
print(fig, out_path, '-dpng', '-r180');
close(fig);

result.png = out_path;
result.model_mat = char(args.model_mat);
result.comparison_mat = char(args.comparison_mat);
result.vv_key = vv_key;
result.hh_key = hh_key;
result.vv_factor = vv_factor;
result.hh_factor = hh_factor;
result.vv_uniform_sigma0 = vv_uniform_value;
result.hh_uniform_sigma0 = hh_uniform_value;
result.vv_color_limits = vv_lim;
result.hh_color_limits = hh_lim;

fprintf('png: %s\n', result.png);
fprintf('vv_factor=%.12g\n', result.vv_factor);
fprintf('hh_factor=%.12g\n', result.hh_factor);
fprintf('vv_uniform_sigma0=%.12g\n', result.vv_uniform_sigma0);
fprintf('hh_uniform_sigma0=%.12g\n', result.hh_uniform_sigma0);
end

function s = load_result_struct(path)
loaded = load(char(path));
if isfield(loaded, 'result')
    s = loaded.result;
elseif isfield(loaded, 'comparison')
    s = loaded.comparison;
else
    s = loaded;
end
end

function value = get_struct_scalar(s, field, default_value)
if isfield(s, field)
    value = double(s.(field));
else
    value = default_value;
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

function out = positive_sigma0(a)
out = single(a);
out(out <= 0.0 | ~isfinite(out)) = NaN;
end

function out = block_mean(a, block)
nr = floor(size(a, 1) / block) * block;
nc = floor(size(a, 2) / block) * block;
cropped = a(1:nr, 1:nc);
br = nr / block;
bc = nc / block;
x = reshape(cropped, block, br, block, bc);
finite = isfinite(x);
x(~finite) = 0;
count = squeeze(sum(sum(finite, 1), 3));
total = squeeze(sum(sum(double(x), 1), 3));
out = single(total ./ double(count));
out(count == 0) = NaN;
end

function f = median_factor(obs, model, mask)
valid = isfinite(obs) & isfinite(model) & obs > 0 & model > 0 & mask;
f = median(double(obs(valid)) ./ double(model(valid)), 'omitnan');
end

function m = masked_median(a, mask)
valid = isfinite(a) & a > 0 & mask;
m = median(double(a(valid)), 'omitnan');
end

function lim = color_limits(arrays)
vals = [];
for i = 1:numel(arrays)
    a = arrays{i};
    vals = [vals; double(a(isfinite(a)))]; %#ok<AGROW>
end
if isempty(vals)
    lim = [0.0, 1.0];
    return
end
lim = prctile(vals, [1, 99]);
lim(1) = max(0.0, lim(1));
if any(~isfinite(lim)) || abs(lim(2) - lim(1)) <= eps(max(abs([lim, 1])))
    center = median(vals, 'omitnan');
    pad = max(abs(center) .* 0.05, 1.0e-6);
    lim = [max(0.0, center - pad), center + pad];
end
end

function plot_panel(lon, lat, data, title_text, lim)
ax = nexttile;
h = imagesc(lon, lat, data);
set(gca, 'YDir', 'normal');
set(h, 'AlphaData', isfinite(data));
axis image;
xlabel('longitude [degE]');
ylabel('latitude [degN]');
title(title_text, 'Interpreter', 'none');
colormap(ax, parula(256));
caxis(lim);
colorbar;
set(gca, 'Color', 'w');
end
