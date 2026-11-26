function create_bias_region_selector(varargin)
%CREATE_BIAS_REGION_SELECTOR Create clickable bias-region selector HTML.
%
% This is the MATLAB counterpart of create_bias_region_selector.py.
% By default, it reads the high-resolution model MAT file and the observed
% VV/HH binary files, computes 10x10 block means, and writes an HTML
% fragment with click-and-drag rectangle selection.  Precomputed comparison
% MAT/NPZ files can still be used with input_format='mat' or 'npz'.
%
% Example:
%   create_bias_region_selector();
%   create_bias_region_selector('model_kind', 'transient');

p = inputParser;
addParameter(p, 'comparison_npz', ...
    'outputs/observed_block10_model_cp06_native_vv_hh_linear_outline.npz');
addParameter(p, 'model_npz', ...
    'outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.npz');
addParameter(p, 'comparison_mat', ...
    'outputs/observed_block10_model_cp06_native_vv_hh_linear_outline.mat');
addParameter(p, 'model_mat', ...
    'outputs/nrcs_hires_kyushu210907_cp06_inc365_tau25_twosided.mat');
addParameter(p, 'obs_vv', '210907_VV.mli.eqa');
addParameter(p, 'obs_hh', '210907_HH.mli.eqa');
addParameter(p, 'endian', 'big');
addParameter(p, 'block', 10);
addParameter(p, 'save_comparison_mat', '');
addParameter(p, 'input_format', 'raw_mat');
addParameter(p, 'model_kind', 'auto');
addParameter(p, 'wind_input', 'auto');
addParameter(p, 'out', ['/Users/furuya/.codex/visualizations/2026/07/11/', ...
    '019f4ef4-3d37-7e71-917d-eaa4fe2020a4/bias-region-selector.html']);
parse(p, varargin{:});
args = p.Results;

input_format = lower(char(args.input_format));
comparison_wind_input = 'unknown';
switch input_format
    case 'raw_mat'
        model = load_result_struct(args.model_mat);
        block = double(args.block);
        if block < 1 || fix(block) ~= block
            error('block must be a positive integer');
        end
        model_lat = double(model.lat(:));
        model_lon = double(model.lon(:));
        shape = [numel(model_lat), numel(model_lon)];
        obs_vv_native = positive_sigma0(read_float32_grid(char(args.obs_vv), shape, args.endian));
        obs_hh_native = positive_sigma0(read_float32_grid(char(args.obs_hh), shape, args.endian));
        [obs_vv, obs_vv_count] = block_nanmean(obs_vv_native, block);
        [obs_hh, obs_hh_count] = block_nanmean(obs_hh_native, block);
        domain_mask = isfinite(obs_vv) & isfinite(obs_hh);
        lat = block_coords(model_lat, block);
        lon = block_coords(model_lon, block);
        [vv_key, hh_key, model_label] = choose_model_fields_struct(model, args.model_kind);
        model_vv = block_mean(single(model.(vv_key)), block);
        model_hh = block_mean(single(model.(hh_key)), block);
        tau_eff = get_struct_scalar(model, 'tau_eff_s', 0.0);
        wind_input = wind_input_from_struct(model, args.wind_input);
        if ~isempty(args.save_comparison_mat)
            comparison = struct();
            comparison.observed_lat = lat;
            comparison.observed_lon = lon;
            comparison.model_lat = model_lat;
            comparison.model_lon = model_lon;
            comparison.block = block;
            comparison.observed_vv_mean = obs_vv;
            comparison.observed_hh_mean = obs_hh;
            comparison.observed_vv_count = obs_vv_count;
            comparison.observed_hh_count = obs_hh_count;
            comparison.observed_domain_mask = domain_mask;
            comparison.endian = char(args.endian);
            comparison.model = char(args.model_mat);
            comparison.model_wind_input = wind_input;
            save_comparison_path = char(args.save_comparison_mat);
            save_dir = fileparts(save_comparison_path);
            if ~isempty(save_dir) && exist(save_dir, 'dir') ~= 7
                mkdir(save_dir);
            end
            save(save_comparison_path, 'comparison', '-v7.3');
        end
    case 'mat'
        comparison = load_result_struct(args.comparison_mat);
        model = load_result_struct(args.model_mat);
        block = double(comparison.block);
        obs_vv = single(comparison.observed_vv_mean);
        obs_hh = single(comparison.observed_hh_mean);
        domain_mask = logical(comparison.observed_domain_mask);
        lat = double(comparison.observed_lat(:));
        lon = double(comparison.observed_lon(:));
        [vv_key, hh_key, model_label] = choose_model_fields_struct(model, args.model_kind);
        model_vv = block_mean(single(model.(vv_key)), block);
        model_hh = block_mean(single(model.(hh_key)), block);
        tau_eff = get_struct_scalar(model, 'tau_eff_s', 0.0);
        wind_input = wind_input_from_struct(model, args.wind_input);
        if isfield(comparison, 'model_wind_input')
            comparison_wind_input = lower(char(string(comparison.model_wind_input)));
        end
    case 'npz'
        comparison_dir = extract_npz_once(args.comparison_npz);
        model_dir = extract_npz_once(args.model_npz);
        cleanup_comparison = onCleanup(@() rmdir(comparison_dir, 's'));
        cleanup_model = onCleanup(@() rmdir(model_dir, 's'));
        block = double(read_npz_dir_array(comparison_dir, 'block'));
        obs_vv = single(read_npz_dir_array(comparison_dir, 'observed_vv_mean'));
        obs_hh = single(read_npz_dir_array(comparison_dir, 'observed_hh_mean'));
        domain_mask = logical(read_npz_dir_array(comparison_dir, 'observed_domain_mask'));
        lat = double(read_npz_dir_array(comparison_dir, 'observed_lat'));
        lon = double(read_npz_dir_array(comparison_dir, 'observed_lon'));
        [vv_key, hh_key, model_label] = choose_model_fields_dir(model_dir, args.model_kind);
        model_vv = block_mean(single(read_npz_dir_array(model_dir, vv_key)), block);
        model_hh = block_mean(single(read_npz_dir_array(model_dir, hh_key)), block);
        tau_eff = 0.0;
        if npz_dir_has_key(model_dir, 'tau_eff_s')
            tau_eff = double(read_npz_dir_array(model_dir, 'tau_eff_s'));
        end
        wind_input = wind_input_from_npz_dir(model_dir, args.wind_input);
        if npz_dir_has_key(comparison_dir, 'model_wind_input')
            comparison_wind_input = lower(char(string( ...
                read_npz_dir_array(comparison_dir, 'model_wind_input'))));
        end
    otherwise
        error('input_format must be mat or npz');
end
if ~strcmp(comparison_wind_input, 'unknown') && ~strcmp(comparison_wind_input, wind_input)
    error(['Comparison wind_input=%s does not match model wind_input=%s. ' ...
        'Regenerate the comparison file.'], comparison_wind_input, wind_input);
end

[vv_code, vv_min, vv_max, vv_n] = encode_log_ratio(obs_vv, model_vv, domain_mask);
[hh_code, hh_min, hh_max, hh_n] = encode_log_ratio(obs_hh, model_hh, domain_mask);
[vv_obs_code, vv_obs_min, vv_obs_max] = encode_log_value(obs_vv, domain_mask);
[vv_model_code, vv_model_min, vv_model_max] = encode_log_value(model_vv, domain_mask);
[hh_obs_code, hh_obs_min, hh_obs_max] = encode_log_value(obs_hh, domain_mask);
[hh_model_code, hh_model_min, hh_model_max] = encode_log_value(model_hh, domain_mask);
[display_code, display_min, display_max] = encode_display(model_vv);
mask_bits = packbits_rowmajor(domain_mask);
[mask_i, mask_j] = find(domain_mask);
if isempty(mask_i)
    obs_box = [-1, -1, -1, -1];
else
    obs_box = [min(mask_i) - 1, max(mask_i) - 1, min(mask_j) - 1, max(mask_j) - 1];
end

wind_label = wind_input_label(wind_input);
title_text = sprintf('Bias Region Selector: Observed / %s Model (%s, tau=%g s)', ...
    wind_label, model_label, tau_eff);

html = build_html( ...
    title_text, block, size(vv_code, 2), size(vv_code, 1), lon, lat, ...
    vv_min, vv_max, hh_min, hh_max, ...
    vv_obs_min, vv_obs_max, vv_model_min, vv_model_max, ...
    hh_obs_min, hh_obs_max, hh_model_min, hh_model_max, ...
    display_min, display_max, vv_n, hh_n, ...
    b64_uint16_rowmajor(vv_code), b64_uint16_rowmajor(hh_code), ...
    b64_uint16_rowmajor(vv_obs_code), b64_uint16_rowmajor(vv_model_code), ...
    b64_uint16_rowmajor(hh_obs_code), b64_uint16_rowmajor(hh_model_code), ...
    b64_uint8_rowmajor(display_code), matlab.net.base64encode(mask_bits), obs_box);

out_path = char(args.out);
out_dir = fileparts(out_path);
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
fid = fopen(out_path, 'w', 'n', 'UTF-8');
if fid < 0
    error('Could not open output HTML: %s', out_path);
end
cleanup = onCleanup(@() fclose(fid));
fwrite(fid, html, 'char');
fprintf('%s\n', out_path);
info = dir(out_path);
fprintf('%.1f KiB\n', info.bytes / 1024);
end

function wind_input = wind_input_from_struct(model, requested)
requested = lower(char(requested));
if isfield(model, 'wind_input')
    stored = lower(char(string(model.wind_input)));
else
    stored = 'unknown';
end
if strcmp(requested, 'auto')
    wind_input = stored;
elseif ~strcmp(stored, 'unknown') && ~strcmp(stored, requested)
    error(['Requested wind_input=%s conflicts with wind_input=%s stored in the model. ' ...
        'Regenerate or select the matching model file.'], requested, stored);
else
    wind_input = requested;
end
end

function wind_input = wind_input_from_npz_dir(npz_dir, requested)
requested = lower(char(requested));
if npz_dir_has_key(npz_dir, 'wind_input')
    stored = lower(char(string(read_npz_dir_array(npz_dir, 'wind_input'))));
elseif npz_dir_has_key(npz_dir, 'model_wind_input')
    stored = lower(char(string(read_npz_dir_array(npz_dir, 'model_wind_input'))));
else
    stored = 'unknown';
end
if strcmp(requested, 'auto')
    wind_input = stored;
elseif ~strcmp(stored, 'unknown') && ~strcmp(stored, requested)
    error(['Requested wind_input=%s conflicts with wind_input=%s stored in the model. ' ...
        'Regenerate or select the matching model file.'], requested, stored);
else
    wind_input = requested;
end
end

function label = wind_input_label(wind_input)
switch lower(char(wind_input))
    case 'cp06_eq6'
        label = 'CP06 Eq.6';
    case 'yurovskaya_a2'
        label = 'Yurovskaya A2';
    case 'unknown'
        label = 'unknown wind input';
    otherwise
        label = char(wind_input);
end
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
out = single(total ./ count);
out(count == 0) = NaN;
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

function [code, vmin, vmax, n] = encode_log_ratio(obs, model, mask)
valid = isfinite(obs) & isfinite(model) & obs > 0 & model > 0 & mask;
log_ratio = NaN(size(obs), 'single');
log_ratio(valid) = log10(obs(valid) ./ model(valid));
finite = isfinite(log_ratio);
n = nnz(finite);
vmin = double(min(log_ratio(finite), [], 'all'));
vmax = double(max(log_ratio(finite), [], 'all'));
code = uint16(65535 .* ones(size(obs), 'uint16'));
if abs(vmax - vmin) <= eps(max(abs([vmin, vmax, 1])))
    code(finite) = uint16(32767);
else
    scaled = round((double(log_ratio(finite)) - vmin) ./ (vmax - vmin) .* 65534.0);
    scaled = min(max(scaled, 0), 65534);
    code(finite) = uint16(scaled);
end
end

function [code, vmin, vmax] = encode_log_value(values, mask)
valid = isfinite(values) & values > 0 & mask;
log_value = NaN(size(values), 'single');
log_value(valid) = log10(values(valid));
finite = isfinite(log_value);
if ~any(finite, 'all')
    error('No finite positive values are available for selected mask');
end
vmin = double(min(log_value(finite), [], 'all'));
vmax = double(max(log_value(finite), [], 'all'));
code = uint16(65535 .* ones(size(values), 'uint16'));
if abs(vmax - vmin) <= eps(max(abs([vmin, vmax, 1])))
    code(finite) = uint16(32767);
else
    scaled = round((double(log_value(finite)) - vmin) ./ (vmax - vmin) .* 65534.0);
    scaled = min(max(scaled, 0), 65534);
    code(finite) = uint16(scaled);
end
end

function [code, vmin, vmax] = encode_display(model_vv)
finite = isfinite(model_vv) & model_vv > 0;
log_v = NaN(size(model_vv), 'single');
log_v(finite) = log10(model_vv(finite));
lims = prctile(double(log_v(finite)), [2, 98]);
vmin = lims(1);
vmax = lims(2);
code = uint8(255 .* ones(size(model_vv), 'uint8'));
scaled = round((double(log_v(finite)) - vmin) ./ (vmax - vmin) .* 254.0);
scaled = min(max(scaled, 0), 254);
code(finite) = uint8(scaled);
end

function [vv_key, hh_key, label] = choose_model_fields_struct(model, model_kind)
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

function [vv_key, hh_key, label] = choose_model_fields_dir(npz_dir, model_kind)
model_kind = lower(char(model_kind));
if strcmp(model_kind, 'auto')
    if npz_dir_has_key(npz_dir, 'vv_sigma0_transient')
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
if ~npz_dir_has_key(npz_dir, vv_key) || ~npz_dir_has_key(npz_dir, hh_key)
    error('Requested model fields are not present in extracted NPZ directory');
end
end

function tmp = extract_npz_once(npz_path)
tmp = tempname;
mkdir(tmp);
unzip(char(npz_path), tmp);
end

function tf = npz_dir_has_key(npz_dir, key)
tf = exist(fullfile(npz_dir, [char(key), '.npy']), 'file') == 2;
end

function arr = read_npz_dir_array(npz_dir, key)
npy = fullfile(npz_dir, [char(key), '.npy']);
if exist(npy, 'file') ~= 2
    error('Key %s not found in extracted NPZ directory', key);
end
arr = read_npy(npy);
end

function arr = read_npy(path)
fid = fopen(path, 'r', 'ieee-le');
if fid < 0
    error('Could not open NPY file: %s', path);
end
cleanup = onCleanup(@() fclose(fid));
magic = fread(fid, 6, '*uint8').';
if ~isequal(magic, uint8([147, double('NUMPY')]))
    error('Not an NPY file: %s', path);
end
major = fread(fid, 1, 'uint8');
fread(fid, 1, 'uint8');
if major == 1
    header_len = fread(fid, 1, 'uint16');
else
    header_len = fread(fid, 1, 'uint32');
end
header = char(fread(fid, header_len, '*char').');
descr = regexp(header, '''descr'':\s*''([^'']+)''', 'tokens', 'once');
fortran = regexp(header, '''fortran_order'':\s*(True|False)', 'tokens', 'once');
shape_text = regexp(header, '''shape'':\s*\(([^\)]*)\)', 'tokens', 'once');
if isempty(descr) || isempty(fortran) || isempty(shape_text)
    error('Unsupported NPY header: %s', header);
end
if strcmp(fortran{1}, 'True')
    error('Fortran-order NPY arrays are not supported: %s', path);
end
shape_parts = regexp(strtrim(shape_text{1}), ',', 'split');
shape = [];
for i = 1:numel(shape_parts)
    token = strtrim(shape_parts{i});
    if ~isempty(token)
        shape(end + 1) = str2double(token); %#ok<AGROW>
    end
end
if isempty(shape)
    shape = 1;
end
count = prod(shape);
switch descr{1}
    case {'<f8', '|f8'}
        raw = fread(fid, count, 'double=>double');
    case {'<f4', '|f4'}
        raw = fread(fid, count, 'single=>single');
    case '<i8'
        raw = fread(fid, count, 'int64=>int64');
    case '<i4'
        raw = fread(fid, count, 'int32=>int32');
    case '<u2'
        raw = fread(fid, count, 'uint16=>uint16');
    case '|u1'
        raw = fread(fid, count, 'uint8=>uint8');
    case '|b1'
        raw = logical(fread(fid, count, 'uint8=>uint8'));
    otherwise
        error('Unsupported NPY dtype %s in %s', descr{1}, path);
end
arr = reshape_c_order(raw, shape);
end

function arr = reshape_c_order(raw, shape)
if numel(shape) == 1
    arr = reshape(raw, shape(1), 1);
elseif numel(shape) == 2
    arr = reshape(raw, shape(2), shape(1)).';
else
    arr = reshape(raw, fliplr(shape));
    arr = permute(arr, numel(shape):-1:1);
end
if isscalar(arr)
    arr = arr(1);
end
end

function bytes = packbits_rowmajor(mask)
flat = uint8(reshape(mask.', 1, []));
nbytes = ceil(numel(flat) / 8);
bytes = zeros(1, nbytes, 'uint8');
for i = 1:numel(flat)
    if flat(i)
        byte_idx = floor((i - 1) / 8) + 1;
        bit_idx = 7 - mod(i - 1, 8);
        bytes(byte_idx) = bitor(bytes(byte_idx), bitshift(uint8(1), bit_idx));
    end
end
end

function s = b64_uint8_rowmajor(a)
bytes = uint8(reshape(a.', [], 1));
s = matlab.net.base64encode(bytes);
end

function s = b64_uint16_rowmajor(a)
vals = uint16(reshape(a.', [], 1));
bytes = typecast(vals, 'uint8');
s = matlab.net.base64encode(bytes);
end

function expr = b64_js_expr(text)
text = char(text);
chunk_size = 12000;
parts = {};
for start_idx = 1:chunk_size:numel(text)
    stop_idx = min(numel(text), start_idx + chunk_size - 1);
    parts{end + 1} = ['"', text(start_idx:stop_idx), '"']; %#ok<AGROW>
end
expr = strjoin(parts, [' +', newline]);
end

function text = html_escape(text)
text = char(text);
text = strrep(text, '&', '&amp;');
text = strrep(text, '<', '&lt;');
text = strrep(text, '>', '&gt;');
end

function html = build_html(title_text, block, w, h, lon, lat, vv_min, vv_max, hh_min, hh_max, ...
    vv_obs_min, vv_obs_max, vv_model_min, vv_model_max, ...
    hh_obs_min, hh_obs_max, hh_model_min, hh_model_max, ...
    display_min, display_max, vv_n, hh_n, vv_b64, hh_b64, ...
    vv_obs_b64, vv_model_b64, hh_obs_b64, hh_model_b64, display_b64, mask_b64, obs_box)
lines = [
"<div id=""bias-selector-root"" lang=""en"">"
"<style>"
"#bias-selector-root{font-family:ui-sans-serif,-apple-system,BlinkMacSystemFont,""Segoe UI"",sans-serif;color:#172026;background:#f6f8fa;border:1px solid #d8dee4;border-radius:8px;padding:14px;max-width:1120px;}"
"#bias-selector-root .layout{display:grid;grid-template-columns:minmax(320px,1fr) 300px;gap:14px;align-items:start;}"
"#bias-selector-root canvas{width:100%;aspect-ratio:@@W@@/@@H@@;display:block;background:#101820;border:1px solid #9aa4ad;border-radius:6px;touch-action:none;}"
"#bias-selector-root h3{margin:0 0 10px;font-size:17px;}"
"#bias-selector-root .panel{background:#fff;border:1px solid #d8dee4;border-radius:8px;padding:12px;}"
"#bias-selector-root .hint{color:#57606a;font-size:13px;line-height:1.45;margin:8px 0 0;}"
"#bias-selector-root dl{display:grid;grid-template-columns:110px 1fr;gap:7px 10px;margin:10px 0 0;font-size:13px;}"
"#bias-selector-root dt{color:#57606a;}#bias-selector-root dd{margin:0;font-variant-numeric:tabular-nums;}"
"#bias-selector-root button{border:1px solid #8c959f;background:#f6f8fa;border-radius:6px;padding:7px 10px;cursor:pointer;}"
"#bias-selector-root textarea{box-sizing:border-box;width:100%;height:76px;margin-top:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;}"
"@media(max-width:760px){#bias-selector-root .layout{grid-template-columns:1fr;}}"
"</style>"
"<h3>@@TITLE@@</h3>"
"<div class=""layout""><div>"
"<canvas id=""bias-map"" width=""@@W@@"" height=""@@H@@"" aria-label=""Modeled VV NRCS map""></canvas>"
"<p class=""hint"">Correction factor: median of observed-to-modeled ratios in the selected region (@@BLOCK@@ x @@BLOCK@@ pixel averages).</p>"
"</div><div class=""panel"">"
"<button id=""clear-selection"" type=""button"">Clear selection</button>"
"<dl id=""stats""></dl><textarea id=""copy-text"" readonly></textarea>"
"<p class=""hint"">Background: modeled VV (@@BLOCK@@ x @@BLOCK@@ pixel averages). White outline: observation coverage.</p>"
"</div></div>"
"<script>"
"(()=>{"
"const W=@@W@@,H=@@H@@,lon0=@@LON0@@,lon1=@@LON1@@,lat0=@@LAT0@@,lat1=@@LAT1@@;"
"const obsBox={i0:@@BOXI0@@,i1:@@BOXI1@@,j0:@@BOXJ0@@,j1:@@BOXJ1@@};"
"const vvMin=@@VVMIN@@,vvMax=@@VVMAX@@,hhMin=@@HHMIN@@,hhMax=@@HHMAX@@;"
"const vvObsMin=@@VVOBSMIN@@,vvObsMax=@@VVOBSMAX@@,vvModelMin=@@VVMODELMIN@@,vvModelMax=@@VVMODELMAX@@;"
"const hhObsMin=@@HHOBSMIN@@,hhObsMax=@@HHOBSMAX@@,hhModelMin=@@HHMODELMIN@@,hhModelMax=@@HHMODELMAX@@;"
"const displayMin=@@DMIN@@,displayMax=@@DMAX@@,initialCounts={vv:@@VVN@@,hh:@@HHN@@};"
"const b64={vv:@@VVB64JS@@,hh:@@HHB64JS@@,vvObs:@@VVOBSB64JS@@,vvModel:@@VVMODELB64JS@@,hhObs:@@HHOBSB64JS@@,hhModel:@@HHMODELB64JS@@,display:@@DISPLAYB64JS@@,mask:@@MASKB64JS@@};"
"function decodeBytes(s){const bin=atob(s);const out=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)out[i]=bin.charCodeAt(i);return out;}"
"const display=decodeBytes(b64.display),maskPacked=decodeBytes(b64.mask);const lazyArrays={};function valueArray(name){if(!lazyArrays[name])lazyArrays[name]=new Uint16Array(decodeBytes(b64[name]).buffer);return lazyArrays[name];}"
"function maskAt(idx){return ((maskPacked[idx>>3]>>(7-(idx&7)))&1)===1;}"
"function palette(t){t=Math.max(0,Math.min(1,t));const stops=[[27,45,72],[39,104,116],[70,150,107],[160,184,92],[238,205,89],[251,245,183]];const x=t*(stops.length-1),i=Math.min(stops.length-2,Math.floor(x)),f=x-i,a=stops[i],b=stops[i+1];return [Math.round(a[0]+(b[0]-a[0])*f),Math.round(a[1]+(b[1]-a[1])*f),Math.round(a[2]+(b[2]-a[2])*f)];}"
"function decodeFactor(code,vmin,vmax){if(code===65535)return NaN;if(vmin===vmax)return Math.pow(10,vmin);return Math.pow(10,vmin+code/65534*(vmax-vmin));}"
"function median(values){if(!values.length)return NaN;values.sort((a,b)=>a-b);const mid=Math.floor(values.length/2);return values.length%2?values[mid]:0.5*(values[mid-1]+values[mid]);}"
"function fmt(x,digits=5){return Number.isFinite(x)?x.toPrecision(digits):""NaN"";}function dB(x){return Number.isFinite(x)&&x>0?10*Math.log10(x):NaN;}"
"function gridLon(j){return lon0+(lon1-lon0)*j/(W-1);}function gridLat(i){return lat0+(lat1-lat0)*i/(H-1);}"
"const canvas=document.getElementById(""bias-map""),ctx=canvas.getContext(""2d""),stats=document.getElementById(""stats""),copyText=document.getElementById(""copy-text"");let selection=null,dragging=false,anchor=null;"
"const base=document.createElement(""canvas"");base.width=W;base.height=H;const bctx=base.getContext(""2d""),image=bctx.createImageData(W,H);"
"for(let idx=0;idx<W*H;idx++){const p=idx*4;if(display[idx]===255){image.data[p]=248;image.data[p+1]=249;image.data[p+2]=250;image.data[p+3]=255;}else{const rgb=palette(display[idx]/254);image.data[p]=rgb[0];image.data[p+1]=rgb[1];image.data[p+2]=rgb[2];image.data[p+3]=255;}}"
"bctx.putImageData(image,0,0);bctx.save();bctx.fillStyle=""rgba(255,255,255,0.96)"";for(let i=1;i<H-1;i++){for(let j=1;j<W-1;j++){const idx=i*W+j;if(!maskAt(idx))continue;if(!maskAt(idx-1)||!maskAt(idx+1)||!maskAt(idx-W)||!maskAt(idx+W)){for(const off of [0,1,-1,W,-W]){const pidx=idx+off;if(pidx>=0&&pidx<W*H)bctx.fillRect(pidx%W,Math.floor(pidx/W),1,1);}}}}if(obsBox.i0>=0){bctx.strokeStyle=""rgba(0,0,0,0.9)"";bctx.lineWidth=3;bctx.strokeRect(obsBox.j0+0.5,obsBox.i0+0.5,obsBox.j1-obsBox.j0,obsBox.i1-obsBox.i0);bctx.strokeStyle=""rgba(255,255,255,1)"";bctx.lineWidth=1;bctx.strokeRect(obsBox.j0+0.5,obsBox.i0+0.5,obsBox.j1-obsBox.j0,obsBox.i1-obsBox.i0);}bctx.restore();"
"function draw(){ctx.clearRect(0,0,W,H);ctx.drawImage(base,0,0);if(selection){const x=Math.min(selection.x0,selection.x1),y=Math.min(selection.y0,selection.y1),ww=Math.abs(selection.x1-selection.x0),hh=Math.abs(selection.y1-selection.y0);ctx.save();ctx.fillStyle=""rgba(255,255,255,0.13)"";ctx.strokeStyle=""rgba(0,0,0,0.85)"";ctx.lineWidth=3;ctx.fillRect(x,y,ww,hh);ctx.strokeRect(x+0.5,y+0.5,ww,hh);ctx.strokeStyle=""rgba(255,255,255,0.98)"";ctx.lineWidth=1;ctx.strokeRect(x+0.5,y+0.5,ww,hh);ctx.restore();}}"
"function canvasPoint(ev){const r=canvas.getBoundingClientRect();return {x:Math.max(0,Math.min(W-1,(ev.clientX-r.left)/r.width*W)),y:Math.max(0,Math.min(H-1,(ev.clientY-r.top)/r.height*H))};}"
"function summarize(sel){if(!sel){stats.innerHTML=`<dt>Selection</dt><dd>None</dd><dt>Total valid cells</dt><dd>VV ${initialCounts.vv.toLocaleString()} / HH ${initialCounts.hh.toLocaleString()}</dd><dt>Display range</dt><dd>log10(VV) ${displayMin.toFixed(3)} ... ${displayMax.toFixed(3)}</dd>`;copyText.value="""";return;}let j0=Math.floor(Math.min(sel.x0,sel.x1)),j1=Math.ceil(Math.max(sel.x0,sel.x1)),i0=Math.floor(Math.min(sel.y0,sel.y1)),i1=Math.ceil(Math.max(sel.y0,sel.y1));j0=Math.max(0,Math.min(W-1,j0));j1=Math.max(0,Math.min(W-1,j1));i0=Math.max(0,Math.min(H-1,i0));i1=Math.max(0,Math.min(H-1,i1));const vv=[],hh=[],vvObsVals=[],vvModelVals=[],hhObsVals=[],hhModelVals=[],vvRatio=valueArray(""vv""),hhRatio=valueArray(""hh""),vvObs=valueArray(""vvObs""),vvModel=valueArray(""vvModel""),hhObs=valueArray(""hhObs""),hhModel=valueArray(""hhModel"");for(let i=i0;i<=i1;i++){for(let j=j0;j<=j1;j++){const idx=i*W+j,fv=decodeFactor(vvRatio[idx],vvMin,vvMax),fh=decodeFactor(hhRatio[idx],hhMin,hhMax);if(Number.isFinite(fv))vv.push(fv);if(Number.isFinite(fh))hh.push(fh);const ovv=decodeFactor(vvObs[idx],vvObsMin,vvObsMax),mvv=decodeFactor(vvModel[idx],vvModelMin,vvModelMax),ohh=decodeFactor(hhObs[idx],hhObsMin,hhObsMax),mhh=decodeFactor(hhModel[idx],hhModelMin,hhModelMax);if(Number.isFinite(ovv))vvObsVals.push(ovv);if(Number.isFinite(mvv))vvModelVals.push(mvv);if(Number.isFinite(ohh))hhObsVals.push(ohh);if(Number.isFinite(mhh))hhModelVals.push(mhh);}}const vvMed=median(vv),hhMed=median(hh),vvObsMed=median(vvObsVals),vvModelMed=median(vvModelVals),hhObsMed=median(hhObsVals),hhModelMed=median(hhModelVals),vvUniform=vvModelMed*vvMed,hhUniform=hhModelMed*hhMed,latA=gridLat(i0),latB=gridLat(i1),lonA=gridLon(j0),lonB=gridLon(j1),latMin=Math.min(latA,latB),latMax=Math.max(latA,latB),lonMin=Math.min(lonA,lonB),lonMax=Math.max(lonA,lonB);stats.innerHTML=`<dt>Grid bounds</dt><dd>row ${i0}-${i1}, col ${j0}-${j1}</dd><dt>Latitude range</dt><dd>${latMin.toFixed(6)} ... ${latMax.toFixed(6)}</dd><dt>Longitude range</dt><dd>${lonMin.toFixed(6)} ... ${lonMax.toFixed(6)}</dd><dt>Valid cells</dt><dd>VV ${vv.length.toLocaleString()} / HH ${hh.length.toLocaleString()}</dd><dt>VV factor</dt><dd>${fmt(vvMed)} (${fmt(dB(vvMed),4)} dB)</dd><dt>HH factor</dt><dd>${fmt(hhMed)} (${fmt(dB(hhMed),4)} dB)</dd><dt>VV uniform value</dt><dd>${fmt(vvUniform)}</dd><dt>HH uniform value</dt><dd>${fmt(hhUniform)}</dd>`;copyText.value=`lat_min=${latMin.toFixed(8)} lat_max=${latMax.toFixed(8)} lon_min=${lonMin.toFixed(8)} lon_max=${lonMax.toFixed(8)}\n# 1) spatially varying multiplicative correction: model_corrected = model * factor\nvv_factor=${fmt(vvMed,8)} vv_offset_db=${fmt(dB(vvMed),8)}\nhh_factor=${fmt(hhMed,8)} hh_offset_db=${fmt(dB(hhMed),8)}\n# 2) spatially uniform corrected model: model_uniform = median(model) * factor\nvv_model_median=${fmt(vvModelMed,8)} vv_observed_median=${fmt(vvObsMed,8)} vv_uniform_sigma0=${fmt(vvUniform,8)}\nhh_model_median=${fmt(hhModelMed,8)} hh_observed_median=${fmt(hhObsMed,8)} hh_uniform_sigma0=${fmt(hhUniform,8)}\nvv_count=${vv.length} hh_count=${hh.length}`;}"
"canvas.addEventListener(""pointerdown"",ev=>{canvas.setPointerCapture(ev.pointerId);const p=canvasPoint(ev);dragging=true;anchor=p;selection={x0:p.x,y0:p.y,x1:p.x,y1:p.y};summarize(selection);draw();});"
"canvas.addEventListener(""pointermove"",ev=>{if(!dragging)return;const p=canvasPoint(ev);selection={x0:anchor.x,y0:anchor.y,x1:p.x,y1:p.y};summarize(selection);draw();});"
"canvas.addEventListener(""pointerup"",ev=>{dragging=false;const p=canvasPoint(ev);selection={x0:anchor.x,y0:anchor.y,x1:p.x,y1:p.y};summarize(selection);draw();});"
"document.getElementById(""clear-selection"").addEventListener(""click"",()=>{selection=null;summarize(null);draw();});summarize(null);draw();"
"})();"
"</script>"
"</div>"
];
html = char(strjoin(lines, newline));
repl = {
    '@@W@@', sprintf('%d', w);
    '@@H@@', sprintf('%d', h);
    '@@TITLE@@', html_escape(title_text);
    '@@BLOCK@@', sprintf('%d', block);
    '@@LON0@@', sprintf('%.15g', lon(1));
    '@@LON1@@', sprintf('%.15g', lon(end));
    '@@LAT0@@', sprintf('%.15g', lat(1));
    '@@LAT1@@', sprintf('%.15g', lat(end));
    '@@BOXI0@@', sprintf('%d', obs_box(1));
    '@@BOXI1@@', sprintf('%d', obs_box(2));
    '@@BOXJ0@@', sprintf('%d', obs_box(3));
    '@@BOXJ1@@', sprintf('%d', obs_box(4));
    '@@VVMIN@@', sprintf('%.12g', vv_min);
    '@@VVMAX@@', sprintf('%.12g', vv_max);
    '@@HHMIN@@', sprintf('%.12g', hh_min);
    '@@HHMAX@@', sprintf('%.12g', hh_max);
    '@@VVOBSMIN@@', sprintf('%.12g', vv_obs_min);
    '@@VVOBSMAX@@', sprintf('%.12g', vv_obs_max);
    '@@VVMODELMIN@@', sprintf('%.12g', vv_model_min);
    '@@VVMODELMAX@@', sprintf('%.12g', vv_model_max);
    '@@HHOBSMIN@@', sprintf('%.12g', hh_obs_min);
    '@@HHOBSMAX@@', sprintf('%.12g', hh_obs_max);
    '@@HHMODELMIN@@', sprintf('%.12g', hh_model_min);
    '@@HHMODELMAX@@', sprintf('%.12g', hh_model_max);
    '@@DMIN@@', sprintf('%.12g', display_min);
    '@@DMAX@@', sprintf('%.12g', display_max);
    '@@VVN@@', sprintf('%d', vv_n);
    '@@HHN@@', sprintf('%d', hh_n);
    '@@VVB64JS@@', b64_js_expr(vv_b64);
    '@@HHB64JS@@', b64_js_expr(hh_b64);
    '@@VVOBSB64JS@@', b64_js_expr(vv_obs_b64);
    '@@VVMODELB64JS@@', b64_js_expr(vv_model_b64);
    '@@HHOBSB64JS@@', b64_js_expr(hh_obs_b64);
    '@@HHMODELB64JS@@', b64_js_expr(hh_model_b64);
    '@@DISPLAYB64JS@@', b64_js_expr(display_b64);
    '@@MASKB64JS@@', b64_js_expr(mask_b64)
};
for i = 1:size(repl, 1)
    html = strrep(html, repl{i, 1}, repl{i, 2});
end
end
