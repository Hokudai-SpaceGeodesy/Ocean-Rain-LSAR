function [result, matPath] = run_GMF_MSM(uFile, vFile, incidenceFile, options)
%RUN_GMF_MSM Use MSM NetCDF winds and a SAR incidence raster to calculate NRCS.
%   run_GMF_MSM(uFile, vFile, incidenceFile, SarGrid=true)
%   The defaults describe case 25071015 (Wakayama). The incidence raster is
%   headerless big-endian float32 in row-major order, starting at the NW pixel.
%   The SAR option outputs linear NRCS and dB. Polarization can be "hh",
%   "vv", or "both" (default).
arguments
    uFile (1,1) string
    vFile (1,1) string
    incidenceFile (1,1) string
    options.SarGrid (1,1) logical = false
    options.Polarization (1,1) string {mustBeMember(options.Polarization, ["hh","vv","both"])} = "both"
    options.RadarAzimuth (1,1) double {mustBeFinite} = 255.8
    options.TimeIndex (1,1) double {mustBeInteger,mustBePositive} = 1
    options.UVariable (1,1) string = "UGRD_10maboveground"
    options.VVariable (1,1) string = "VGRD_10maboveground"
    options.SarHeight (1,1) double {mustBeInteger,mustBePositive} = 3423
    options.SarWidth (1,1) double {mustBeInteger,mustBePositive} = 3353
    options.NwLat (1,1) double {mustBeFinite} = 33.65
    options.NwLon (1,1) double {mustBeFinite} = 135.1
    options.DLat (1,1) double {mustBeFinite,mustBePositive} = 0.000278
    options.DLon (1,1) double {mustBeFinite,mustBePositive} = 0.000278
    options.GeoTiffPrefix (1,1) string = ""
    options.OutputDir (1,1) string = "output_gmf_matlab"
    options.Plots (1,1) logical = true
end

assert(options.SarGrid || options.Polarization == "both", ...
    'Polarization requires SarGrid=true.');
assert(options.SarGrid || options.GeoTiffPrefix == "", ...
    'GeoTiffPrefix requires SarGrid=true.');
[U, lat, lon, uTime] = readWind(uFile, options.UVariable, options.TimeIndex);
[V, vLat, vLon, vTime] = readWind(vFile, options.VVariable, options.TimeIndex);
assert(isequal(lat, vLat) && isequal(lon, vLon), ...
    'The U and V NetCDF coordinates must match.');
assert(isequal(uTime, vTime), 'The selected U and V NetCDF times must match.');

sarShape = [options.SarHeight options.SarWidth];
sarLat = options.NwLat - (0:options.SarHeight-1)' * options.DLat;
sarLon = options.NwLon + (0:options.SarWidth-1)' * options.DLon;
[raster, incidenceSource] = readRawIncidence(incidenceFile, sarShape);
incidenceMode = 'SAR raw big-endian float32';
radar = options.RadarAzimuth;
wakayama = isequal(sarShape, [3423 3353]) && ...
    all(abs(sarLat - (33.65 - (0:3422)' * 0.000278)) <= 1e-7) && ...
    all(abs(sarLon - (135.1 + (0:3352)' * 0.000278)) <= 1e-7);

% Use native MSM cells around the SAR footprint, with the same two-cell
% margin as the previous wind subset.
ilat = overlappingCells(lat, sarLat);
ilon = overlappingCells(lon, sarLon);
lat = lat(ilat);
lon = lon(ilon);
U = U(ilat, ilon);
V = V(ilat, ilon);
shape = size(U);
speed = hypot(U, V);
windTo = mod(atan2d(U, V), 360);
[row, insideRow] = nearestAxis(lat, sarLat);
[col, insideCol] = nearestAxis(lon, sarLon);
[theta, counts] = aggregateIncidence(raster, row, col, insideRow, insideCol, shape);
windFrom = mod(windTo + 180, 360);
phi = mod(windFrom - radar, 360);
domain = gmfDomain(speed, theta, phi);
hh = nan(shape);
A0 = nan(shape);
A1 = nan(shape);
A2 = nan(shape);
[hh(domain), ~, A0(domain), A1(domain), A2(domain)] = ...
    isoguchi_shimada_2009(speed(domain), theta(domain), phi(domain));
sourceValid = isfinite(hh);
extent = [min(sarLon) max(sarLon) min(sarLat) max(sarLat)];

result = struct('radar_azimuth_deg', radar, 'wind_u_file', char(uFile), ...
    'wind_v_file', char(vFile), 'wind_time_index', options.TimeIndex, ...
    'incidence_source', incidenceSource);
if ~isempty(uTime)
    result.wind_time = uTime.value;
    result.wind_time_units = uTime.units;
end
if options.SarGrid
    epsilon = 70 - 40i;
    result.lat = sarLat;
    result.lon = sarLon;
    result.source_lat = lat;
    result.source_lon = lon;
    result.source_speed = speed;
    result.source_count_msm = counts;
    result.source_incidence_deg = theta;
    result.source_valid_mask = sourceValid;
    wantVV = options.Polarization ~= "hh";
    wantHH = options.Polarization ~= "vv";
    [hhSAR, vvSAR, result.incidence_deg_map] = ...
        sarFields(raster, speed, phi, row, col, insideRow, insideCol, epsilon, wantVV);
    result.valid_mask = isfinite(hhSAR) & hhSAR > 0;
    if wantHH
        result.source_hh_sigma0 = hh;
        result.hh_sigma0 = hhSAR;
        result.hh_sigma0_db = 10 .* log10(hhSAR);
    end
    if wantVV
        vv = nan(shape);
        vv(sourceValid) = hh(sourceValid) .* polarizationRatio(theta(sourceValid), epsilon);
        result.source_vv_sigma0 = vv;
        result.vv_sigma0 = vvSAR;
        result.vv_sigma0_db = 10 .* log10(vvSAR);
        result.valid_mask = result.valid_mask & isfinite(vvSAR) & vvSAR > 0;
    end
    assert(any(result.valid_mask, 'all'), 'No valid NRCS pixels on the SAR grid.');
    near = double(min(result.incidence_deg_map, [], 'all', 'omitnan'));
    far = double(max(result.incidence_deg_map, [], 'all', 'omitnan'));
    result.incidence_deg = (near + far) / 2;
    result.incidence_bins_deg = near;
    result.incidence_mode = 'constant';
    if far > near
        result.incidence_bins_deg = linspace(near, far, 5);
        result.incidence_mode = 'sar-pixel';
    end
    result.incidence_source_mode = incidenceMode;
    result.wind_input = 'gmf_msm';
    result.nrcs_model = 'isoguchi_shimada_2009_hh_bragg_vv';
    result.bragg_relative_permittivity = epsilon;
else
    result.lat = lat;
    result.lon = lon;
    result.speed = speed;
    result.U = U;
    result.V = V;
    result.wind_dir_to = windTo;
    result.wind_dir_from = windFrom;
    result.incidence_deg_map = theta;
    result.incidence_mode = incidenceMode;
    result.count_msm = counts;
    result.phi = phi;
    result.hh_sigma0 = hh;
    result.hh_sigma0_db = 10 .* log10(hh);
    result.A0_map = A0;
    result.A1_map = A1;
    result.A2_map = A2;
    result.valid_mask = sourceValid;
    result.gmf_domain_mask = domain;
    result.sar_extent_deg = extent;
end

outDir = options.OutputDir;
if ~isfolder(outDir), mkdir(outDir); end
if options.SarGrid
    polarizationName = upper(options.Polarization);
    if options.Polarization == "both", polarizationName = "HH_VV"; end
    matPath = fullfile(outDir, "GMF_" + polarizationName + "_SAR.mat");
else
    matPath = fullfile(outDir, "GMF_HH_results.mat");
end
if options.GeoTiffPrefix ~= ""
    keys = {'hh_sigma0', 'hh_sigma0_db', 'vv_sigma0', 'vv_sigma0_db'};
    fields = struct();
    for i = 1:numel(keys)
        key = keys{i};
        if isfield(result, key), fields.(key) = result.(key); end
    end
    result.geotiffs = write_nrcs_geotiffs(options.GeoTiffPrefix, result.lat, result.lon, fields);
end
stagedMat = string(tempname(outDir)) + ".mat";
cleanup = onCleanup(@() deleteIfExists(stagedMat)); %#ok<NASGU>
save(stagedMat, '-struct', 'result', '-v7');
[ok, message] = movefile(stagedMat, matPath, 'f');
if ~ok, error('%s', message); end
if ~options.SarGrid
    [lonGrid, latGrid] = meshgrid(lon, lat);
    tab = table(lonGrid(:), latGrid(:), speed(:), windFrom(:), theta(:), ...
        phi(:), result.hh_sigma0_db(:), counts(:), uint8(sourceValid(:)), ...
        'VariableNames', {'Longitude','Latitude','WindSpeed','WindDirectionFrom', ...
        'IncidenceAngle','RelativeWindDirection','HH_NRCS_dB','IncidencePixelCount','Valid'});
    writetable(tab, fullfile(outDir, 'GMF_HH_results.csv'));
    if options.Plots, saveMsmPlots(result, outDir, wakayama); end
end
fprintf('Incidence: %s (%s)\nValid NRCS pixels: %d\nOutput: %s\n', ...
    incidenceSource, incidenceMode, nnz(result.valid_mask), matPath);
end

function [wind, lat, lon, time] = readWind(path, variable, timeIndex)
lat = coordinateAxis(ncread(path, 'latitude'), 'latitude');
lon = coordinateAxis(ncread(path, 'longitude'), 'longitude');
info = ncinfo(path, variable);
names = string({info.Dimensions.Name});
latDim = find(names == "latitude");
lonDim = find(names == "longitude");
timeDim = find(names == "time");
assert(isscalar(latDim) && isscalar(lonDim) && ...
    numel(names) == 2 + numel(timeDim) && numel(timeDim) <= 1, ...
    'Wind variable %s must have latitude, longitude, and optional time dimensions.', variable);

start = ones(size(names));
count = [info.Dimensions.Length];
time = [];
if isempty(timeDim)
    assert(timeIndex == 1, 'TimeIndex must be 1 for a 2-D wind variable.');
else
    assert(timeIndex <= count(timeDim), 'TimeIndex exceeds the NetCDF time dimension.');
    start(timeDim) = timeIndex;
    count(timeDim) = 1;
    fileInfo = ncinfo(path);
    if any(strcmp({fileInfo.Variables.Name}, 'time'))
        timeInfo = ncinfo(path, 'time');
        units = "";
        if any(strcmp({timeInfo.Attributes.Name}, 'units'))
            units = string(ncreadatt(path, 'time', 'units'));
        end
        time = struct('value', double(ncread(path, 'time', timeIndex, 1)), ...
            'units', char(units));
    end
end
raw = double(ncread(path, variable, start, count));
wind = reshape(permute(raw, [latDim lonDim timeDim]), numel(lat), numel(lon));
end

function indices = overlappingCells(axis, sarAxis)
limits = [min(sarAxis), max(sarAxis)];
assert(limits(1) <= max(axis) && limits(2) >= min(axis), ...
    'The SAR footprint must overlap the MSM coordinates.');
inside = find(axis >= limits(1) & axis <= limits(2));
if isempty(inside)
    [~, inside] = min(abs(axis - mean(limits)));
end
indices = max(1, inside(1)-2):min(numel(axis), inside(end)+2);
end

function deleteIfExists(path)
if isfile(path), delete(path); end
end

function axis = coordinateAxis(axis, name)
assert(isvector(axis) && all(isfinite(axis), 'all'), ...
    '%s must be a finite coordinate vector.', name);
axis = double(axis(:));
assert(all(diff(axis) > 0) || all(diff(axis) < 0), '%s must be monotonic.', name);
end

function [idx, inside] = nearestAxis(axis, query)
[~, idx] = min(abs(query - axis.'), [], 2);
half = Inf;
if numel(axis) > 1, half = median(abs(diff(axis))) / 2; end
inside = query >= min(axis)-half & query <= max(axis)+half;
end

function [raster, path] = readRawIncidence(path, shape)
[ok, info] = fileattrib(path);
if ~ok, error('Incidence raster not found: %s', path); end
path = info.Name;
fid = fopen(path, 'r', 'ieee-be');
if fid < 0, error('Could not open incidence raster: %s', path); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
[raw, count] = fread(fid, fliplr(shape), '*single');
assert(count == prod(shape) && isempty(fread(fid, 1, '*uint8')), ...
    'Incidence raster must contain exactly %d bytes.', 4*prod(shape));
raster = raw.';
end

function [meanAngle, counts] = aggregateIncidence(raster, row, col, insideRow, insideCol, shape)
totals = zeros(prod(shape), 1);
counts = zeros(prod(shape), 1);
for start = 1:256:numel(row)
    rows = start:min(start+255, numel(row));
    angle = raster(rows, :);
    use = insideRow(rows) & insideCol.' & isfinite(angle) & angle > 0 & angle < 90;
    index = row(rows) + (col.'-1) * shape(1);
    index = index(use);
    totals = totals + accumarray(index, double(angle(use)), size(totals));
    counts = counts + accumarray(index, ones(nnz(use),1), size(counts));
end
meanAngle = reshape(totals ./ counts, shape);
counts = reshape(int64(counts), shape);
end

function valid = gmfDomain(speed, theta, phi)
valid = speed > 0 & speed < 20 & theta > 17 & theta < 43 & isfinite(phi);
end

function [hh, vv, incidence] = sarFields(raster, wind, direction, row, col, insideRow, insideCol, epsilon, wantVV)
hh = nan(size(raster), 'single');
vv = [];
if wantVV, vv = hh; end
incidence = hh;
for start = 1:128:numel(row)
    rows = start:min(start+127, numel(row));
    speed = wind(row(rows), col);
    phi = direction(row(rows), col);
    theta = raster(rows, :);
    use = insideRow(rows) & insideCol.' & gmfDomain(speed, theta, phi);
    angle = double(theta(use));
    h = isoguchi_shimada_2009(speed(use), angle, phi(use));
    hhBlock = nan(size(theta), 'single');
    angleBlock = hhBlock;
    hhBlock(use) = h;
    angleBlock(use) = angle;
    hh(rows, :) = hhBlock;
    if wantVV
        vvBlock = nan(size(theta), 'single');
        vvBlock(use) = h .* polarizationRatio(angle, epsilon);
        vv(rows, :) = vvBlock;
    end
    incidence(rows, :) = angleBlock;
end
end

function ratio = polarizationRatio(angle, epsilon)
% Matches bragg_polarization_factor in python/src/bragg_nrcs.py.
s2 = sind(angle).^2;
c = cosd(angle);
root = sqrt(epsilon - s2);
gHH = (epsilon - 1) ./ (c + root).^2;
gVV = (epsilon - 1) .* (epsilon .* (1+s2) - s2) ./ (epsilon.*c + root).^2;
ratio = abs(gVV ./ gHH).^2;
end

function saveMsmPlots(result, outDir, wakayama)
keys = ["speed", "incidence_deg_map", "hh_sigma0_db"];
names = ["01_MSM_wind", "02_incidence_angle", "04_GMF_HH_NRCS"];
labels = ["Wind speed [m/s]", "Incidence angle [deg]", "HH NRCS [dB]"];
titles = ["MSM 10-m wind", "MSM-cell mean incidence angle", "Isoguchi & Shimada (2009) HH GMF"];
for k = 1:numel(keys)
    fig = figure('Visible', 'off', 'Color', 'w');
    cleanup = onCleanup(@() close(fig));
    ax = axes(fig);
    field = result.(keys(k));
    h = imagesc(ax, result.lon, result.lat, field);
    h.AlphaData = isfinite(field);
    hold(ax, 'on');
    if k == 1
        colormap(ax, jet);
        clim(ax, [0 15]);
        y = 1:2:numel(result.lat);
        x = 1:2:numel(result.lon);
        ws = result.speed(y,x);
        ws(ws == 0) = NaN;
        quiver(ax, result.lon(x), result.lat(y), result.U(y,x)./ws, result.V(y,x)./ws, 'k');
    else
        colormap(ax, turbo);
        if k == 3, clim(ax, [-25 10]); end
    end
    if wakayama
        plot(ax, [135.39 135.92 135.74 135.21 135.39], ...
            [32.80 32.92 33.52 33.41 32.80], 'r-', 'LineWidth', 1.5);
    end
    cb = colorbar(ax);
    cb.Label.String = labels(k);
    set(ax, 'YDir', 'normal');
    axis(ax, 'equal');
    axis(ax, result.sar_extent_deg);
    grid(ax, 'on');
    xlabel(ax, 'Longitude [deg]');
    ylabel(ax, 'Latitude [deg]');
    title(ax, titles(k));
    exportgraphics(ax, fullfile(outDir, names(k) + ".png"), 'Resolution', 200);
    clear cleanup
end
end
function [s0,s0dB,A0,A1,A2] = ...
    isoguchi_shimada_2009(U,theta,phi)

% Table II coefficients, Isoguchi & Shimada (2009), p.1935.

c = [ ...
 -24.6132
 -6.31709
  1.46319
  2.92734
 -0.894306
 -0.130262
 -0.317086
  0.0231062
  0.0618355
  0.0141954
  0.00217386
 -0.00432962
 -0.019147773
 -0.090174967
  0.047353601
  0.0071883901
  0.019573817
 -0.0055066932
  1.0295942
 -0.93111517
  0.32195023
 -0.35496953
  0.20427109
  0.0072836811
  0.026917075
 -0.011457193
 -0.0014194834
 -0.87121872
 -0.98821035
  0.94378859
  0.15922271
  0.0051449332
 -0.012543578];

U = double(U);
theta = double(theta);
phi = double(phi);

if any(U(:)<=0 | U(:)>=20) || ...
   any(theta(:)<=17 | theta(:)>=43)

    error('GMF range: 0 < U10 < 20 m/s, 17 < theta < 43 deg.');

end

% Incidence angle parameter
x = (theta-30)./15;

% Wind speed parameter
W = 10.*log10(U);

%% A0

a0 = c(1)+c(2).*x+c(3).*x.^2;

a1 = c(4)+c(5).*x+c(6).*x.^2;

a2 = c(7)+c(8).*x+c(9).*x.^2;

a3 = c(10)+c(11).*x+c(12).*x.^2;

A0 = 10.^(( ...
    a0+a1.*W+a2.*W.^2+a3.*W.^3)./10);

%% A1

A1 = c(13)+c(14).*x+c(15).*x.^2 + ...
    (c(16)+c(17).*x+c(18).*x.^2).*U;

%% A2

b0 = c(19)+c(20).*x+c(21).*x.^2;

b1 = c(22)+c(23).*x+c(24).*x.^2;

b2 = c(25)+c(26).*x+c(27).*x.^2;

b3 = c(28)+c(29).*x+c(30).*x.^2;

b4 = c(31)+c(32).*x+c(33).*x.^2;

A2 = (b0+b1.*U+b2.*U.^2)./ ...
     (1+exp(b3+b4.*U));

%% Directional GMF

directionalFactor = ...
    1+A1.*cosd(phi)+A2.*cosd(2.*phi);

s0 = A0.*directionalFactor;

s0(~isfinite(s0) | s0<=0) = NaN;

s0dB = 10.*log10(s0);

end
