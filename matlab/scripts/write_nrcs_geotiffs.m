function paths = write_nrcs_geotiffs(prefix, lat, lon, fields)
%WRITE_NRCS_GEOTIFFS Save pixel-centered SAR fields in WGS 84 (EPSG:4326).
% Requires MATLAB Mapping Toolbox. Missing samples are preserved as float NaN.
if isempty(which('geotiffwrite')) || ~license('test', 'map_toolbox')
    error('GeoTIFF output requires MATLAB Mapping Toolbox.');
end
lat = double(lat(:));
lon = double(lon(:));
dy = grid_step(lat);
dx = grid_step(lon);
shape = [numel(lat), numel(lon)];
ref = georefcells([min(lat)-dy/2, max(lat)+dy/2], ...
    [min(lon)-dx/2, max(lon)+dx/2], shape, 'ColumnsStartFrom', 'north');
folder = fileparts(prefix);
if strlength(folder) > 0 && ~isfolder(folder), mkdir(folder); end
names = fieldnames(fields);
paths = strings(numel(names), 1);
for i = 1:numel(names)
    name = names{i};
    values = single(fields.(name));
    assert(isequal(size(values), shape), 'GeoTIFF field %s must match the SAR grid.', name);
    if lat(1) < lat(end), values = flipud(values); end
    if lon(1) > lon(end), values = fliplr(values); end
    paths(i) = string(prefix) + "_" + name + ".tif";
    geotiffwrite(char(paths(i)), values, ref, 'CoordRefSysCode', 4326, ...
        'TiffTags', struct('Compression', Tiff.Compression.LZW));
end
end

function spacing = grid_step(axis)
delta = diff(axis);
assert(~isempty(delta) && all(isfinite(axis)) && delta(1) ~= 0 && ...
    all(abs(delta-delta(1)) <= 1e-10 + 1e-5*abs(delta(1))), ...
    'GeoTIFF requires regularly spaced latitude and longitude pixel centers.');
spacing = abs(delta(1));
end
