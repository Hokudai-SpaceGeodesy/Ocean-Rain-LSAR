# DATASET

This directory is used to put the observed MLI data, corresponding incidence angle data at each pixel of MLI, and JMA wind data in NetCDF format for the following steps. We do not put any data sets here because of the size- and copyright- problems except the Landsea Mask for for JMA GPV data.

For instance, we put the following data sets for Off-Aichi case: 170818_VV.mli.eqa, 170818_HH.mli.eqa, 170818_inc_deg, 17081815_u10.nc, 17081815_v10.nc. The MLI and incidence angle data are available at Figshare (Furuya and Ando, 2026).
The JMA MSM wind data originally in grib2 format need to be converted into NetCDF format, using the wgrib2 command. See Table S2 in the Supplement of Ando and Furuya's paper.

We do NOT need to store and use JMA ground-based rain radar data in estimating RR. We have just referred to the rain radar data.

# Reference

Furuya, M., & Ando, M. (2026). ALOS-2/PALSAR-2 VV and HH intensity and incidence angle dataset associated with the study "Rain-rate Retrieval of Ocean Heavy Rain from Intensity Reductions in L-band SAR Image." Figshare. https://doi.org/10.6084/m9.figshare.35112235
