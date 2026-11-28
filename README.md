# Ocean-Rain-LSAR

## Purposes of the study and codes:

We aim to estimate the rain-rate (RR) at the sea surface during heavy rain from intensity reductions in L-band SAR images. To this end, we compare the ratio of the normalized radar cross section (NRCS) between rainy and non-rainy areas, from which we may retrieve RR. The suite of codes allows us to perform (1) NRCS modeling with JMA MSM wind data, (2) its correction by region selection, (3) computing the ratio between observed NRCS and corrected model NRCS, and (4) rain-rate retrieval using the L-band ALOS-2/PALSAR-2 data.

## Core modules and Scripts: 

Core codes and scripts are stored under src and scripts, respectively.

## Overall workflow:

0. Put SAR multi-look intensity and JMA MSM wind data under data directory
        
	↓

1. Open jupyter notebook. 
        
	↓ For tutorial purposes, we put three notebook files: "20170818_OffAichi.ipynb", "20210907_WestKyushu.ipynb", and "20250710_Wakayama.ipynb".

2. Recomputation and interpolation of NRCS with input JMA MSM wind data
        
	↓ recompute_and_interpolate_nrcs_from_netcdf.py

		(Purpose) NRCS recomputation and interpolation

		(Inputs) Wind velocity data in NetCDF and other parameters; see notebooks.

		(Output) Interpolated NRCS

	  plot_observed_block30_model_native_vv_hh.py generates a figure showing observed, equilibrium model, transient (integrated) model. 
   
4. Setting bias-correction region 
        
	↓ create_bias_region_selector.py

		(Purpose) Set up a "manual" bias-correction region and derive the correction factor

		(Inputs) NRCS and others; see notebooks.

		(Output) Correction factor and uniform NRCS model

6. Computing the ratio (Observed NRCS)/(Corrected uniform NRCS)
        
	↓ plot_observed_over_corrected_model_db_vv_hh.py

		(Purpose) Visualize the ratio, Obs/Model, in decibels

		(Inputs) Observed MLI and Model data. See notebooks for other parameters.

		(Output) Reduced intensities in decibels for VV and HH


8. Estimating Rain-rate

	estimate_rr_from_observed_over_model_db.py

		(Purpose) Estimate rain-rate (rain intensity) in mm/hr

		(Inputs) The ratio, Obs/Model. See notebooks for other parameters.

		(Output) Rain-rate in mm/hr

## ALOS-2/PALSAR-2 Multi-look Intensity data 

Available from Figshare under CC BY 4.0

https://doi.org/10.6084/m9.figshare.35112235

## License
MIT License

## History
* 2026/11/27 [README.md initiated]
