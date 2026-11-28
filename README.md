# Ocean-Rain-by-LSAR

## Purposes of the study and codes:

We aim to estimate the rain-rate (RR) at the sea surface during heavy rain from intensity reductions in L-band SAR images. To this end, we compare the ratio of the normalized radar cross section (NRCS) between rainy and non-rainy areas, from which we may retrieve RR. The suite of codes allows us to perform (1) NRCS modeling with JMA MSM wind data, (2) its correction by region selection, (3) computing the ratio between observed NRCS and corrected model NRCS, and (4) rain-rate retrieval using the L-band ALOS-2/PALSAR-2 data.

## Core modules and Scripts: 

Core codes and scripts are stored under src and scripts, respectively.

## Overall workflow:

0. Put SAR multi-look intensity and JMA MSM wind data under data directory
        
	↓

1. Open jupyter notebook. 
        
	↓ For tutorial purpose, we have pushed "20170818_OffAichi.ipynb"

2. Recomputation and interpolation of NRCS with input JMA MSM wind data
        
	↓ recompute_and_interpolate_nrcs_from_netcdf.py

3. Setting bias-correction region 
        
	↓ create_bias_region_selector.py

4. Computing the ratio (Observed NRCS)/(Corrected uniform NRCS)
        
	↓ plot_observed_over_corrected_model_db_vv_hh.py

5. Estimating Rain-rate

	estimate_rr_from_observed_over_model_db.py

## ALOS-2/PALSAR-2 Multi-look Intensity data 

Available from Figshare under CC BY 4.0

https://doi.org/10.6084/m9.figshare.35112235

## License
MIT License

## History
* 2026/11/27 [README.md initiated]
