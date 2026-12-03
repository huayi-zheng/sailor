## 1. SWMT.ipynb for <font color="#245bdb">surface water mass transformation</font>
The original calculation is an inline block acting on `combined_ds`. The new `calculate_swmt(flux_ds, budget_ds)` separates the surface-flux and ocean-budget inputs, but retains:

```python
cp = 3992.0
alpha = 0.8e-4
beta = 7.6e-4

D_heat = -(alpha / cp) * Q
D_fw = -beta * (S / (1 - S / 1000)) * FW

F_heat = -D_heat / dsig
F_fw = -D_fw / dsig
```

Here `Q` is `hfdssum_time_mean`, `FW` is `wfosum_time_mean`, and `S` is `so_time_mean` from the annual Walin budget. These surface-flux sums already include grid-cell area. Their resulting transformation is an integrated transport in m³/s; this calculation does not multiply by area again.

For the stated input convention, positive heat input and positive freshwater input produce positive transformation, interpreted here as lightening. Negative transformation corresponds to densification. These signs describe the formula before the later model-specific freshwater correction.

The changes around this formula are:

- `xr.align(..., join="exact")` now rejects differences in shared coordinates. The original block relied on the previously merged dataset, whose construction used an outer merge.
- The new field names are `F_heat` and `F_fresh`, replacing `wmtsum_heat` and `wmtsum_fw` in this workflow.
- The new function calculates a local total `F`, but **returns only the heat and freshwater arrays**. Its docstring says that it returns three arrays; the actual return statement returns two.
- The original block optionally calculates separate sea-ice, iceberg and glacial freshwater contributions. The new function and its batch reader handle total `wfo` only, so those separate contributions are not exported by this calculation.


The original formula uses the input freshwater sign without an additional per-model factor. The new notebook derives a factor from the historical freshwater SWMT near `sigma2_bin=36`, after summing south of 40°S and averaging over time:

```python
sign_factor = -1 if historical_reference < 0 else 1
F_fresh_corrected = sign_factor * F_fresh
F = F_heat + F_fresh_corrected
```

The same historical factor is applied to both SSP experiments. The corrected-file path crops the density coordinate to 31–38.5 after concatenating the experiments. 

This factor changes both freshwater and total SWMT. It is an empirical convention applied to an output field, not a change to the underlying thermodynamic equation. 

## 2. Upper and lower SO overturning.ipynb for <font color="#245bdb">overturning time series</font>

 The two core functions are unchanged

**Code comparison: `02_transport/core.py`.**

Both `prepare_volume_streamfunction_field` and `prepare_streamfunction_extrema_timeseries_SO` are identical to the baseline, in source text and parsed syntax.

Their definitions remain:

```python
streamfunction = vmosum_time_mean.cumsum("sigma2_bin", skipna=True)
south = streamfunction.where(geographic_latitude < 0)
lower = south.where(sigma2_bin >= 36).min(over_latitude_and_density)
upper = south.max(over_latitude_and_density)
```


## 3. AAIW_CDW_AABW_boundaries.ipynb for <font color="#245bdb">water mass boundary</font>

### 3.1. Latitude selection moves into the function

The original function compares `target_lat` directly with `ds[y]`. Calling it with `target_lat=-40` can select the wrong row if `y` contains indices rather than degrees.

```python

lat_values = ds[lat_coord].values  # lat_coord='y'

lat_idx = np.argmin(np.abs(lat_values - target_lat))

resolved_lat = lat_values[lat_idx]
```

```python

target_lat = -40.0

  

# Geographic latitude at the first timestep

if 'meanlat_nativelat' in combined_ds:

    meanlat = combined_ds['meanlat_nativelat'].isel(time=0).values

elif 'y' in combined_ds:

    meanlat = combined_ds['y'].values

  

# Find the row nearest 40°S

y_idx = np.argmin(np.abs(meanlat - target_lat))

resolved_lat = meanlat[y_idx]

  

# Obtain that row's native y-coordinate value

y_value = combined_ds['y'].values[y_idx]

  

transport_boundaries, transport_profiles = find_transport_reversal_boundary(

    combined_ds,

    target_lat=y_value,  # Pass native y value, rather than -40

    # Other arguments omitted

)
```


However, the baseline example already compensates for this: it finds the row nearest 40°S using the first timestep of `meanlat_nativelat`, then passes that row's `y` value into the function. The old workflow must therefore not be described as always selecting the wrong latitude.

The new function makes the interface geographic: it averages `meanlat_nativelat` over time, finds the row nearest the requested latitude, and records the resolved geographic latitude. The output call passes `target_lat=-40` directly. Using time-mean latitude rather than the first timestep can change the chosen row if the native-row latitudes vary enough.

```python

lat_values = (

    ds['meanlat_nativelat']

    .mean(dim=time_coord)

    .compute()

)

  

# Find the row nearest the requested geographic latitude

lat_idx = abs(lat_values - target_lat).argmin(dim=lat_coord).item()

  

# Record its geographic latitude

resolved_lat = lat_values.isel({lat_coord: lat_idx}).item()
```

### 3.2. Gaussian filtering moves from bin transport to cumulative transport

The original function, when filtering is enabled, calculates:

```python
smoothed_transport = gaussian_filter1d(valid_transport, sigma=width, mode="nearest")
streamfunction = np.cumsum(smoothed_transport)
```

The new function calculates:

```python
raw_streamfunction = original_transport.cumsum("sigma2_bin", skipna=True)
streamfunction = gaussian_filter1d(valid_raw_streamfunction, sigma=width, mode="nearest")
```

**<font color="#ff0000">And pay much attention to Gaussian scale. As discussion on Tuesday, 0.5 is recommended!</font>** 

SOFIA.ipy is under development...
