# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
def trend_uncertainty_acf(inputdata):
    trend,p,stderr = trend_3d(inputdata)
    acf_stderr = uncertainty_acf(inputdata,stderr)
    return trend,acf_stderr

def deacc(da, time_dim='time', degree=2):
    import xarray as xr

    # Fit polynomial of specified degree along time dimension
    polycoeff = da.polyfit(dim=time_dim, deg=degree)
    # polycoeff is a Dataset with variable 'polyfit_coefficients'
    coeffs = polycoeff['polyfit_coefficients']
    
    # Reconstruct the trend using polyval
    trend = xr.polyval(da[time_dim], coeffs)
    
    # Subtract the trend from original data
    da_detrended = da - trend
    
    return da_detrended

    
def uncertainty_acf(data,orgin):
    import statsmodels.tsa.api as smt
    import numpy as np
    data = detrend(data)
    auto_corr = smt.stattools.acf(data)[1]
    if auto_corr<0:
        adjust= orgin
    else:
        n = len(data)
        nr = n*(1-auto_corr)/(1+auto_corr)
        if nr<2:
            adjust= orgin
        else:
            adjust = np.sqrt((orgin**2)*(n-2)/(nr-2))
    return adjust

def seasonaly(data):
    season = data.groupby('time.month').mean()
    season = season.rename({'month':'time'})
    season = season-season.mean()
    return season 
    
    
def mask_ocean(data):
    import xarray as xr
    path ='D:\data\data2024\ohc\iapv4/OHC_IAP_0_6000m_year_1992_month_08.nc'
    ohc2 = xr.open_dataset(path).OHC2000
    try:
        mask = ohc2.interp(lat=data.lat,lon=data.lon)
    except:
        mask = ohc2.interp(lat=data.latitude,lon=data.longitude)
    ocean_data = data.where(~(mask.isnull()))
    return ocean_data

def mask_land(data):
    import xarray as xr
    path ='D:\data\data2024\ohc\iapv4/OHC_IAP_0_6000m_year_1992_month_08.nc'
    ohc2 = xr.open_dataset(path).OHC2000
    try:
        mask = ohc2.interp(lat=data.lat,lon=data.lon)
    except:
        mask = ohc2.interp(lat=data.latitude,lon=data.longitude)
    land_data = data.where((mask.isnull()))
    return land_data



def ohc_to_sea_level(ohc):
    import xarray as xr
    laur_ohc = xr.open_dataset('D:\data\data2024\paper\Laure/OHC_GF_1870_2018.nc').OHC_full_depth
    laur_sl = xr.open_dataset('D:\data\data2024\paper\Laure/ThSL_GF_1870_2018.nc').ThSL_full_depth
    import scipy.stats as st
    slope, intercept, r_value, p_value, std_err = st.linregress(laur_ohc,laur_sl)
    recon = ohc*slope
    return recon

def annual(data):
    import xarray as xr
    data = data.groupby('time.year').mean()
    data = data.rename({'year':'time'})
    return data
def lon_change(data):
    try:
        lon = data.lon.values
        lon[lon<0] = lon[lon<0]+360
        data.coords['lon'] = lon
        data = data.sortby('lon')
    except:
        lon = data.longitude.values
        lon[lon<0] = lon[lon<0]+360
        data.coords['longitude'] = lon
        data = data.sortby('longitude')
    return data

def area(data):
    import metpy.calc 
    import xarray as xr
    import numpy as np
    try:
        x,y = metpy.calc.lat_lon_grid_deltas(data.lon.values, data.lat.values)
        area = xr.DataArray(np.array(x[:,0]*y[0,0]),dims='lat',coords={'lat':data.lat})
    except:
        x,y = metpy.calc.lat_lon_grid_deltas(data.longitude.values, data.latitude.values)
        area = xr.DataArray(np.array(x[:,0]*y[0,0]),dims='latitude',coords={'latitude':data.latitude})
    return area

def area1(data):
    import metpy.calc 
    import xarray as xr
    import numpy as np
    x,y = metpy.calc.lat_lon_grid_deltas(data.lon.values, data.lat.values)
    area = xr.DataArray(np.array(x[:,0]),dims='lat',coords={'lat':data.lat})
    return area



def region_sum(data):
    sum_result = data*abs(area(data))
    try:
        sum_result = sum_result.sum(dim=['lat','lon'])
    except:
        sum_result = sum_result.sum(dim=['latitude','longitude'])
    return sum_result


def region_mean(da, lat_name='lat', lon_name='lon'):
    import numpy as np
    # latitude weights
    lat_weights = np.cos(np.deg2rad(da[lat_name]))

    # mask NaNs in the data
    valid_mask = ~np.isnan(da)
    weighted = da * lat_weights * valid_mask

    # sum of weights over lat and lon, ignoring NaN points
    weights_sum = (lat_weights * valid_mask).sum(dim=[lat_name, lon_name])

    # weighted average
    return weighted.sum(dim=[lat_name, lon_name]) / weights_sum


def multi_model_mean(list_data):
    mean = 0
    for i in range(len(list_data)):
        mean = mean+list_data[i]
    mean = mean/len(list_data)
    return mean

def anomaly(data):
    month = data.groupby('time.month')
    anomal = month - month.mean(dim='time')
    anomal = anomal.drop('month')
    return anomal 



def total_integrate(data1):
    data2 = (data1*area1(data1)).sum(dim='lon')
    data3 = total_integrate_depth(data2)
    return data3

def total_integrate_depth(data1):
    try:
        depth = abs(data1.depth)
        depth.coords['depth']= range(len(depth))
        data1.coords['depth']= range(len(depth))
        data2 = data1*(depth.differentiate('depth'))
        data3 = data2.sum(dim='depth',skipna=True)
        data1.coords['depth'] = depth
    except:
        depth = abs(data1.depth_std)
        depth.coords['depth_std']= range(len(depth))
        data1.coords['depth_std']= range(len(depth))
        data2 = data1*(depth.differentiate('depth_std'))
        data3 = data2.sum(dim='depth_std',skipna=True)
        data1.coords['depth_std'] = depth
    return data3


    
def detrend(data):
    from scipy import signal
    origin = data.copy()
    origin.values = signal.detrend(data.fillna(0),axis=0,type='linear', bp=0,overwrite_data=False)
    origin = origin.where(~(data.isnull()))
    return origin


def diff_time(data):
    import pandas as pd
    data_copy = data.copy()
    copy_time = data.coords['time'].copy()    
    data_copy.coords['time'] = range(0,len(data.time))
    diff = data_copy.differentiate(coord='time', edge_order=2)
    diff.coords['time'] = copy_time.values
    return diff

def anomaly(data):
    month = data.groupby('time.month')
    anomal = month - month.mean(dim='time')
    return anomal                   




def rolling(data,year):
    smoothed = data.rolling(time=year,center=True).mean().dropna(dim='time')
    return smoothed

def acc_3d(data):
    import xarray as xr
    import numpy as np
    from scipy import stats

    def acceleration(inputdata):
        if np.isnan(inputdata).any():
            return np.nan, np.nan, np.nan
        else:
            x = np.arange(len(inputdata))
            y = inputdata

            # 多项式拟合：y = a*x^2 + b*x + c
            coeffs = np.polyfit(x, y, deg=2)
            a, b, c = coeffs

            # 预测值和残差
            y_fit = np.polyval(coeffs, x)
            residuals = y - y_fit
            stderr = np.std(residuals)

            # --- 估计 a 的标准误差 ---
            # 构造设计矩阵 X（[x^2, x, 1]）
            X = np.vstack([x**2, x, np.ones_like(x)]).T
            # beta = (X^T X)^-1 X^T y
            XtX_inv = np.linalg.inv(X.T @ X)
            cov = XtX_inv * np.var(residuals, ddof=3)
            se_a = np.sqrt(cov[0, 0])  # a 的标准误差

            # --- t 检验 a 是否显著非零 ---
            t_stat = a / se_a
            df = len(x) - 3  # 二次拟合自由度
            p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), df))

            return 2 * a, p_value, stderr  # 加速度，加速度的 p 值，残差标准差

    acc, p, stderr = xr.apply_ufunc(
        acceleration,
        data,
        input_core_dims=[['time']],
        output_core_dims=[[], [], []],
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float, float, float]
    )
    return acc, p, stderr


def trend_3d(data):
    import xarray as xr
    import numpy as np
    from scipy import stats
    def trend(inputdata):
        if not np.isnan(inputdata.any()):
            slope,intercept,r,p,stderr=stats.linregress(range(len(inputdata)),inputdata)
        return slope,p,stderr
    trend,p,stderr = xr.apply_ufunc(trend,data,input_core_dims=[['time']],output_core_dims=[[],[],[]],vectorize = True)
    return trend,p,stderr

def regress_3d(data,factor):
    import xarray as xr
    import numpy as np
    from scipy import stats
    def trend(inputdata):
        if not np.isnan(inputdata.any()):
            slope,intercept,r,p,stderr=stats.linregress(factor,inputdata)
        return slope,p
    trend,p = xr.apply_ufunc(trend,data,input_core_dims=[['time']],output_core_dims=[[],[]],vectorize = True)
    return trend,p

def time_plot(data):
    float_dates = data.dt.year + (data.dt.month - 1) / 12
    return float_dates
    
def make_time(start,end):
    import numpy as np
    t0 = start
    dt = 1/12
    N = (end-t0+1)*12
    t = np.arange(0,N)*dt+t0
    return t
