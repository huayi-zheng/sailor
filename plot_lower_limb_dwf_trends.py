#!/usr/bin/env python3
"""Plot SSP126/SSP585 formation/transport series and their 2014-2100 trends.

Lower limb follows Upper and lower SO overturning.ipynb exactly:
    min(cumsum(vmosum_time_mean), native_lat < 0, sigma2_bin >= 36) / 1e9.
This retains the signed minimum (usually negative), with the notebook conversion.
DWF is F_heat + saved_sign_factor * extra_sign_factor * F_fresh from the supplied dense-SWMT file.
Model-specific +/-1 factors are read from the saved historical diagnostics. Historical 2014 is prepended to each SSP.
No source directory is created and no input dataset/notebook is modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import re
import sys

import numpy as np
import xarray as xr

EXPERIMENTS = ["ssp126", "ssp585"]
# User-requested additional reversal, applied once to the original input.
EXTRA_FRESHWATER_SIGN = {"IPSL-CM6A-LR": -1.0, "ACCESS-CM2": -1.0, "UKESM1-0-LL": -1.0}
VARIANTS = {"CNRM-CM6-1": "r1i1p1f2", "UKESM1-0-LL": "r1i1p1f2"}
DEFAULT_ROOT = Path("/gws/ssde/j25a/bas_pog/WalinWMT/CMIP6/sigma_coords")


def require_directory(path):
    if not path.is_dir():
        raise FileNotFoundError(f"Expected existing directory; refusing to create it: {path}")
    return path


def lower_limb_one_dataset(ds):
    """Same cumulative-density sum, latitude mask and extrema as the notebook."""
    transport = ds["vmosum_time_mean"]
    if set(transport.dims) != {"time", "y", "sigma2_bin"}:
        raise ValueError(f"Unexpected transport dimensions: {transport.dims}")
    psi = transport.cumsum("sigma2_bin", skipna=True)
    latitude = ds["meanlat_nativelat"] if "meanlat_nativelat" in ds else ds["y"]
    south_dense = psi.where(latitude < 0).where(psi.sigma2_bin >= 36.0)
    return south_dense.min(dim=["y", "sigma2_bin"], skipna=True) / 1e9


def files_by_year(root, model, experiment):
    variant = VARIANTS.get(model, "r1i1p1f1")
    folders = list(root.glob(f"*/{model}/{experiment}/{variant}/R/ocean_walin_budget"))
    if len(folders) != 1:
        raise FileNotFoundError(f"{model} {experiment}: expected one {variant} budget directory, found {len(folders)}")
    mapping = {}
    for path in sorted(folders[0].glob("*.nc")):
        match = re.search(r"_(\d{4})-\d{2}-\d{2}-", path.name)
        if not match:
            continue
        year = int(match[1])
        if year in mapping:
            raise ValueError(f"Duplicate annual budget for {model} {experiment} {year}")
        mapping[year] = path
    return mapping


def read_lower_year(path, expected_year):
    with xr.open_dataset(path) as ds:
        years = ds.time.dt.year.values
        if len(years) != 1 or int(years[0]) != expected_year:
            raise ValueError(f"Wrong annual time coordinate in {path}")
        return float(lower_limb_one_dataset(ds).load().item())


def lower_model_task(task):
    model, root, years = task
    result = np.full((2, len(years)), np.nan)
    historical = files_by_year(root, model, "historical")
    if 2014 not in historical:
        raise FileNotFoundError(f"{model}: historical 2014 is missing")
    baseline = read_lower_year(historical[2014], 2014)
    for row, experiment in enumerate(EXPERIMENTS):
        files = files_by_year(root, model, experiment)
        result[row, 0] = baseline
        for col, year in enumerate(years[1:], 1):
            if int(year) in files:
                result[row, col] = read_lower_year(files[int(year)], int(year))
    return model, result


def compute_lower(root, models, years, workers):
    output = np.full((2, len(models), len(years)), np.nan)
    tasks = [(model, root, years) for model in models]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(lower_model_task, task): task[0] for task in tasks}
        for future in as_completed(futures):
            model = futures[future]
            try:
                _, values = future.result()
            except (OSError, ValueError, KeyError) as error:
                print(f"SKIP {model}: {error}", flush=True)
                continue
            output[:, models.index(model), :] = values
            missing = {exp: years[~np.isfinite(values[i])].tolist() for i, exp in enumerate(EXPERIMENTS)}
            print(f"LOWER DONE {model}; missing years: {missing}", flush=True)
    da = xr.DataArray(output, dims=("experiments", "models", "year"),
                      coords={"experiments": EXPERIMENTS, "models": models, "year": years},
                      name="lower_limb_transport")
    da.attrs.update(units="Sv", definition="Signed Southern Hemisphere minimum of density-cumulative transport at sigma2 >= 36, divided by 1e9; no sign reversal.",
                    baseline="Historical 2014 prepended to each SSP", walin_root=str(root), transport_sign_convention="signed_minimum")
    return da


def dense_scenarios(ds, repair_order=False):
    years = np.asarray(ds.time.values)
    if years.dtype.kind not in "iu":
        years = ds.time.dt.year.values
    ds = ds.assign_coords(time=years)
    if "experiment" not in ds or ds.experiment.dims != ("time",):
        raise ValueError("Expected experiment(time) labels in the dense-SWMT input.")

    def valid_labels(data):
        for exp in ["historical", *EXPERIMENTS]:
            t = data.time.values[data.experiment.values == exp]
            expected = np.arange(1850, 2015) if exp == "historical" else np.arange(2015, 2101)
            if not np.array_equal(np.sort(t), expected):
                return False
        return True

    if not valid_labels(ds):
        if not repair_order:
            raise ValueError("Dense-SWMT experiment labels are inconsistent with their years. Confirm the original concat order before using --repair-experiment-order. Input is unchanged.")
        # This repairs ONLY the known notebook bug: sort time, then attach
        # unsorted block labels. It requires confirmation of original concat order.
        block_years = np.r_[np.arange(1850, 2015), np.arange(2015, 2101), np.arange(2015, 2101)]
        block_labels = np.repeat(["historical", "ssp126", "ssp585"], [165, 86, 86])
        original = xr.Dataset(coords={"time": block_years}, data_vars={"label": ("time", block_labels)})
        corrected = original.sortby("time")
        if not np.array_equal(years, corrected.time.values) or not np.array_equal(ds.experiment.values, block_labels):
            raise ValueError("Input does not match the specific known notebook label bug; refusing to guess.")
        ds = ds.assign_coords(experiment=("time", corrected.label.values))
        print("Dense-SWMT experiment labels recovered in memory from confirmed historical/ssp126/ssp585 concat order; all flux values unchanged.", flush=True)
    if not valid_labels(ds):
        raise ValueError("Could not recover unique annual scenario records.")
    return ds


def load_freshwater_sign(data_dir, models):
    """Read saved +/-1 factors; derive missing models using SWMT.ipynb's rule."""
    factor_path = data_dir / "cmip6_historical_peak_density_and_sign.nc"
    with xr.open_dataset(factor_path) as saved:
        factors = saved["sign_factor"].load()
    values = {str(model): float(value) for model, value in zip(factors.models.values, factors.values)}
    provenance = {model: str(factor_path) for model in models if model in values}
    missing = [model for model in models if model not in values]
    if missing:
        with xr.open_dataset(data_dir / "cmip6_historical_smwt.nc") as historical:
            for model in missing:
                field = historical.F_fresh.sel(models=model).sel(sigma2_bin=36, method="nearest")
                value = field.where(historical.lat_bin <= -40, drop=True).sum(
                    "lat_bin", skipna=True, min_count=1
                ).mean("time", skipna=True).load().item()
                if not np.isfinite(value):
                    raise ValueError(f"Cannot derive finite freshwater sign for {model}")
                values[model] = -1.0 if value < 0 else 1.0
                provenance[model] = "Derived from historical F_fresh: sum lat_bin <= -40, nearest sigma2_bin=36, then mean time (same rule as SWMT.ipynb)"
                print(f"DERIVED_FRESHWATER_SIGN {model}: historical diagnostic={value}; factor={values[model]}", flush=True)
    if any(values[model] not in (-1.0, 1.0) for model in models):
        raise ValueError("All freshwater sign factors must be exactly -1 or +1")
    audit_path = data_dir / "lower_limb_vs_dwf_trends_2014_2100_freshwater_signs.csv"
    with audit_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "sign_factor", "extra_sign_factor", "effective_sign_factor", "source"])
        writer.writeheader()
        for model in models:
            writer.writerow(dict(model=model, sign_factor=values[model],
                                 extra_sign_factor=EXTRA_FRESHWATER_SIGN.get(model, 1.0),
                                 effective_sign_factor=values[model] * EXTRA_FRESHWATER_SIGN.get(model, 1.0),
                                 source=provenance[model]))
    signs = xr.DataArray([values[model] for model in models], dims="models",
                         coords={"models": models}, name="freshwater_sign_factor")
    signs.attrs.update(source=str(factor_path), missing_model_rule="Historical F_fresh at sigma2 nearest 36 summed south of 40S; -1 if time mean < 0, else +1")
    return signs


def dense_transport(ds, models, years, sign_factor):
    # Always start from the original input components, never from a corrected cache.
    saved_signs = sign_factor.sel(models=models)
    extra_signs = xr.DataArray(
        [EXTRA_FRESHWATER_SIGN.get(model, 1.0) for model in models],
        dims="models", coords={"models": models}, name="freshwater_extra_sign_factor",
    )
    signs = saved_signs * extra_signs
    components = xr.Dataset({
        "F_heat": ds.F_heat.sel(models=models),
        "F_fresh_input": ds.F_fresh.sel(models=models),
        "F_fresh_corrected": ds.F_fresh.sel(models=models) * signs,
    })
    components["dense_water_formation"] = components.F_heat + components.F_fresh_corrected
    baseline = components.isel(time=np.flatnonzero((ds.time.values == 2014) & (ds.experiment.values == "historical")))
    if baseline.sizes["time"] != 1:
        raise ValueError("Expected exactly one historical 2014 baseline")
    output = []
    for exp in EXPERIMENTS:
        scenario = components.isel(time=np.flatnonzero(ds.experiment.values == exp)).sortby("time")
        combined = xr.concat([baseline, scenario], dim="time").sel(time=years)
        combined = combined.drop_vars("experiment", errors="ignore").rename(time="year")
        output.append(combined.expand_dims(experiments=[exp]))
    result = xr.concat(output, dim="experiments").transpose("experiments", "models", "year")
    result["freshwater_saved_sign_factor"] = saved_signs
    result["freshwater_extra_sign_factor"] = extra_signs
    result["freshwater_sign_factor"] = signs
    result.freshwater_sign_factor.attrs["definition"] = "Effective factor: saved sign factor times user-requested extra factor"
    result.freshwater_extra_sign_factor.attrs["definition"] = "-1 for IPSL-CM6A-LR, ACCESS-CM2, UKESM1-0-LL; +1 otherwise"
    result.F_heat.attrs["units"] = "Sv"
    result.F_fresh_input.attrs.update(units="Sv", description="Unchanged F_fresh read from the original dense-SWMT input")
    result.F_fresh_corrected.attrs.update(units="Sv", description="Original input F_fresh multiplied by the saved sign factor and one user-requested extra factor")
    result.dense_water_formation.attrs.update(units="Sv", definition="F_heat + effective freshwater_sign_factor * F_fresh_input")
    # Explicit plotting names: F_fresh is corrected once, F is the component sum.
    result["F_fresh"] = result.F_fresh_corrected.copy()
    result["F"] = result.F_heat + result.F_fresh
    result.F.attrs.update(units="Sv", definition="F_heat + F_fresh; F_fresh includes saved correction and user-requested model overrides")
    return result


def linear_trend(years, values):
    centered = np.asarray(years, float) - np.mean(years)
    return float(np.dot(centered, values - np.mean(values)) / np.dot(centered, centered) * 10)


def plot_time_series(series, models, figures):
    """Two model-panel composites: formation components and signed transport."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    xr.testing.assert_allclose(series.F, series.F_heat + series.F_fresh)
    xr.testing.assert_allclose(series.F, series.dense_water_formation)
    ncols = 3
    nrows = (len(models) + ncols - 1) // ncols
    if not nrows:
        raise ValueError("No models selected for time-series plots")
    figsize = (17, 3.2 * nrows + 1.6)
    styles = {"ssp126": "-", "ssp585": "--"}
    component_colors = {"F": "black", "F_heat": "#d95f02", "F_fresh": "#2166ac"}
    scenario_colors = {"ssp126": "#2166ac", "ssp585": "#b2182b"}

    def prepare(title):
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, squeeze=False)
        fig.suptitle(title, fontsize=16, y=.985)
        for i, model in enumerate(models):
            ax = axes.flat[i]
            ax.set_title(model, fontsize=12)
            ax.set(xlim=(2014, 2100), ylabel="Sv")
            ax.set_xticks([2020, 2040, 2060, 2080, 2100])
            ax.tick_params(axis="x", labelbottom=True, labelsize=9)
            ax.tick_params(axis="y", labelsize=9)
            ax.axhline(0, color="0.65", linewidth=.65, linestyle=":")
            ax.grid(alpha=.2)
            # Last occupied row in each column gets its own x label.
            if i + ncols >= len(models):
                ax.set_xlabel("Year")
        for ax in list(axes.flat)[len(models):]:
            ax.remove()
        fig.subplots_adjust(left=.065, right=.985, top=.905, bottom=.065,
                            hspace=.40, wspace=.25)
        fig.text(.5, .015,
                 "2014: shared historical anchor; 2015-2100: scenario data. Annual values; no smoothing.",
                 ha="center", fontsize=10)
        return fig, axes

    fig, axes = prepare("Dense water formation: F = F_heat + F_fresh | SSP126 and SSP585")
    for i, model in enumerate(models):
        ax = axes.flat[i]
        for component in ["F", "F_heat", "F_fresh"]:
            for experiment in EXPERIMENTS:
                field = series[component].sel(models=model, experiments=experiment)
                ax.plot(field.year, field, color=component_colors[component],
                        linestyle=styles[experiment], linewidth=1.15 if component == "F" else .95,
                        alpha=.95, zorder=3 if component == "F" else 2)
    handles = [Line2D([], [], color=component_colors[v], lw=1.6, label=v)
               for v in ["F", "F_heat", "F_fresh"]]
    handles += [Line2D([], [], color="0.35", linestyle=styles[e], lw=1.5,
                       label=e.upper()) for e in EXPERIMENTS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96),
               ncol=5, frameon=False, fontsize=11)
    fig.text(.5, .932, "F_fresh includes saved sign correction; IPSL, ACCESS-CM2 and UKESM also receive an extra -1 factor.",
             ha="center", fontsize=10)
    formation_path = figures / "all_models_ssp126_ssp585_F_heat_F_fresh_time_series_2014_2100.jpg"
    fig.savefig(formation_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = prepare("Lower limb transport (signed minimum) | SSP126 and SSP585")
    for i, model in enumerate(models):
        ax = axes.flat[i]
        for experiment in EXPERIMENTS:
            field = series.lower_limb_transport.sel(models=model, experiments=experiment)
            ax.plot(field.year, field, color=scenario_colors[experiment],
                    linestyle=styles[experiment], linewidth=1.2, label=experiment.upper())
    handles = [Line2D([], [], color=scenario_colors[e], linestyle=styles[e],
                       lw=1.6, label=e.upper()) for e in EXPERIMENTS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96),
               ncol=2, frameon=False, fontsize=11)
    transport_path = figures / "all_models_ssp126_ssp585_lower_transport_time_series_2014_2100.jpg"
    fig.savefig(transport_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    for path in [formation_path, transport_path]:
        print(f"Saved combined time series: {path}", flush=True)
    return [formation_path, transport_path]




def plot_scatter(rows, models, destination):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    # One fixed, non-iterative rule; never select points based on correlation.
    # A point is excluded if x OR y lies outside its scenario's 1.5-IQR fences.
    selected_rows = [row for row in rows if row["status"] == "ok"]
    selection = []
    for experiment in EXPERIMENTS:
        group = [row for row in selected_rows if row["experiment"] == experiment]
        x = np.array([float(row["lower_limb_trend"]) for row in group])
        y = np.array([float(row["dwf_trend"]) for row in group])
        qx = np.percentile(x, [25, 75])
        qy = np.percentile(y, [25, 75])
        xlo, xhi = qx[0] - 1.5 * (qx[1] - qx[0]), qx[1] + 1.5 * (qx[1] - qx[0])
        ylo, yhi = qy[0] - 1.5 * (qy[1] - qy[0]), qy[1] + 1.5 * (qy[1] - qy[0])
        for row, xx, yy in zip(group, x, y):
            reasons = []
            if not xlo <= xx <= xhi:
                reasons.append("lower_limb_outside_1.5IQR")
            if not ylo <= yy <= yhi:
                reasons.append("dwf_outside_1.5IQR")
            selection.append(dict(
                model=row["model"], experiment=experiment,
                lower_limb_trend=float(xx), dwf_trend=float(yy),
                included=not reasons, exclusion_reason=";".join(reasons),
                x_lower_fence=xlo, x_upper_fence=xhi,
                y_lower_fence=ylo, y_upper_fence=yhi,
            ))
    retained = [row for row in selection if row["included"]]
    report_dir = destination.parent.parent / "plot_data"
    if not report_dir.is_dir():
        raise FileNotFoundError(f"Expected existing output directory: {report_dir}")
    selection_path = report_dir / "lower_limb_vs_dwf_trends_2014_2100_point_selection.csv"
    with selection_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selection[0]))
        writer.writeheader(); writer.writerows(selection)

    def regression(points):
        x = np.array([float(row["lower_limb_trend"]) for row in points])
        y = np.array([float(row["dwf_trend"]) for row in points])
        if len(points) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
            raise ValueError("Regression requires at least three points and variation in both variables")
        slope, intercept = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        return dict(n=len(points), slope=float(slope), intercept=float(intercept),
                    pearson_r=float(r), x_min=float(x.min()), x_max=float(x.max()))

    colors = {model: plt.get_cmap("tab20")(i % 20) for i, model in enumerate(models)}
    markers = {"ssp126": "o", "ssp585": "^"}
    fit_styles = {"ssp126": ("#2166ac", "-"), "ssp585": ("#b35806", "-"), "all": ("black", "--")}
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    for row in retained:
        ax.scatter(row["lower_limb_trend"], row["dwf_trend"],
                   color=colors[row["model"]], marker=markers[row["experiment"]],
                   s=80, edgecolors="black", linewidths=.6, alpha=.95, zorder=3)

    statistics = []
    fit_handles = []
    for group_name in [*EXPERIMENTS, "all"]:
        before = [row for row in selection if group_name == "all" or row["experiment"] == group_name]
        after = [row for row in retained if group_name == "all" or row["experiment"] == group_name]
        fit = regression(after)
        original = regression(before)
        statistics.append(dict(group=group_name, n_before=len(before), n_after=len(after),
                               n_excluded=len(before) - len(after),
                               pearson_r_before=original["pearson_r"], **fit))
        xx = np.linspace(fit["x_min"], fit["x_max"], 100)
        color, style = fit_styles[group_name]
        line, = ax.plot(xx, fit["slope"] * xx + fit["intercept"], color=color,
                        linestyle=style, linewidth=1.8 if group_name != "all" else 2.2,
                        label=f"{group_name.upper()}: r={fit['pearson_r']:.3f}, n={fit['n']}")
        fit_handles.append(line)
        print("SCATTER_FIT", statistics[-1], flush=True)

    stats_path = report_dir / "lower_limb_vs_dwf_trends_2014_2100_regressions.csv"
    with stats_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
        writer.writeheader(); writer.writerows(statistics)
    for row in selection:
        if not row["included"]:
            print("EXCLUDED", row["model"], row["experiment"], row["exclusion_reason"], flush=True)

    ax.axhline(0, color="0.6", linestyle="--", linewidth=.8)
    ax.axvline(0, color="0.6", linestyle="--", linewidth=.8)
    ax.grid(alpha=.2)
    ax.set_xlabel(r"Lower limb transport trend (Sv decade$^{-1}$)")
    ax.set_ylabel(r"Dense water formation trend (Sv decade$^{-1}$)")
    ax.set_title("Lower limb transport vs dense water formation\n2014-2100")
    scenario_handles = [Line2D([], [], marker=markers[exp], linestyle="none", color="black",
                               markersize=7, label=exp.upper()) for exp in EXPERIMENTS]
    scenario_legend = ax.legend(handles=scenario_handles, title="Scenario", loc="lower left", frameon=True)
    ax.add_artist(scenario_legend)
    model_handles = [Line2D([], [], marker="o", linestyle="none", color=colors[model],
                            markersize=7, label=model) for model in models]
    model_legend = ax.legend(handles=model_handles, title="Model", loc="upper left",
                             bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
    ax.add_artist(model_legend)
    ax.legend(handles=fit_handles, title="OLS fits (retained points)", loc="upper left",
              bbox_to_anchor=(1.02, .31), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.10, right=.68, top=.90, bottom=.16)
    fig.text(.10, .035, "Outliers: 1.5 x IQR fences applied to x or y separately within each scenario.", fontsize=9)
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved point selection:", selection_path, flush=True)
    print("Saved regression statistics:", stats_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--walin-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--compute-lower-only", action="store_true")
    parser.add_argument("--recompute-lower", action="store_true")
    parser.add_argument("--repair-experiment-order", action="store_true", help="Only after confirming historical -> ssp126 -> ssp585 concatenation before time sorting.")
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    here = require_directory(Path(__file__).resolve().parent)
    data = require_directory(here / "plot_data")
    figures = require_directory(here / "figures")
    root = require_directory(args.walin_root)
    input_path = data / "cmip6_dense_swmt_time_series.nc"
    with xr.open_dataset(input_path) as source:
        dense = source.load()
    models = args.models or list(map(str, dense.models.values))
    years = np.arange(2014, 2101)
    cache = data / "lower_limb_transport_2014_2100.nc"
    lower = None
    if cache.exists() and not args.recompute_lower:
        with xr.open_dataset(cache) as saved:
            candidate = saved.lower_limb_transport.load()
        if all(m in candidate.models for m in models) and np.array_equal(candidate.year.values, years) and candidate.attrs.get("walin_root") == str(root) and candidate.attrs.get("transport_sign_convention") == "signed_minimum":
            lower = candidate.sel(models=models)
    if lower is None:
        lower = compute_lower(root, models, years, args.workers)
        lower.to_netcdf(cache)
        print(f"Saved lower-limb time series: {cache}", flush=True)
    if args.compute_lower_only:
        return
    dense = dense_scenarios(dense, args.repair_experiment_order)
    signs = load_freshwater_sign(data, models)
    formation = dense_transport(dense, models, years, signs)
    dwf = formation["dense_water_formation"]
    rows = []
    for exp in EXPERIMENTS:
        for model in models:
            x = lower.sel(experiments=exp, models=model).values
            y = dwf.sel(experiments=exp, models=model).values
            valid = np.isfinite(x) & np.isfinite(y)
            n = int(valid.sum())
            ok = bool(valid[0] and valid[-1] and n >= 70)
            row = dict(model=model, experiment=exp, lower_limb_trend=np.nan,
                       dwf_trend=np.nan, n_years=n, first_year=2014, last_year=2100,
                       missing_years=";".join(map(str, years[~valid])), status="ok" if ok else "insufficient_data")
            if ok:
                # Fit both variables to exactly the same actual annual samples.
                row["lower_limb_trend"] = linear_trend(years[valid], x[valid])
                row["dwf_trend"] = linear_trend(years[valid], y[valid])
            rows.append(row)
            print(row, flush=True)
    if not any(row["status"] == "ok" for row in rows):
        raise ValueError("No model has enough paired years to plot")
    prefix = "lower_limb_vs_dwf_trends_2014_2100"
    with (data / f"{prefix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    result = xr.merge([lower.to_dataset(), formation])
    result.attrs.update(trend_method="OLS slope per decade; paired finite years, no interpolation; at least 70 years and both endpoints required",
                        baseline="Historical 2014 plus each SSP 2015-2100", dense_source=str(input_path),
                        freshwater_correction="F_heat + saved_sign_factor * extra_sign_factor * original F_fresh; extra -1 for IPSL-CM6A-LR, ACCESS-CM2, UKESM1-0-LL",
                        dense_label_recovery="Known notebook concat-order recovery explicitly enabled" if args.repair_experiment_order else "Not needed")
    result.to_netcdf(data / f"{prefix}_time_series.nc")
    plot_time_series(result, models, figures)
    jpg = figures / f"{prefix}.jpg"
    plot_scatter(rows, models, jpg)
    print(f"Saved scatter: {jpg}", flush=True)


if __name__ == "__main__":
    main()

