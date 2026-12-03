def get_cmip6_paths(
    experiment="historical",
    base="/gws/ssde/j25a/bas_pog/WalinWMT/CMIP6/sigma_coords"
):
    """
    Return CMIP6 model paths for a specified experiment.

    Parameters
    ----------
    experiment : str
        CMIP6 experiment, e.g. historical, ssp126, ssp585.
    base : str
        Base directory of the processed CMIP6 datasets.

    Returns
    -------
    paths : dict
        Dictionary of model names and corresponding paths.
    """

    model_info = {
        "CanESM5":          ("CCCma", "r1i1p1f1"),
        "CMCC-CM2-SR5":     ("CMCC", "r1i1p1f1"),
        "CMCC-ESM2":        ("CMCC", "r1i1p1f1"),
        "CNRM-CM6-1":       ("CNRM-CERFACS", "r1i1p1f2"),
        "ACCESS-ESM1-5":    ("CSIRO", "r1i1p1f1"),
        "ACCESS-CM2":       ("CSIRO-ARCCSS", "r1i1p1f1"),
        "IPSL-CM6A-LR":     ("IPSL", "r1i1p1f1"),
        "UKESM1-0-LL":      ("MOHC", "r1i1p1f2"),
        "NorESM2-LM":       ("NCC", "r1i1p1f1"),
        "EC-Earth3":        ("EC-Earth-Consortium", "r1i1p1f1"),
        "EC-Earth3-Veg-LR": ("EC-Earth-Consortium", "r1i1p1f1"),
        "MPI-ESM1-2-LR":    ("MPI-M", "r1i1p1f1"),
        "MPI-ESM1-2-HR":    ("MPI-M", "r1i1p1f1"),
        "MIROC6":           ("MIROC", "r1i1p1f1"),
    }

    paths = {
        model: f"{base}/{centre}/{model}/{experiment}/{member}/R/"
        for model, (centre, member) in model_info.items()
    }

    return paths