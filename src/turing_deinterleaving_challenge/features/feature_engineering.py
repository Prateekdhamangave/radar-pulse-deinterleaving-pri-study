import numpy as np

def compute_toa_differences(toa):
    return np.diff(toa)

def pri_mean(toa):
    diffs = compute_toa_differences(toa)
    return float(np.median(diffs))

def pri_variance(toa):
    diffs = compute_toa_differences(toa)
    return float(np.std(diffs))

def pri_coefficient_of_variation(toa):
    diffs = compute_toa_differences(toa)
    mean = np.median(diffs)
    if mean == 0:
        return 0.0
    return float(np.std(diffs) / mean)

def pri_modulation_type(toa):
    diffs = compute_toa_differences(toa)
    cv = pri_coefficient_of_variation(toa)
    if cv < 0.02:
        return 0
    rounded = np.round(diffs, decimals=-1)
    unique_vals = np.unique(rounded)
    if 2 <= len(unique_vals) <= 5:
        return 2
    if cv < 0.3:
        return 1
    return 3

def rf_stability(rf):
    return float(np.std(rf))

def pw_consistency(pw):
    mean = np.mean(pw)
    if mean == 0:
        return 0.0
    return float(np.std(pw) / mean)

def aoa_concentration(aoa):
    return float(np.std(aoa))

def extract_all_features(window):
    toa = window[:, 0]
    cf  = window[:, 1]
    pw  = window[:, 2]
    aoa = window[:, 3]
    return np.array([
        pri_mean(toa),
        pri_variance(toa),
        pri_coefficient_of_variation(toa),
        float(pri_modulation_type(toa)),
        rf_stability(cf),
        pw_consistency(pw),
        aoa_concentration(aoa),
    ])