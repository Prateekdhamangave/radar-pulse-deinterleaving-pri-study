import numpy as np
from sklearn.preprocessing import StandardScaler
import sys
sys.path.insert(0, "src")
from turing_deinterleaving_challenge.features.feature_engineering import extract_all_features

def get_feature_matrix(window, config):
    scaler = StandardScaler()

    if config == 'raw':
        return window

    if config == 'scaled':
        return scaler.fit_transform(window)

    if config == 'pri_only':
        pri_feats = extract_all_features(window)
        repeated = np.tile(pri_feats, (window.shape[0], 1))
        return scaler.fit_transform(repeated)

    if config == 'augmented':
        scaled_pdw = scaler.fit_transform(window)
        pri_feats = extract_all_features(window)
        repeated_pri = np.tile(pri_feats, (window.shape[0], 1))
        pri_scaler = StandardScaler()
        scaled_pri = pri_scaler.fit_transform(repeated_pri)
        return np.hstack([scaled_pdw, scaled_pri])

    raise ValueError(f"Unknown config: {config}")