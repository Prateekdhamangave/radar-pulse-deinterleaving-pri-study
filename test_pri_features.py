import numpy as np
from pathlib import Path
import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain
import sys
sys.path.insert(0, "src")
from turing_deinterleaving_challenge.features.feature_engineering import (
    extract_all_features, pri_modulation_type
)

win_length = 1024
min_emitters = 2

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

FEATURE_NAMES = [
    "PRI Mean",
    "PRI Variance",
    "PRI Coeff of Variation",
    "PRI Modulation Type (0=Fixed,1=Jitter,2=Stagger,3=Unknown)",
    "RF Stability (CF std dev)",
    "PW Consistency (PW coeff var)",
    "AoA Concentration (AoA std dev)",
]

MODULATION_LABELS = {0:"Fixed", 1:"Jittered", 2:"Staggered", 3:"Unknown/Complex"}

print("Testing PRI feature extraction on 5 real windows")
print("="*60)

for i in range(5):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    features = extract_all_features(pt_data)

    print(f"\nWindow {i} | True emitters: {len(np.unique(emitter_l))}")
    print("-"*40)
    for name, val in zip(FEATURE_NAMES, features):
        if "Modulation" in name:
            print(f"  {name}: {int(val)} ({MODULATION_LABELS[int(val)]})")
        else:
            print(f"  {name}: {val:.4f}")