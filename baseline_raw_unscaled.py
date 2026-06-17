import os
from dotenv import load_dotenv
import numpy as np
from pathlib import Path
from sklearn.cluster import HDBSCAN
from sklearn.metrics import v_measure_score, adjusted_rand_score

import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain

load_dotenv()

win_length = 1024
min_emitters = 2
n_windows_to_test = 50

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

v_measures = []
aris = []

for i in range(n_windows_to_test):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]  # RAW, no scaling
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    clusterer = HDBSCAN(cluster_selection_epsilon=0.0)
    predicted_labels = clusterer.fit_predict(pt_data)  # raw data straight in

    v = v_measure_score(emitter_l, predicted_labels)
    a = adjusted_rand_score(emitter_l, predicted_labels)
    v_measures.append(v)
    aris.append(a)

print("Mean V-measure (raw, unscaled):", np.mean(v_measures))
print("Median V-measure (raw, unscaled):", np.median(v_measures))
print("Mean ARI (raw, unscaled):", np.mean(aris))