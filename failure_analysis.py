import sys
sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import v_measure_score
import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain

win_length = 1024
min_emitters = 2
n_windows = 100

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

records = []

print(f"Running failure analysis on {n_windows} windows...")

for i in range(n_windows):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(pt_data)
    clusterer = HDBSCAN(cluster_selection_epsilon=0.0)
    predicted = clusterer.fit_predict(X_scaled)

    v = v_measure_score(emitter_l, predicted)
    n_true = len(np.unique(emitter_l))
    n_pred = len([c for c in np.unique(predicted) if c != -1])
    noise_rate = np.mean(predicted == -1)

    records.append({
        'window': i,
        'v_measure': v,
        'true_emitters': n_true,
        'pred_clusters': n_pred,
        'noise_rate': noise_rate,
        'cluster_error': n_pred - n_true,
    })

# Sort by V-measure to find worst cases
records.sort(key=lambda x: x['v_measure'])

print()
print("="*65)
print("WORST 10 WINDOWS (lowest V-measure)")
print("="*65)
print(f"{'Win':>4} {'V':>7} {'True':>6} {'Pred':>6} {'Error':>7} {'Noise%':>8}")
print("-"*45)
for r in records[:10]:
    print(f"{r['window']:>4} {r['v_measure']:>7.3f} {r['true_emitters']:>6} "
          f"{r['pred_clusters']:>6} {r['cluster_error']:>+7} {r['noise_rate']*100:>7.1f}%")

print()
print("="*65)
print("BEST 10 WINDOWS (highest V-measure)")
print("="*65)
print(f"{'Win':>4} {'V':>7} {'True':>6} {'Pred':>6} {'Error':>7} {'Noise%':>8}")
print("-"*45)
for r in records[-10:]:
    print(f"{r['window']:>4} {r['v_measure']:>7.3f} {r['true_emitters']:>6} "
          f"{r['pred_clusters']:>6} {r['cluster_error']:>+7} {r['noise_rate']*100:>7.1f}%")

print()
print("="*65)
print("FAILURE PATTERN ANALYSIS")
print("="*65)
all_v = [r['v_measure'] for r in records]
failed = [r for r in records if r['v_measure'] < 0.5]
good = [r for r in records if r['v_measure'] >= 0.8]

print(f"Total windows: {len(records)}")
print(f"Failed windows (V < 0.5): {len(failed)}")
print(f"Good windows (V >= 0.8): {len(good)}")
print()
if failed:
    print(f"Failed windows — mean true emitters: {np.mean([r['true_emitters'] for r in failed]):.1f}")
    print(f"Failed windows — mean noise rate:    {np.mean([r['noise_rate'] for r in failed])*100:.1f}%")
    print(f"Failed windows — mean cluster error: {np.mean([r['cluster_error'] for r in failed]):+.1f}")
if good:
    print()
    print(f"Good windows  — mean true emitters: {np.mean([r['true_emitters'] for r in good]):.1f}")
    print(f"Good windows  — mean noise rate:    {np.mean([r['noise_rate'] for r in good])*100:.1f}%")
    print(f"Good windows  — mean cluster error: {np.mean([r['cluster_error'] for r in good]):+.1f}")
import csv
with open('failure_analysis.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['window','v_measure','true_emitters','pred_clusters','cluster_error','noise_rate'])
    for r in sorted(records, key=lambda x: x['window']):
        writer.writerow([r['window'], round(r['v_measure'],4), r['true_emitters'],
                        r['pred_clusters'], r['cluster_error'], round(r['noise_rate'],4)])
print()
print("Saved to failure_analysis.csv")