from turing_deinterleaving_challenge import PulseTrain
from pathlib import Path
import numpy as np

pt_path = Path("../data/stare/val_stare/config_1.h5")
pt = PulseTrain.load(pt_path)

print("Data shape:", pt.data.shape)
print("Labels shape:", pt.labels.shape)

labels_flat = pt.labels.flatten()
print("Number of unique emitters:", len(np.unique(labels_flat)))
print()
print("First 5 PDW rows:")
print(pt.data[:5])
print()
print("First 5 labels:")
print(pt.labels[:5])
print()
print("Metadata:")
print(pt.metadata)