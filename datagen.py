import numpy as np
import os

DATASET_DIR = "dataset"

NUM_FILES = 40
SAMPLES_PER_FILE = 200000
FEATURES = 256

np.random.seed(42)

os.makedirs(DATASET_DIR, exist_ok=True)

for i in range(NUM_FILES):
    print(f"Generating file {i}")

    data = np.random.rand(SAMPLES_PER_FILE, FEATURES).astype(np.float32)

    file_path = os.path.join(DATASET_DIR, f"data_{i:03d}.npz")

    np.savez(file_path, data=data)

    del data