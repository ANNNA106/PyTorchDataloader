import time
import torch
from torch.utils.data import DataLoader
from dataset_loader import DiskDataset

DATASET_PATH = "dataset"
BATCH_SIZE = 64
WORKERS = [1, 2, 4, 8]


def run_benchmark(num_workers):

    dataset = DiskDataset(DATASET_PATH)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=num_workers,
        shuffle=False
    )

    iterator = iter(loader)

    for _ in range(5):
        next(iterator)

    start = time.time()

    total_samples = 0

    for batch in loader:
        total_samples += batch.shape[0]

    end = time.time()

    epoch_time = end - start
    throughput = total_samples / epoch_time

    return epoch_time, throughput


def main():

    results = {}

    for workers in WORKERS:

        print(f"\nRunning benchmark with {workers} workers", flush=True)

        epoch_time, throughput = run_benchmark(workers)

        results[workers] = (epoch_time, throughput)

        print(f"Epoch time: {epoch_time:.2f} sec")
        print(f"Throughput: {throughput:.2f} samples/sec")

    T1 = results[1][0]

    print("\nScaling Efficiency:")

    for workers in WORKERS:

        Tn = results[workers][0]

        efficiency = (T1 / (workers * Tn)) * 100

        print(f"{workers} workers → {efficiency:.2f}% efficiency")


if __name__ == "__main__":
    main()