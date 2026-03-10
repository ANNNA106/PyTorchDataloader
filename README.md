
This repository contains the implementation for the PyTorch DataLoader I/O microbenchmark.

Follow the steps below to reproduce the results on a clean system.

---

## 1. Environment Setup

Create a Python virtual environment:

```bash
python3 -m venv venv
```

Activate the environment.

macOS / Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 2. Generate Dataset

Run the dataset generation script:

```bash
python datagen.py
```

This will create the synthetic dataset in the `dataset/` directory.

---

## 3. Run Benchmark

Execute the benchmark script:

```bash
python benchmark.py
```

This runs the PyTorch DataLoader benchmark with the following configurations:

```
num_workers = 1, 2, 4, 8
```

The script prints:

- total iteration time
- samples per second
- scaling efficiency

---

## 4. Expected Output

The benchmark should print results similar to:

```
Running benchmark with 1 workers
Epoch time: ...

Running benchmark with 2 workers
Epoch time: ...

Running benchmark with 4 workers
Epoch time: ...

Running benchmark with 8 workers
Epoch time: ...
```

---

## 5. Reproducing Results

To reproduce the full experiment from scratch:

```bash
pip install -r requirements.txt
python datagen.py
python benchmark.py
```