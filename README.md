# Distillation and Acceleration of SASRec

Course project on accelerating a sequential recommendation model for low-latency
CPU inference. The project uses SASRec on the KuaiRec short-video interaction
dataset and follows one continuous experimental line across three assignments:

1. profile the FP32 baseline and identify bottlenecks;
2. distill a compact student model from a larger teacher;
3. combine architectural compression, sequence truncation, and INT8
   quantization into a production-oriented acceleration strategy.

Training is performed on a Kaggle GPU. Final latency, memory, and model-size
measurements are performed on the same local CPU under a fixed benchmark
protocol.

## Homework 1

The first assignment is complete. It includes a leakage-safe KuaiRec
preprocessing pipeline, a trained FP32 SASRec baseline, ranking-quality
evaluation, CPU profiling, a latency benchmark matrix, and an engineering
analysis of acceleration options.

- [Homework 1 report](docs/hw1_report.md)
- [Baseline configuration](configs/hw1_baseline.json)
- [Training summary](results/metrics/hw1_teacher.json)
- [CPU benchmark](results/benchmarks/hw1_cpu.json)
- [Profiler summary](results/profiles/hw1_operator_summary.json)

Reproduce the local pipeline from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.preprocess_data `
  --input "data\raw\KuaiRec 2.0\data\big_matrix.csv"
.\.venv\Scripts\python.exe -m scripts.train_teacher
```

## Planned repository layout

```text
.
|-- README.md
|-- requirements.txt
|-- pyproject.toml
|-- configs/
|-- data/
|-- docs/
|   |-- hw1_report.md
|   |-- hw2_report.md
|   `-- hw3_project_report.md
|-- notebooks/
|-- scripts/
|-- src/
|-- tests/
`-- results/
```

Generated datasets, checkpoints, and large profiler traces will not be stored
in Git. Reproducible download and preprocessing scripts will be provided
instead.
