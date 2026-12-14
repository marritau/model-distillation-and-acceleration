# Distillation and Acceleration of SASRec

Course project on accelerating a sequential recommendation model for low-latency
CPU inference. The project uses SASRec on the KuaiRec short-video interaction
dataset and follows one continuous experimental line across three assignments:

1. profile the FP32 baseline and identify bottlenecks;
2. distill a compact student model from a larger teacher;
3. combine architectural compression, sequence truncation, and INT8
   quantization into a production-oriented acceleration strategy.

The current teacher and all student runs are trained locally on CPU. Final
latency, memory, and model-size measurements use the same local CPU under a
fixed benchmark protocol; the scripts also accept a CUDA device for future
larger experiments.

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

## Homework 2

The second assignment implements offline knowledge distillation from the fixed
HW1 teacher into a smaller SASRec student. A plain student with exactly the same
architecture, seed, data, and five-epoch training budget is retained as the
control experiment.

- [Homework 2 report](docs/hw2_report.md)
- [Plain student configuration](configs/hw2_student_plain.json)
- [Distilled student configuration](configs/hw2_student_kd.json)
- [Plain student summary](results/metrics/hw2_student_plain.json)
- [Distilled student summary](results/metrics/hw2_student_kd.json)
- [HW2 comparison](results/metrics/hw2_comparison.json)

Final HW2 results aggregate seeds 42, 43, and 44. KD uses one positive and 32
shared negative candidates per sequence.

## Homework 3

The third assignment turns the previous experiments into a measurable CPU
deployment strategy. It evaluates sequence truncation, magnitude pruning, and
INT8 post-training quantization, then selects the smallest configuration that
meets latency, memory, size, and ranking-quality constraints.

- [Homework 3 report](docs/hw3_project_report.md)
- [Strategy configuration](configs/hw3_strategy.json)
- [HW3 comparison](results/metrics/hw3_comparison.json)

The selected model combines a 50-event history with dynamic INT8 Linear layers
and weight-only quantized Embeddings. No retraining of the HW2 checkpoint is
required.

The HW1 teacher checkpoint is reused and is not retrained. Run the new HW2
experiments with:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_student `
  --config configs\hw2_student_plain.json `
  --output-dir checkpoints\hw2_student_plain

.\.venv\Scripts\python.exe -m scripts.train_student `
  --config configs\hw2_student_kd.json `
  --teacher-checkpoint checkpoints\hw1_teacher\best.pt `
  --output-dir checkpoints\hw2_student_kd
```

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
