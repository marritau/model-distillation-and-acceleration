# Results

This directory contains small, version-controlled result summaries used in the
reports. Raw datasets, checkpoints, and large Chrome profiler traces are not
committed.

- `metrics/hw1_teacher.json`: training history and sampled-ranking quality.
- `benchmarks/hw1_cpu.json`: complete CPU latency matrix.
- `benchmarks/hw1_cpu.csv`: tabular export of the same matrix.
- `benchmarks/hw1_memory.json`: focused working-set measurement.
- `profiles/hw1_operator_summary.json`: top CPU operators.
- `profiles/hw1_operator_table.txt`: readable PyTorch profiler table.
- `metrics/hw2_student_plain.json`: plain-student training and evaluation.
- `metrics/hw2_student_kd.json`: distilled-student training and evaluation.
- `metrics/hw2_comparison.json`: frozen teacher/plain/KD comparison.
- `benchmarks/hw2_student_plain_cpu.json`: plain-student CPU benchmark.
- `benchmarks/hw2_student_kd_cpu.json`: distilled-student CPU benchmark.
- `metrics/hw2_student_{plain,kd}_seed{42,43,44}.json`: multi-seed runs.
- `benchmarks/hw1_cpu.json`: corrected teacher benchmark using the same
  100-warm-up/500-iteration protocol as HW2.
- `metrics/hw3_*.json`: per-variant quality, latency, memory, and state size for
  sequence truncation, pruning, and INT8 experiments.
- `metrics/hw3_comparison.json`: decision summary and final HW3 configuration.
