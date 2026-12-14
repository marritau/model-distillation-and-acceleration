# Data

The project uses KuaiRec 2.0. Download the official `KuaiRec.zip` archive from
<https://zenodo.org/records/18164998> and extract it under `data/raw/`.

Expected source file:

```text
data/raw/KuaiRec 2.0/data/big_matrix.csv
```

Create the processed sequence store with:

```powershell
.\.venv\Scripts\python.exe -m scripts.preprocess_data `
  --input "data\raw\KuaiRec 2.0\data\big_matrix.csv" `
  --output-dir data\processed `
  --min-history 5
```

Raw and processed data are intentionally excluded from Git. The preprocessing
script records the source SHA-256 digest and all split rules in
`data/processed/metadata.json`; the corresponding small metadata record is
version-controlled as `data/metadata.json`.
