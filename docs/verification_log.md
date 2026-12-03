# Verification Log`r`n`r`nRecord exact commands and actual outputs here. Do not claim checks passed until they have been run.

## Synthetic data generator

Command, run from the repository root:

```powershell
.\.venv\Scripts\python.exe data/generate_data.py
```

Observed output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

The supplied generator was copied from the capstone document unchanged. It created the six CSV files and two JSON files described in the brief under `data/`.
