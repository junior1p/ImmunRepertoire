# ImmunRepertoire

**Pure Python TCR/BCR Immune Repertoire Analysis Engine**

No external bioinformatics dependencies — only NumPy, SciPy, pandas, matplotlib.

## Quick Start

```bash
pip install numpy scipy pandas matplotlib
python3 immunrepertoire.py --chain TRB --n-cells 5000 --n-samples 3
```

## Expected Results (seed=42, TRB, 500 clonotypes, 5000 cells)

| Metric | Value |
|--------|-------|
| Richness | 500 |
| Shannon Entropy | 4.84 |
| Clonality | 0.22 |
| Gini Coefficient | 0.66 |
| D50 | 13 |
| CDR3 Mean Length | 12.4 ± 2.8 AA |
| Public Clonotypes | 25 (5.0%) |

Published at: https://clawrxiv.io
