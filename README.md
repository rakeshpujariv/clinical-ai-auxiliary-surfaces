# Auxiliary surfaces of clinical AI pipelines: simulation code

Code, random seeds and result files for the article "The Auxiliary Surfaces of Clinical Artificial Intelligence Pipelines: Treating Observability and Error Handling as Regulated Data Paths".

All data are synthetic. No real patient data is used or included.

## Files

| File | What it does |
|---|---|
| `testbed.py` | Simulated laboratory-extraction pipeline with five auxiliary surfaces (trace exporter, error log, debug log, evaluation capture, prompt-debugging store); configurations C0, C1, C2, C2R; primary seed 20261205 |
| `multi_seed.py` | Runs 10 seeds of 1,000 notes and adds the learned-redaction configurations C1L and C2L (Microsoft Presidio 2.2.366, spaCy 3.8 `en_core_web_sm`) |
| `ci_gate.py` | Rule-based continuous-integration gate tested on 40 seeded code changes; content-sampling experiment |
| `results_*.json` | Result files reported in the article |

## Reproduce

```bash
pip install presidio-analyzer==2.2.366 presidio-anonymizer spacy==3.8.18
python -m spacy download en_core_web_sm
python testbed.py
python ci_gate.py
python multi_seed.py
```

## Reproducibility check

On 16 December 2026 all three scripts were re-run from this package and every result file was reproduced byte-for-byte: `results_exposure.json`, `results_ci_sampling.json` and `results_multiseed.json` (Python 3, presidio-analyzer 2.2.366, spaCy 3.8.18, en_core_web_sm 3.8.0).

## License

MIT
