# HCMT-AE — Archetypal Symbolism Research Prototype

Primary implementation: `src/hcmt_ae_v5.py`.

The current implementation is a research prototype; no claim of expert-validated semantic generation is made. Do not commit private training data, secrets, or unreviewed generated interpretations as ground-truth labels.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/hcmt_ae_v5.py --help
```

To run on Colab, install dependencies, mount Drive, upload `src/hcmt_ae_v5.py`, and call the script's `main([...])` entry point with the root path and desired flags.

## Project materials

- `src/hcmt_ae_v5.py`: combined HCMT-AE model, data ingestion, training, and reporting
- `docs/`: HCMT-AE model inception and D1–D6 delivery specification
- `scripts/check_syntax.sh`: minimal code syntax check
- `tests/test_source_syntax.py`: minimal automated sanity test

## Training data

The approved corpus must be supplied outside the Git repository. Recursive scanning is supported in the model; expert-reviewed examples must be clearly distinguished from generated suggestions.

## Reproducibility

Record the code revision, dataset manifest/hash, configuration, seed, UTC run inception, first optimizer update, training log, and checkpoint hash. `requirements.txt` is a dependency declaration, **not** a full immutable lockfile; freeze a tested Colab/Linux environment before a reproducible production run.
