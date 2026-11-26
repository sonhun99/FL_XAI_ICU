# FL_XAI_ICU

**Scientific Reports (2026)** · [Read the open-access paper](https://www.nature.com/articles/s41598-026-79688-4)

Research code for *Preserving Explainability in Federated Learning for Clinical Decision-Making: SHAP Explainability Consistency Analysis of ICU Mortality Prediction Models* by Byounghoon Son and Jong-Moon Chung.

## Start here

**Run experiments from the repository root using [`run_experiment.py`](run_experiment.py).**
The paper settings are in [`configs/paper.json`](configs/paper.json).

1. [Set up the Ubuntu environment](#installation-on-ubuntu).
2. [Prepare the datasets and TabPFN weights](#data-and-model-weights).
3. [Run the study](#run-the-study). Results are written to `experiments/`.

After installation, try this command to see what will run before preparing the data:

```bash
python run_experiment.py --config configs/paper.json --plan
```

The plan command lists the experiments without reading patient records or training models.
If you want to inspect the implementation, `revision/` contains the analysis code, `sql/` contains the extraction queries, and `tests/` contains the verification suite.

## Installation on Ubuntu

Install Conda and ensure the system provides the PostgreSQL client library (libpq) if you will use SQL extraction. Run from the repository root:

```bash
bash setup_ubuntu.sh fl_xai_icu
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fl_xai_icu
```

The installer uses Python 3.10.20 and PyTorch 2.5.1 with CUDA 12.1. The original experiments used two NVIDIA RTX A6000 GPUs. The launcher checks available GPU memory before starting TabPFN jobs.

## Data and model weights

1. Obtain authorized access to [MIMIC-III 1.4](https://physionet.org/content/mimiciii/1.4/), [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/), and [eICU 2.0](https://physionet.org/content/eicu-crd/2.0/).
2. For extraction, load the datasets into PostgreSQL databases named `mimic`, `mimiciv`, and `eicu`. Prepare the schemas referenced by the SQL, including `mimiciii.icustay_detail` and the `mimiciv_derived` tables used by the audit. The extraction joins and source mappings are in `revision/sql_builder.py`. `revision/database.py` defines the audit and local connection settings. Copy `.env.example` to `.env` and enter your local credentials.
3. Obtain the corresponding [Prior Labs TabPFN v2 classifier checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) under its terms and save it as `checkpoints/tabpfn-v2-classifier.ckpt`. Compare `sha256sum checkpoints/tabpfn-v2-classifier.ckpt` against the recorded SHA-256 below before attempting to reproduce the paper run.

```text
f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f
```

Clinical datasets, extracted patient records, and model weights are obtained separately. The repository license applies to this repository's source code.

## Run the study

On a machine with the configured PostgreSQL databases, prepare and verify the inputs first.

```bash
python run_experiment.py --config configs/paper.json --stage inputs
```

The command reports the verified bundle directory. If you already have a bundle prepared by this code, use that directory in the command below. The directory must contain `bundle_manifest.json` and the audited files named in it.

```bash
python run_experiment.py --config configs/paper.json --csv-bundle /path/to/verified-bundle --no-sql
```

Run metadata, checkpoints, and outputs are written under `experiments/`. For a compatible interrupted run, repeat the same command or pass `--resume RUN_ID`. The runner also produces supplementary and exploratory comparisons. The manuscript identifies the primary comparisons and reported sensitivity analyses.

## Local checks

```bash
python -m unittest discover -s tests
python run_experiment.py --profile smoke --fixture --no-sql --plan
```

The fixture uses synthetic data and a lightweight teacher for pipeline checks. A fixture plan does not reproduce clinical results.

## Citation

If you use this code in your research, please cite the paper:

Son, B. & Chung, J.-M. Preserving explainability in federated learning for clinical decision-making: SHAP explainability consistency analysis of ICU mortality prediction models. *Scientific Reports* (2026). [https://doi.org/10.1038/s41598-026-79688-4](https://doi.org/10.1038/s41598-026-79688-4)

```bibtex
@article{son2026flxaicu,
  author  = {Son, Byounghoon and Chung, Jong-Moon},
  title   = {Preserving explainability in federated learning for clinical decision-making: {SHAP} explainability consistency analysis of {ICU} mortality prediction models},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-79688-4},
  url     = {https://doi.org/10.1038/s41598-026-79688-4}
}
```

## License

[Apache License 2.0](LICENSE). See the dataset and checkpoint providers for their separate terms.
