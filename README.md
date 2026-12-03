# Does a 3D CT Reasoning VLM See a Beating Heart?

Code for the ViLaMA 2026 (ICVGIP 2026 workshop) paper
**"Does a 3D CT Reasoning VLM See a Beating Heart? Probing NV-Reason-CT for Myocardial Infarction on Cine Cardiac Sequences."**

We probe [NVIDIA NV-Reason-CT](https://huggingface.co/nvidia/NV-Reason-CT), a 3D CT reasoning VLM, zero-shot for prior myocardial infarction (MI) on the ACDC cardiac MRI benchmark, and compare it with training-free functional baselines (ejection fraction and segmental wall thickening).

## Pipeline

1. **Functional graphs** (`scripts/make_cine.py`): EF, ED–ES blood-pool area, per-sector systolic wall thickening and an 18-segment bullseye for each subject.
2. **VLM inputs** (`scripts/vlm_reason.py`): ED and ES volumes, and a *cine-as-volume* input (mid-ventricular slice linearly interpolated from ED to ES and stacked along the third axis), mapped to pseudo-HU.
3. **Zero-shot querying**: a binary Yes/No prompt and a reasoning prompt (`configs/prompts.yaml`).
4. **Evaluation** (`scripts/evaluate.py`): balanced accuracy, F1, AUROC, yes-rate and unparsable rate.
5. **Figures** (`scripts/figure.py`).

## Repository structure

```
configs/prompts.yaml     # the two prompts used in the paper
scripts/
  common.py              # ACDC loading (ED/ES .h5) and helpers
  make_cine.py           # functional graphs + metrics.csv
  vlm_reason.py          # NV-Reason-CT inference
  evaluate.py            # results table (csv + LaTeX)
  figure.py              # paper figures
requirements.txt
run_all.sh               # full pipeline
```

## Setup

Please install PyTorch 2.14.1 (CUDA 13.0) and Transformers 5.23.0.

```bash
git clone https://github.com/<your-username>/cardiac-vlm-probe.git
cd cardiac-vlm-probe
pip install -r requirements.txt
```

On ARM machines (e.g. DGX Spark), use NVIDIA's NGC PyTorch container instead of installing PyTorch with pip.

## Data

We use the ACDC training set (Bernard et al., IEEE TMI 2018), in a preprocessed release that contains only the ED and ES frames of each study:
<https://www.kaggle.com/datasets/anhoangvo/acdc-dataset/data>

Place it at `data/ACDC/` (with `ACDC_training_volumes/` inside). We use the 20 MINF and 20 NOR subjects. The dataset is not redistributed here.

## Run

```bash
bash run_all.sh
```

This produces `outputs/cine/` (graphs, `metrics.csv`), `outputs/vlm/responses.jsonl` (all model answers) and `outputs/results/table.{csv,tex}`. The VLM step takes about 25 min for 240 queries on a DGX Spark.

## Results

| Method | BA | F1 | Yes-rate |
|---|---|---|---|
| EF < 45% (expert segmentations) | 1.000 | 1.000 | – |
| Min. thickening < 0.15 | 0.625 | 0.727 | – |
| NV-Reason-CT (ED) | 0.525 | 0.678 | 0.975 |
| NV-Reason-CT (ES) | 0.525 | 0.678 | 0.975 |
| NV-Reason-CT (cine-as-volume) | 0.475 | 0.632 | 0.925 |

Used zero-shot, the model answers at chance level with a strong "Yes" bias.

## Paper

This repository accompanies our paper accepted at the First Workshop on Vision Language Models and Applications (ViLaMA 2026), held with ICVGIP 2026. Citation details will be added upon publication.

## License

Code: MIT (see `LICENSE`). NV-Reason-CT is released by NVIDIA under its own licence; ACDC is subject to its own terms of use.
