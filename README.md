# CENG 463 – Machine Learning: Take-Home Midterm

Zümra Aynurlu – 310201053

## Contents
- `notebooks/` – code (run in order): `01_data_prep`, `02_classification`, `03_regression`, `04_trees`, `05_model_selection`; shared modules `config.py`, `preprocessing.py`; `make_report_assets.py` (builds report tables/figures)
- `results/tables/`, `results/figures/` – all saved results; `results/frozen_config.json` – frozen Q5 selection rule
- `report/` – LaTeX source (`main.tex`) and compiled PDF
- `notes.md` – working notes; `llm_log.md` – LLM usage log
- `requirements.txt` – Python packages

## Reproduce
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
# run the notebooks in order: 01 -> 02 -> 03 -> 04 -> 05
python make_report_assets.py       # regenerates report/tables, report/figures, report/environment.tex
```
- Random seed: 42 (`notebooks/config.py`).
- Datasets are downloaded automatically: Adult Income (OpenML, version 2) and California Housing (scikit-learn).
- `data/` and `results/models/` are not in the repository (size); they are re-created by the notebooks.
- The final-test cells (Q3 cell 5, Q5 cell 5) were run only once, after all choices were frozen.
