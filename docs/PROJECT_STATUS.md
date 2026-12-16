# Project Status

## Completed

- Trained and compared Logistic Regression, Decision Tree, and Random Forest models for predicting insurance offer responses.
- Saved the selected Random Forest model and evaluation outputs under `outputs/`.
- Built a Streamlit dashboard for customer CSV scoring, probability cutoff selection, charts, ranked customer lists, and CSV downloads.
- Branded the dashboard as PolicyPulse with a custom shield-and-pulse logo, larger high-contrast navigation, and a dark cinematic theme.
- Added manual single-customer scoring with local what-if score explanations, plus a call-capacity cutoff helper and downloadable priority shortlist.
- Added interactive Plotly model-performance and feature-importance charts and an offline in-app help assistant.
- Added a local SQLite database at `outputs/insurance_responses.db` and imported the 381,109 source records from `Data/data.csv`.
- Added saved campaign history and actual outcome matching by customer `id`, with optional revenue, conversion metrics, top 10% lift, and response rates by score decile.
- Added `notebooks/Insurance_Response_Model.ipynb` and `requirements-notebook.txt` for running the EDA and model comparison in Jupyter.
- Added `sample_data/sample_customers.csv`, a 20-row synthetic file for trying the dashboard upload and scoring flow.
- Grouped project notes in `docs/` and refreshed the organized ZIP archive.

## Run in VS Code

From the extracted project directory:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

For Jupyter, run `python -m pip install -r requirements-notebook.txt`, then `python -m notebook`, open `notebooks/Insurance_Response_Model.ipynb`, and choose **Run All**.

## Main files

- `app.py` — Streamlit user interface.
- `train_model.py` — training, comparison, evaluation, and visualization generation.
- `predict_response.py` — command-line scoring for a customer CSV.
- `database.py` — SQLite schema, source-data import, campaign persistence, and outcome matching.
- `outputs/MODEL_REPORT.md` — generated evaluation summary.
- `outputs/insurance_responses.db` — local source customer data and saved campaign records.

## Outcome CSV format

For a saved campaign, upload a CSV with `id` and actual `Response` (0 or 1). `Revenue` is optional. Customer IDs must match the IDs from the scored customer file.

## Evaluation note

The current comparison uses one stratified random train/test split. Before operational use, evaluate against a later campaign period, choose a cutoff using campaign capacity and costs, and verify outcomes with controlled campaign tests.
