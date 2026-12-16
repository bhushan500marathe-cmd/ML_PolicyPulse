# Insurance Policy Offer Response Model

[![Open the live PolicyPulse app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mlpolicypulse-9wt5zamfp8xcgsnndtwy4w.streamlit.app/)

**Live app:** [Open PolicyPulse](https://mlpolicypulse-9wt5zamfp8xcgsnndtwy4w.streamlit.app/)

This project predicts whether a customer will accept an insurance policy offer (`Response` = 1) from customer, vehicle, premium, policy channel, and tenure characteristics.

## Project layout

```text
Insurance_Response_Project/
├── Data/                 Source dataset
├── outputs/              Trained models, metrics, charts, and SQLite database
├── notebooks/            Jupyter analysis notebook
├── sample_data/          Synthetic CSV for dashboard practice
├── docs/                 Project status and notes
├── app.py                Streamlit dashboard
├── train_model.py        Model training and comparison
├── predict_response.py   Command-line scoring
└── database.py           SQLite database functions
```

## Run

From this folder:

```powershell
python -m pip install -r requirements.txt
python train_model.py
```

The input dataset is `Data/data.csv`. To use a different CSV or output directory:

```powershell
python train_model.py --data path/to/data.csv --output path/to/output
```

For a quick dashboard demo, upload `sample_data/sample_customers.csv`. It contains 20 synthetic customer records and no response labels.

## Run in Jupyter Notebook

Install the project and Jupyter dependencies, then start Jupyter from this folder:

```powershell
python -m pip install -r requirements-notebook.txt
python -m notebook
```

Open `notebooks/Insurance_Response_Model.ipynb` and choose **Run All**. The notebook uses the shared CSV and saves the selected model and metrics under `outputs/`.

To score new customer records after training, include the customer feature columns (the `id` column is optional; `Response` is ignored if present):

```powershell
python predict_response.py path/to/new_customers.csv --output outputs/scored_customers.csv --threshold 0.5
```

The score file includes `response_probability` and `predicted_response`. Choose the cutoff for the available campaign capacity and the costs of false positives and missed buyers.

## User interface

Launch the interactive Streamlit interface from this folder:

```powershell
python -m streamlit run app.py
```

The PolicyPulse dashboard includes a cinematic dark interface, insurance offer scoring, campaign history, interactive Plotly model-performance and feature-importance charts, and a built-in app help assistant. Use **Customer list** to score a CSV or **Single customer** to enter one customer profile manually. The home screen offers a sample CSV download. Batch results include the customers above your cutoff and an estimated total of offer acceptances, calculated by adding individual response probabilities. The model estimates whether each customer accepts the insurance offer (`Response` = 1) or does not accept it (`Response` = 0). The help assistant answers common questions about these app features without sending chat messages to an external service. For batch scoring, set a call capacity to get a recommended cutoff and download a capacity-sized shortlist. The “Why this score?” panel shows one-feature-at-a-time what-if comparisons against typical source-data values; these show model sensitivity, not cause and effect.

## Deploy on Streamlit Community Cloud

See [docs/STREAMLIT_CLOUD_DEPLOYMENT.md](docs/STREAMLIT_CLOUD_DEPLOYMENT.md) for deployment steps and the files the hosted app requires. Customer data, campaign databases, and Power BI files are excluded from Git by `.gitignore`. The trained model artifact is also excluded by default; review its sharing implications before making it available to a hosted app.

## Local database

The app uses SQLite, which requires no separate database server. On first launch it imports the original `Data/data.csv` customer records into `outputs/insurance_responses.db`. Use **Save campaign to database** after scoring to store each campaign run and its customer probabilities. In **Campaign history**, download the selected campaign's outcome template, fill `Response` (1 = accepted, 0 = did not accept) only for customers whose outreach result is known, and optionally enter non-negative `Revenue`. Blank responses are ignored so outcomes can be imported incrementally; IDs must match the saved campaign. The app reports conversion, accuracy/precision/recall/F1, Brier score, ROC-AUC/PR-AUC when both outcomes exist, top-decile lift, predicted-vs-actual response by score band, and a confusion matrix at the campaign cutoff. Partial results describe only the customers with known outcomes and may not represent the whole campaign if only selected customers were contacted. The history tab lets you review and download saved runs. The database contains customer-level information, so keep the local database file access limited to authorized users.

## Deliverables

The script compares Logistic Regression, Decision Tree, and Random Forest on a stratified held-out test set and writes metrics, figures, a fitted model, and an automatically generated interpretation report into `outputs/`. See `outputs/MODEL_REPORT.md` after running the script.

The default prediction threshold is 0.5 for comparability. The report discusses precision/recall tradeoffs and recommends selecting an operating threshold based on campaign capacity and business costs. Channel and feature relationships are predictive/descriptive, not causal.
