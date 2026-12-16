# Deploy PolicyPulse on Streamlit Community Cloud

Streamlit Community Cloud can launch `app.py` from a GitHub repository. Keep the original customer CSV, SQLite database, and Power BI files out of the repository.

The root `requirements.txt` pins scikit-learn to `1.9.0`, the version used to save the committed model. Keep that version aligned if the model is retrained; scikit-learn does not support loading pickled models across different library versions.

## Before deployment

The app needs these files at startup:

- `outputs/best_model.joblib` — the fitted response prediction model (included for deployment)
- `outputs/model_metrics.csv` — aggregate evaluation metrics for Model overview
- `outputs/feature_importance.csv` — aggregate feature importance for Model overview

The two CSV reports contain aggregate model results. The fitted model was trained from the project dataset. It is included for deployment with the user's approval; the original customer CSV and campaign database remain excluded. Anyone with access to the repository can download the model artifact.

The original training dataset is not included. The synthetic `sample_data/sample_customers.csv` is for trying the scoring interface after a model is available; it does not contain training labels.

## Deploy

1. Push the reviewed project files to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Choose **Create app**, select the repository and `main` branch, and set the app file to `app.py`.
4. Deploy. Streamlit Cloud installs packages listed in the root `requirements.txt`.
5. Open the provided `streamlit.app` URL and try **Single customer** or upload the synthetic sample CSV.

If the model file is not present, the app will show a startup message instead of scoring customers. Do not commit real customer CSVs or a campaign database to fix this; first decide on a safe way to provide the trained model to the hosted app.

## Privacy checklist

- Keep `Data/`, `docs/Data/`, and `outputs/` customer databases ignored.
- The model artifact is included for deployment; do not include source customer records or campaign databases.
- Keep `*.db`, `*.pbix`, `*.zip`, and local credential files ignored.
- Review every staged file with `git status` before pushing.
- A public repository makes its code and any included model artifact available to everyone.
