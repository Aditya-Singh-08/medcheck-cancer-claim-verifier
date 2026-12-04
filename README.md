# MedCheck

MedCheck is a research prototype for exploring medical claim verification with a Chroma evidence store, a fine-tuned BioBERT classifier, and LIME explanations. It is not a medical device and does not provide medical advice, diagnosis, or treatment recommendations.

## Current status

The public demo is live on [Streamlit Community Cloud](https://medcheck-cancer-claim-verifier-uwcgw6w22q3btep5pjjmet.streamlit.app/). The repository contains the Streamlit application, its Chroma retrieval database, source datasets, evaluation outputs, and the original training notebooks. The fine-tuned `biobert_final_model` weights are not present in the supplied files. The app therefore starts in evidence-search mode and deliberately does not produce a verdict until those model files are provided.

## Run locally

Use Python 3.11 or newer. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run Application/app.py
```

The evidence database is included at `Application/chroma_db`. If the model is available, install the optional model dependencies and point `BIOBERT_MODEL_PATH` at its directory:

```powershell
pip install -r requirements-model.txt
$env:BIOBERT_MODEL_PATH = "C:\path\to\biobert_final_model"
streamlit run Application/app.py
```

The model directory should be a Hugging Face Transformers sequence-classification model with its tokenizer and three output labels in this order: `supported`, `contradicted`, `insufficient_evidence`.

## Deploy with Streamlit Community Cloud

The current deployment uses the `main` branch and `Application/app.py`. It can search the included evidence database without model weights. To enable classification, make the model files available to the app and configure `BIOBERT_MODEL_PATH` in the app's environment. Do not commit large model weights or credentials to GitHub.

GitHub stores the source code; it does not run this Streamlit app by itself. A Streamlit hosting service is needed for a public web app.

## Project contents

- `Application/` — Streamlit UI, retrieval and classification code, and the Chroma database.
- `data/` — cleaned training data and the held-out test dataset.
- `results/` — BioBERT training and test evaluation artifacts supplied with the project.
- `research/` — original notebooks and the supplied training-duration screenshot. Notebook outputs are preserved; the notebooks are not needed to run the app.

## Data and interpretation

Predictions depend on the coverage and quality of the supplied evidence database and the fine-tuned model. Similarity scores are retrieval scores, not clinical certainty. Verify claims with qualified clinicians and primary sources. Do not delay or replace professional care based on this prototype.
