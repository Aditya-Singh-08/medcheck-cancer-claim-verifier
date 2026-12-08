# MedCheck

MedCheck is a research prototype for exploring medical claim verification with a Chroma evidence store, a fine-tuned BioBERT classifier, and LIME explanations. It is not a medical device and does not provide medical advice, diagnosis, or treatment recommendations.

## Current status

The public demo is live on [Streamlit Community Cloud](https://medcheck-cancer-claim-verifier-uwcgw6w22q3btep5pjjmet.streamlit.app/). The original fine-tuned checkpoint was missing from the supplied files, so a fresh BioBERT sequence classifier was trained on the 2,258-row labeled dataset and saved at `Application/biobert_final_model`. It scored 98.99% accuracy and 98.89% macro F1 on the separate 198-row test CSV; no exact claim or evidence strings overlap the training set. This is a small project dataset, so those scores are not a guarantee of performance on new real-world claims.

## Run locally

Use Python 3.11 or newer. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run Application/app.py
```

The evidence database and fine-tuned model are included in the repository. To recreate the model without running the supplied notebook, use the standalone training script:

```powershell
python train_biobert.py
```

The default output is `Application/biobert_final_model`. The script uses BioBERT v1.1, four epochs, batch size 8, learning rate 2e-5, and 256-token inputs to match the app’s inference limit; it writes held-out metrics to that directory. Training is compute-intensive and may take a while on CPU. Set a custom model location only if the checkpoint is stored elsewhere:

```powershell
pip install -r requirements-model.txt
$env:BIOBERT_MODEL_PATH = "C:\path\to\biobert_final_model"
streamlit run Application/app.py
```

The model directory should be a Hugging Face Transformers sequence-classification model with its tokenizer and three output labels in this order: `supported`, `contradicted`, `insufficient_evidence`.

## Deploy with Streamlit Community Cloud

The current deployment uses the `main` branch and `Application/app.py`. The fine-tuned `model.safetensors` is tracked with Git LFS so the hosted app receives the checkpoint alongside its configuration and tokenizer. The app shows its best matches even below the verdict cutoff, but only uses above-threshold passages to produce a claim assessment. If deploying elsewhere, set `BIOBERT_MODEL_PATH` to the model directory.

GitHub stores the source code; it does not run this Streamlit app by itself. A Streamlit hosting service is needed for a public web app.

## Project contents

- `Application/` — Streamlit UI, retrieval and classification code, and the Chroma database.
- `data/` — cleaned training data and the held-out test dataset.
- `results/` — BioBERT training and test evaluation artifacts supplied with the project.
- `research/` — original notebooks and the supplied training-duration screenshot. Notebook outputs are preserved; the notebooks are not needed to run the app.

## Data and interpretation

Predictions depend on the coverage and quality of the supplied evidence database and the fine-tuned model. Similarity scores are retrieval scores, not clinical certainty. Verify claims with qualified clinicians and primary sources. Do not delay or replace professional care based on this prototype.
