# FinRoute AI

**CODVEDA Level 2 – Task 2: Natural Language Processing (NLP) – Text Classification**

FinRoute AI is an NLP classification project that predicts the financial product category associated with a consumer complaint narrative. It uses public Consumer Financial Protection Bureau (CFPB) complaint data and compares classical machine-learning models with a fine-tuned DistilBERT classifier. A Streamlit interface and FastAPI service expose the saved classifier for inference.

The project focuses on **model development, evaluation, and reusable prediction interfaces**.

## 1. Objective

Given a consumer complaint narrative, predict one of 11 CFPB `Product` categories. The intended use is to support complaint triage and routing; predictions should be treated as decision support rather than as an automatic final decision.

## 2. Dataset and split methodology

- Source: CFPB public Consumer Complaint Database export used in this project (`CCDB_Export_21_August_2026.csv`).
- Modeling dataset: **121,114 complaint records** across **11 Product categories**.
- The modeling data contains **108,902 canonical narrative groups**.
- The V3 partitions were created with `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`: fold 0 for validation, fold 1 for test, and folds 2–9 for training.
- Partition sizes: **96,890 training**, **12,112 validation**, and **12,112 test** records.
- Similarity components were defined using word-trigram shingle hashes with Jaccard similarity of 1.00. This is the project’s grouping criterion; it should not be described as literal character-level equality.
- An independent saved-split audit checked source-row conservation, Product distributions, component and narrative separation, and exact complete-row overlap. The recorded cross-partition overlap counts were zero.
- The test split was kept out of training and validation-based model selection. It was evaluated once after the candidate model was selected.

The split files are expected at:

```text
data/processed/splits_v3/train.csv
data/processed/splits_v3/validation.csv
data/processed/splits_v3/test.csv
```

## 3. Text preprocessing and representation

The shared text-cleaning pipeline normalizes Unicode, unescapes HTML entities, removes standalone repeated-`x` redaction markers, collapses whitespace, and lowercases text. It preserves numbers, punctuation, negation, and financial terminology.

The classical-model pipeline uses word-level TF-IDF with:

- `max_features=300000`
- `min_df=3`
- `ngram_range=(1, 2)`
- the vectorizer fitted on training narratives only

The DistilBERT pipeline uses the pinned `distilbert/distilbert-base-uncased` tokenizer revision and a maximum sequence length of 512 tokens.

**Preprocessing decisions:** The selected classical and DistilBERT pipelines use the baseline cleaner; stopword removal, stemming, and lemmatization are not applied to those final candidates. A separate validation-only comparison used the same TF-IDF settings with the existing SGD classifier. Stopword removal reached macro-F1 **0.77417** versus **0.76985** for the baseline (+0.00432); stemming reached 0.76714 and lemmatization 0.76897. This experiment did not use the test split and does not establish an improvement to the selected logistic-regression or DistilBERT models.

## 4. Models compared

Seven classical TF-IDF classifiers were trained and compared:

| Classical model | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 64.96% | 32.32% |
| Complement Naive Bayes | 77.04% | 60.45% |
| Logistic Regression (one-vs-rest) | 84.28% | **77.24%** |
| LinearSVC | **84.32%** | 76.80% |
| SGDClassifier | 84.11% | 76.99% |
| Random Forest | 74.88% | 66.30% |
| XGBoost | 77.27% | 68.44% |

Logistic Regression was the strongest classical candidate by validation macro-F1. DistilBERT was also trained as a contextual text-classification model and selected as the final candidate based on its higher validation macro-F1.

## 5. DistilBERT training configuration

- Base model: `distilbert/distilbert-base-uncased`
- Pinned revision: `12040accade4e8a0f71eabdb258fecc2e7e948be`
- Number of classes: 11
- Maximum token length: 512
- Training epochs requested: 3
- Learning rate: `2e-5`
- Weight decay: `0.01`
- Per-device training batch size: 6
- Gradient accumulation steps: 2 (effective batch size 12)
- Evaluation batch size: 8
- Balanced cross-entropy class weights calculated from training labels
- Validation macro-F1 used for checkpoint selection
- Random seed: 42

The saved fine-tuned model and tokenizer are stored at:

```text
models/transformer/distilbert_product_classifier_v3/
```

### Cloud training and local serving

The specialized, audited V3 scripts remain available under `scripts/`. For a
standalone cloud run, `src/train.py` accepts a CSV containing `Consumer complaint
narrative` and `Product` columns (or `text` and `label`). It makes a stratified
train/validation split from the supplied data; provide the V3 **training
partition** rather than the held-out test data. Validation logit offsets and the
top-two routing threshold are fitted with the shared calibration utilities.
The output directory is a complete inference bundle containing the model,
tokenizer, `label_mapping.json`, and `calibrated_report.json`.

```powershell
python -m src.train `
  --data_path .\data\processed\splits_v3\train.csv `
  --output_dir .\models\latest `
  --epochs 3 `
  --batch_size 4 `
  --model_name distilbert/distilbert-base-uncased
```

The trainer uses CUDA and fp16 when CUDA is available, otherwise CPU and full
precision. Gradient accumulation defaults to 2 and can be changed with
`--gradient_accumulation_steps`. See
[`notebooks/colab_train.ipynb`](./notebooks/colab_train.ipynb) for the Google
Colab/Drive workflow. Existing specialized V3 training and calibration scripts
are not modified or invoked by this standalone entrypoint.

For local inference, place the completed bundle in `models/latest` or set
`MODEL_DIR` to its location. For example, in PowerShell:

```powershell
$env:MODEL_DIR = "D:\FinRoute_Models\v1"
python -m streamlit run app\app.py
```

The FastAPI service uses the same bundle and loads its predictor once during
application lifespan startup. It selects CUDA when available and falls back to
CPU; inference does not import the training entrypoint.

## 6. Validation results and final model selection

The selected DistilBERT model achieved the following validation results:

| Metric | Validation result |
|---|---:|
| Accuracy | 85.39% |
| Balanced accuracy | 78.89% |
| Macro precision | 78.66% |
| Macro recall | 78.89% |
| Macro-F1 | **78.66%** |
| Weighted-F1 | 85.41% |
| Top-2 accuracy | 94.64% |

Validation macro-F1 was higher than the best classical baseline (Logistic Regression, 77.24%), so DistilBERT was selected for the final test evaluation.

## 7. Final held-out test results

The selected saved DistilBERT model was evaluated on the held-out V3 test partition. The evaluation script loaded the saved fine-tuned model locally; it did not retrain or fine-tune the model. The test CSV SHA-256 was verified before and after evaluation.

| Metric | Final test result |
|---|---:|
| Test records | 12,112 |
| Accuracy | **85.58%** |
| Balanced accuracy | 79.63% |
| Macro precision | 80.06% |
| Macro recall | 79.63% |
| Macro-F1 | **79.57%** |
| Weighted precision | 85.77% |
| Weighted recall | 85.58% |
| Weighted-F1 | 85.62% |
| Top-2 accuracy | 94.30% |

### Per-category test F1

| Product category | F1-score | Support |
|---|---:|---:|
| Checking or savings account | 82.02% | 2,133 |
| Credit card | 84.36% | 2,039 |
| Credit reporting or other personal consumer reports | 81.54% | 486 |
| Debt collection | 92.34% | 4,010 |
| Debt or credit management | 59.02% | 110 |
| Money transfer, virtual currency, or money service | 74.48% | 981 |
| Mortgage | 94.01% | 777 |
| Payday loan, title loan, personal loan, or advance loan | 71.54% | 434 |
| Prepaid card | 58.22% | 147 |
| Student loan | 91.29% | 405 |
| Vehicle loan or lease | 86.44% | 590 |

The most challenging categories by test F1 were Prepaid card and Debt or credit management. Their relatively small test supports should be considered when interpreting these class-level results. The confusion matrix and class report are saved with the test evaluation artifacts.

## 8. Key output files

```text
outputs/experiments/v3/classical/       # Classical-model experiment results
outputs/experiments/v3/distilbert/
    validation.json                     # DistilBERT validation metrics
    validation_confusion.csv            # Validation confusion matrix
    test.json                           # Final held-out test report
    test_confusion.csv                  # Final held-out test confusion matrix
outputs/leakage_audit/                  # Independent split-audit reports
```

Important project scripts include:

```text
scripts/create_group_splits_v3.py
scripts/audit_saved_group_splits_v3_hashed.py
scripts/train_classical_v3.py
scripts/train_distilbert_v3.py
scripts/verify_distilbert_v3.py
scripts/evaluate_distilbert_v3_test.py
scripts/compare_preprocessing_v3.py
scripts/experiment_class_weights_v3.py
```

Reusable source modules are under `src/`, including text preprocessing, TF-IDF vectorization, DistilBERT tokenization/model loading, and evaluation metrics.

### Reusable DistilBERT inference

The local `src.inference` API loads the saved fine-tuned model and tokenizer without downloading or retraining, applies the shared narrative cleaner and saved validation calibration when available, and returns top-k probabilities with a confidence-margin routing decision. Model loading is lazy and thread-safe; `get_predictor()` shares a cached predictor. CPU is selected by default when CUDA is unavailable.

```python
from src.inference import predict

result = predict("I am having an issue with my credit card account.", top_k=3)
print(result["label"], result["top_k"], result["requires_review"])
```

For custom settings or efficient batch inference, use `get_predictor()` and its `predict_batch()` method. The factory reads non-empty `FINROUTE_MODEL_DIR` and `FINROUTE_CALIBRATION_REPORT` environment variables when corresponding arguments are omitted; explicit arguments take precedence. Pass `margin_threshold=0.3` to `get_predictor()` to override the automatic-routing threshold. Each batch result includes amortized `elapsed_ms`.

Run the Streamlit interface from the project root:

```powershell
python -m streamlit run app\app.py
```

The interface supports one-at-a-time analysis and CSV batch triage (UTF-8, up to
100 MB and 10,000 complaints per run). CSV rows are parsed incrementally and classified
in batches of 32. CSV columns for complaint text and an optional opaque complaint ID
can be selected before processing. Results can be downloaded as a CSV; the app does
not write uploaded complaints to a database. Large production workloads should use
an asynchronous worker rather than a synchronous Streamlit request.

## 9. Prediction API

The saved DistilBERT model is also available through a FastAPI service. At startup,
the service loads the model and tokenizer once and applies the logit offsets and
confidence-margin threshold from `calibrated_report.json` in the same model
bundle.

Install the project requirements and start the service from the project root:

```powershell
python -m pip install -r .\requirements.txt
$env:FINROUTE_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API key is required for every prediction endpoint and is supplied using the
`X-API-Key` request header. Keep it in a secret manager in deployed environments;
do not commit it or bake it into a container image. `GET /health` reports model
readiness. `POST /predict` accepts either one `text` or a batch of `texts` (up to
32 narratives), with optional `top_k` (1–11):

```json
{"text": "A debt collector keeps contacting me about a debt I already paid.", "top_k": 3}
```

Each result includes the calibrated label and confidence, top-k probabilities,
confidence margin, and ambiguity/escalation decision. Predictions below the
calibrated top-two margin threshold are flagged for human review; the API is
decision support and does not make final decisions.

### Bank backend integration

When a customer submits a complaint, the bank's backend can call the authenticated
integration endpoint. This is an API handoff, not a customer redirect and not a
direct connection to the bank's database. Send only the complaint text needed for
classification and an opaque complaint ID (not an account number or other customer
identifier):

```powershell
$body = '{"complaints":[{"complaint_id":"case-123","text":"A payment has not appeared in my account."}],"top_k":3}'
curl.exe -X POST http://127.0.0.1:8000/v1/complaints/classify `
  -H "X-API-Key: $env:FINROUTE_API_KEY" `
  -H "Content-Type: application/json" `
  -d $body
```

The request accepts 1–32 complaints. The response correlates predictions to the
opaque IDs and includes the suggested product queue, top matches, human-review
flag, and category-level staff actions. It does not echo complaint text, persist
complaint records, or execute the routing decision. The bank remains responsible
for storing the result, displaying it to staff, and applying its approved workflow.
Suggested actions are general triage prompts based only on the predicted product
category; they are not case-specific resolutions or financial/legal advice.

This repository provides the authenticated API contract and a local CSV pilot, but
does not include a live bank connector, a bank-owned staff queue, or a database
integration. A production partner must authorize the integration and call this
service from its backend over a private network or approved API gateway with TLS,
secret rotation, rate limits, audit controls, and an agreed data-retention policy.
If historical bulk processing is required, use an approved bank export or
bank-controlled API/event stream instead of granting direct production-database
access.

## 10. Environment and reproducibility

The completed experiments used Python 3.14.10, PyTorch 2.10.0+cu128, Transformers 5.22.2, CUDA 12.8, and an NVIDIA RTX 4050 Laptop GPU. The project includes `requirements.txt` and `requirements-lock.txt` for development and experiment dependencies, plus `requirements-deploy.txt` for the CPU-oriented container runtime.

Activate the project environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the automated tests and checks with:

```powershell
python -m unittest discover -s tests -v
```

### Docker

The default image target runs the FastAPI service; the optional `streamlit-ui`
target runs the interface. Both targets include the saved model and calibration
report, so build from the project root:

```powershell
docker build -t finroute-ai .
docker run --rm -p 8000:8000 --env FINROUTE_API_KEY finroute-ai

docker build --target streamlit-ui -t finroute-ai-ui .
docker run --rm -p 8501:8501 finroute-ai-ui
```

Set `FINROUTE_API_KEY` in the host environment before starting the API container.
For production, provide it through the deployment platform's secret manager.

Set `MODEL_DIR` to the model bundle directory when it is not `./models/latest`.
The older `FINROUTE_MODEL_DIR` and `FINROUTE_CALIBRATION_REPORT` environment
variables remain supported for existing deployments.

The final test evaluation can be reproduced in a separate controlled copy of the project after placing the required dataset splits and saved model artifacts in their expected paths. The evaluation script is:

```powershell
python .\scripts\evaluate_distilbert_v3_test.py
```

The script verifies the saved test-split hash, loads the saved model and tokenizer, performs inference, and writes `test.json` and `test_confusion.csv`. The completed submission already contains these final results; do not rerun the evaluation merely to regenerate them.

## 11. Limitations and conclusion

- The classifier predicts one of the 11 Product categories present in this dataset; it is not a general-purpose financial advice or fraud-detection system.
- The data reflects complaints submitted to the CFPB and should not be interpreted as a representative sample of all consumers or all financial activity.
- Debt or credit management and Prepaid card had lower test F1 scores than the larger categories. Further work could investigate additional representative data, label quality, and class-specific error patterns.
- Stopword removal, stemming, and lemmatization were compared only in a separate validation experiment with an SGD classifier; the selected model pipelines retain the baseline text handling.
- The project includes a local Streamlit interface and FastAPI service, but does not include a hosted deployment, production monitoring, or an operational human-review workflow.
- Suggested staff actions are category-level playbook prompts and must be reviewed and adapted to each bank's approved policies before use.

FinRoute AI demonstrates a leakage-aware NLP classification workflow, comparison of classical machine-learning methods with a transformer model, and independent final evaluation on a held-out test set. The final DistilBERT result was **85.58% accuracy and 79.57% macro-F1** on 12,112 test complaints.

