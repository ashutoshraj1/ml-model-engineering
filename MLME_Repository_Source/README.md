# ML Model Engineering — Mini Production ML System

**Assignment title:** Design & Build a Mini Production ML System  
**Use case:** Bank Marketing Term Deposit Subscription Prediction  
**Dataset:** UCI Bank Marketing (`bank-full.csv`)

This repository is designed to cover the four required phases in the assignment:
1. Problem formulation, ingestion, stratified splitting, leakage controls
2. Baseline/model comparison, class imbalance handling, justified metrics, artifact serialization
3. Online FastAPI inference and batch scoring
4. Empirical API latency profiling, robustness tests, monitoring and fallback plan

## Important submission instructions
The handout requires **one consolidated 6–10 page PDF** submitted to the LMS. It explicitly says not to upload a ZIP or detached notebook as the LMS report. A **public GitHub/GitLab repository link** must be clickable on the PDF title page and repeated in Section 6.

This ZIP is the source-code package to publish in your public repository. It is not itself the final LMS report. The included Colab notebook runs the experiment and generates the report using measured results. Before submission, the repository must be public and its URL added to the report. I cannot publish to your personal GitHub account or submit to your LMS for you.

## Easiest path (Google Colab)
1. Download this ZIP and extract it.
2. Open `MLME_One_Click_Colab.ipynb` in Google Colab (File → Upload notebook).
3. Choose **Runtime → Run all**. The notebook downloads the official dataset, trains/evaluates the pipeline, tests the inference service, measures latency and throughput, and generates:
   - `MLME_Assignment_Report_DRAFT.pdf`
   - `MLME_Repository_Source.zip`
   - metrics and test outputs
4. Download the generated report and repository ZIP from Colab.
5. Create a public GitHub repository, upload the repository source ZIP contents, and copy the public URL.
6. Insert that URL into the report (title page and Section 6) and export the PDF again. Upload only the consolidated PDF to the LMS, as required.

## Local execution
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```
This downloads data, trains, evaluates, benchmarks, runs robustness checks, and builds the report.

## Model design decisions
- Use `bank-full.csv` (45,211 observations, 16 predictors, binary target `y`).
- **Exclude `duration` from predictors** because call duration is only known after the phone call; using it for a pre-call prediction would introduce target/operational leakage.
- Stratified 60/20/20 train/validation/test split.
- All imputers and encoders are inside the sklearn Pipeline and fit only on the training partition.
- Compare a prior-probability dummy baseline with class-weighted Logistic Regression.
- Select the classification threshold using validation F1 only; report test metrics once.
- Report average precision (PR-AUC proxy), ROC-AUC, precision, recall, F1, and confusion matrix.
- Serialize the full fitted preprocessing/model pipeline and selected threshold.

## Inference
- `serving/app.py`: `/health` and `/predict` endpoints with Pydantic request validation.
- `serving/predict_batch.py`: vectorized CSV scoring with record IDs.
- `serving/benchmark.py`: HTTP request p50/p95/p99 and batch records/sec.
- Scoring failures return a clear 503/422 response; no silent fabricated prediction.

## Monitoring plan
The generated report includes numeric PSI and categorical distribution checks, model prediction-rate monitoring, API latency/error monitoring, and action thresholds. PSI >= 0.20 is a warning/investigation threshold; >= 0.30 is a stronger alert. These are operational heuristics, not universal statistical guarantees.
