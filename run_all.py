import os, urllib.request, zipfile, glob, subprocess, sys, json, time
from pathlib import Path

def extract_nested_zip_archives(root):
    """Extract ZIP files recursively (UCI's outer archive contains bank.zip)."""
    root = Path(root)
    # UCI packages bank-full.csv inside bank.zip, which is inside the downloaded ZIP.
    # Extract each nested archive once into a sibling folder, until no new ZIPs remain.
    seen = set()
    while True:
        archives = [p for p in root.rglob("*.zip") if p.resolve() not in seen]
        if not archives:
            break
        for archive in archives:
            seen.add(archive.resolve())
            destination = archive.parent / (archive.stem + "_unzipped")
            destination.mkdir(parents=True, exist_ok=True)
            try:
                with zipfile.ZipFile(archive) as z:
                    z.extractall(destination)
            except zipfile.BadZipFile as exc:
                raise RuntimeError(f"Downloaded archive is not a valid ZIP: {archive}") from exc
    return list(root.rglob("bank-full.csv"))

def get_data():
    os.makedirs("data",exist_ok=True)
    path="data/bank_marketing.zip"
    url="https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip"
    print("Downloading UCI Bank Marketing dataset...")
    urllib.request.urlretrieve(url,path)
    extract_root=Path("data/extracted")
    extract_root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        z.extractall(extract_root)
    candidates=extract_nested_zip_archives(extract_root)
    if not candidates:
        raise FileNotFoundError(
            "bank-full.csv was not found after extracting the UCI archive and its nested ZIP files. "
            "Please check the UCI download or provide data/bank-full.csv manually."
        )
    import shutil
    shutil.copy2(candidates[0],"data/bank-full.csv")
    print(f"Dataset ready: data/bank-full.csv ({Path('data/bank-full.csv').stat().st_size:,} bytes)")

def build_report(metrics, robustness, bench, batch):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    os.makedirs("reports",exist_ok=True)
    out="reports/MLME_Assignment_Report_DRAFT.pdf"
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small",parent=styles["BodyText"],fontSize=8.5,leading=11))
    story=[]
    def P(t,style="BodyText"): story.append(Paragraph(t,styles[style] if style in styles else styles["BodyText"]))
    def gap(n=7): story.append(Spacer(1,n))
    P("DESIGN &amp; BUILD A MINI PRODUCTION ML SYSTEM","Title"); gap(10)
    P("Bank Marketing Term Deposit Subscription Prediction","Heading1")
    P("ML Model Engineering | BITS Pilani WILP | Total marks: 20","Heading2")
    gap(12); P("<b>Student:</b> [Full name] &nbsp;&nbsp; <b>Student ID:</b> [Student ID]")
    P("<b>Public repository:</b> [INSERT CLICKABLE PUBLIC GITHUB/GITLAB URL]")
    P("<b>Dataset:</b> UCI Bank Marketing, bank-full.csv (CC BY 4.0).")
    gap(12)
    P("Executive summary","Heading1")
    P(f"This project implements an end-to-end binary classification system to estimate whether a bank customer subscribes to a term deposit. The dataset contains {metrics['rows']:,} rows and {metrics['predictor_count']} predictors after removing duration. The system compares a prior baseline with class-weighted logistic regression, serializes the fitted preprocessing/model pipeline, exposes FastAPI inference, supports batch scoring, and includes measured local profiling and robustness checks.")
    story.append(PageBreak()); P("1. Problem formulation and data","Heading1")
    P("Business objective: support campaign prioritization by estimating subscription propensity. Target y is yes/no. The intended prediction is made before the call, so duration (known only after the call) is excluded to avoid operational target leakage. This is a decision-support score, not a causal estimate or guarantee.")
    P(f"The UCI bank-full dataset has {metrics['rows']:,} records and a positive subscription rate of {metrics['positive_rate']:.2%}. It is a cross-sectional classification dataset; stratified splitting preserves class proportions. Split sizes: train {metrics['split']['train']:,}, validation {metrics['split']['validation']:,}, test {metrics['split']['test']:,}.")
    P("2. Leakage safeguards and preprocessing","Heading1")
    P("The dataset is split before any transformation. Numeric median imputation and standard scaling, plus categorical most-frequent imputation and one-hot encoding with handle_unknown='ignore', are fitted within a single sklearn Pipeline on training data only. Validation is used to select a probability threshold; the test set is held out for final metrics. Random seed 42 supports reproducibility.")
    story.append(PageBreak()); P("3. Baseline, model and evaluation","Heading1")
    P("Baseline: DummyClassifier(strategy='prior'). Model: Logistic Regression with class_weight='balanced' to address the minority positive class without naive oversampling. Threshold is selected on validation F1. Average precision (PR-AUC proxy) emphasizes positive-class retrieval under imbalance; ROC-AUC measures ranking across thresholds; precision, recall, F1, balanced accuracy and confusion matrix support threshold-level interpretation.")
    rows=[["Metric","Prior baseline","Weighted Logistic Regression"]]
    for k in ["average_precision","roc_auc","precision","recall","f1","balanced_accuracy"]:
        rows.append([k.replace("_"," ").title(),f"{metrics['baseline'][k]:.4f}",f"{metrics['model'][k]:.4f}"])
    t=Table(rows,colWidths=[55*mm,48*mm,58*mm],repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#10234D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),8),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F1F5F9")])]))
    story.append(t); gap()
    P(f"Validation-selected threshold: {metrics['threshold_selected_on_validation']:.2f}. Test confusion matrix for model: TN={metrics['model']['confusion_matrix']['tn']}, FP={metrics['model']['confusion_matrix']['fp']}, FN={metrics['model']['confusion_matrix']['fn']}, TP={metrics['model']['confusion_matrix']['tp']}.")
    story.append(PageBreak()); P("4. Production architecture and inference","Heading1")
    P("CSV ingestion → data validation → stratified train/validation/test split → train-only preprocessing pipeline → baseline/model evaluation → joblib artifact (pipeline + threshold + feature schema) → FastAPI /health and /predict or vectorized batch CLI → scored records with probability and prediction.")
    P("FastAPI uses Pydantic field validation and rejects malformed/out-of-range payloads. Unknown categories are ignored by the encoder rather than crashing. Batch scoring preserves record_id where supplied. If the artifact is absent, the API returns HTTP 503; scoring errors return a clear 422 rather than silently inventing a prediction.")
    story.append(PageBreak()); P("5. Empirical profiling and robustness","Heading1")
    P(f"HTTP API benchmark ({bench['requests']} repeated requests): p50={bench['p50_ms']:.2f} ms, p95={bench['p95_ms']:.2f} ms, p99={bench['p99_ms']:.2f} ms. Batch benchmark: {batch['rows']} rows in {batch['seconds']:.3f} s = {batch['records_per_second']:.1f} records/sec. These are local Colab/runtime measurements, not a production SLA.")
    for k,v in robustness.items(): P(f"Robustness — {k.replace('_',' ')}: {v}.","Small")
    story.append(PageBreak()); P("6. Drift monitoring, reliability and repository","Heading1")
    P("Monitor numeric feature drift with PSI and/or KS tests; monitor categorical frequency changes; log prediction-positive rate, input schema failures, API p50/p95/p99, throughput, HTTP error rate and model version. PSI >= 0.20 triggers investigation; >= 0.30 triggers escalation and data-quality review. Alert thresholds should be calibrated against a stable baseline. Retraining is proposed only after drift is verified, labels are available, and a candidate model passes offline evaluation.")
    P("Fallback: reject invalid input with structured 4xx errors; return 503 when the model artifact is unavailable; log correlation ID and error class; do not return an arbitrary class. Public repository (repeat clickable link): [INSERT URL]")
    P("Reproducibility: requirements.txt pins dependencies; run_all.py downloads UCI data, trains, evaluates, serializes, benchmarks, runs robustness checks and creates this report. Repository must include source code and commands.")
    story.append(PageBreak()); P("7. Conclusion","Heading1")
    P("The implementation demonstrates a complete small production-style ML lifecycle rather than an accuracy-only notebook. Results are specific to the public benchmark and local execution. Future work includes calibration, cost-based threshold selection with business costs, temporal validation if deployment data is time ordered, and monitoring real labels for delayed outcome evaluation")
    P("Dataset citation: Moro, S., Rita, P., &amp; Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5K306. License: CC BY 4.0.")
    doc=SimpleDocTemplate(out,pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=15*mm,bottomMargin=15*mm)
    doc.build(story)
    return out

def main():
    # Fail immediately with a clear message rather than spending time on training
    # if a package installation did not complete in the notebook.
    missing = []
    for module in ("numpy", "pandas", "sklearn", "joblib", "fastapi", "uvicorn", "requests", "reportlab"):
        try:
            __import__(module)
        except Exception as exc:
            missing.append(f"{module}: {exc}")
    if missing:
        raise RuntimeError("Required imports are unavailable. Re-run the dependency setup cell: " + " | ".join(missing))
    if not os.path.exists("data/bank-full.csv"): get_data()
    from src.train import run_training
    metrics=run_training()
    # Start local server for measured HTTP endpoint benchmark.
    import subprocess, time, requests, numpy as np
    server=subprocess.Popen([sys.executable,"-m","uvicorn","serving.app:app","--host","127.0.0.1","--port","8000"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                if requests.get("http://127.0.0.1:8000/health",timeout=1).status_code==200: break
            except Exception: time.sleep(.5)
        payload={"age":41,"job":"technician","marital":"married","education":"secondary","default":"no","balance":1200,"housing":"yes","loan":"no","contact":"cellular","day":15,"month":"may","campaign":1,"pdays":-1,"previous":0,"poutcome":"unknown"}
        times=[]
        for _ in range(300):
            t=time.perf_counter(); r=requests.post("http://127.0.0.1:8000/predict",json=payload,timeout=10); r.raise_for_status(); times.append((time.perf_counter()-t)*1000)
        a=np.asarray(times); bench={"requests":len(a),"p50_ms":float(np.percentile(a,50)),"p95_ms":float(np.percentile(a,95)),"p99_ms":float(np.percentile(a,99))}
        # Robustness endpoint: unknown categories should score; malformed age should be rejected.
        unk=dict(payload); unk["job"]="__unseen__"; unknown_ok=requests.post("http://127.0.0.1:8000/predict",json=unk).status_code==200
        bad=dict(payload); bad["age"]=3; malformed_rejected=requests.post("http://127.0.0.1:8000/predict",json=bad).status_code==422
    finally:
        server.terminate(); server.wait(timeout=10)
    from src.robustness import run
    robustness=run(); robustness["unseen_category_api"]="PASS" if unknown_ok else "FAIL"
    robustness["malformed_age_api"]="PASS (422 rejected)" if malformed_rejected else "FAIL"
    # Batch throughput on held-out sample
    import pandas as pd
    b=__import__("joblib").load("artifacts/model.joblib")
    df=pd.read_csv("reports/unseen_sample.csv"); X=df.drop(columns=["record_id"]); X=X[b["feature_columns"]]
    t=time.perf_counter(); b["pipeline"].predict_proba(X); sec=time.perf_counter()-t
    batch={"rows":len(X),"seconds":sec,"records_per_second":len(X)/max(sec,1e-9)}
    os.makedirs("reports",exist_ok=True)
    with open("reports/operational_metrics.json","w") as f: json.dump({"http":bench,"batch":batch,"robustness":robustness},f,indent=2)
    pdf=build_report(metrics,robustness,bench,batch)
    print("Generated:",pdf)
    print("Metrics:",json.dumps(metrics,indent=2))
    print("HTTP benchmark:",bench,"Batch:",batch,"Robustness:",robustness)
if __name__=="__main__": main()
