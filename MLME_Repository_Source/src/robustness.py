import joblib, pandas as pd, numpy as np
def run():
    b=joblib.load("artifacts/model.joblib"); cols=b["feature_columns"]
    # Get actual test sample from saved CSV, remove record_id.
    sample=pd.read_csv("reports/unseen_sample.csv").drop(columns=["record_id"]).iloc[[0]].copy()
    results={}
    missing=sample.copy(); missing.iloc[0,0]=np.nan
    try: b["pipeline"].predict_proba(missing); results["missing_value"]="PASS"
    except Exception as e: results["missing_value"]="FAIL: "+str(e)
    unknown=sample.copy()
    cat=next(c for c in unknown.columns if unknown[c].dtype=="object")
    unknown.loc[unknown.index[0],cat]="__unseen_category__"
    try: b["pipeline"].predict_proba(unknown); results["unseen_category"]="PASS"
    except Exception as e: results["unseen_category"]="FAIL: "+str(e)
    outlier=sample.copy()
    num=outlier.select_dtypes(include="number").columns
    if len(num): outlier.loc[outlier.index[0],num[0]]=1e12
    try: b["pipeline"].predict_proba(outlier); results["extreme_numeric"]="PASS (scores; flag for domain review)"
    except Exception as e: results["extreme_numeric"]="FAIL: "+str(e)
    return results
if __name__=="__main__": print(run())
