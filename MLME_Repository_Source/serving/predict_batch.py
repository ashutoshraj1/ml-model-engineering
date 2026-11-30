import argparse, joblib, pandas as pd
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    a=p.parse_args(); b=joblib.load("artifacts/model.joblib")
    df=pd.read_csv(a.input)
    ids=df["record_id"] if "record_id" in df else pd.Series(range(len(df)),name="record_id")
    X=df.drop(columns=["record_id"],errors="ignore")
    X=X[b["feature_columns"]]
    prob=b["pipeline"].predict_proba(X)[:,1]
    pred=prob>=b["threshold"]
    pd.DataFrame({"record_id":ids,"prediction":["yes" if v else "no" for v in pred],
                  "positive_probability":prob}).to_csv(a.output,index=False)
    print(f"Scored {len(df)} records.")
if __name__=="__main__": main()
