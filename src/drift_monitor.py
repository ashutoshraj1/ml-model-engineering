import numpy as np, pandas as pd
def psi(reference, current, bins=10):
    r=np.asarray(reference,dtype=float); c=np.asarray(current,dtype=float)
    r=r[np.isfinite(r)]; c=c[np.isfinite(c)]
    if not len(r) or not len(c): return float("nan")
    edges=np.unique(np.quantile(r,np.linspace(0,1,bins+1)))
    if len(edges)<3: return 0.0
    edges[0],edges[-1]=-np.inf,np.inf
    rp=np.histogram(r,bins=edges)[0]/len(r); cp=np.histogram(c,bins=edges)[0]/len(c)
    rp=np.clip(rp,1e-6,None); cp=np.clip(cp,1e-6,None)
    return float(np.sum((cp-rp)*np.log(cp/rp)))
def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--reference",required=True); p.add_argument("--current",required=True)
    a=p.parse_args(); ref=pd.read_csv(a.reference,sep=";"); cur=pd.read_csv(a.current,sep=";")
    for col in ref.select_dtypes(include="number").columns:
        if col in cur:
            v=psi(ref[col],cur[col]); flag="ALERT" if v>=.30 else "INVESTIGATE" if v>=.20 else "OK"
            print(f"{col}: PSI={v:.3f} {flag}")
if __name__=="__main__": main()
