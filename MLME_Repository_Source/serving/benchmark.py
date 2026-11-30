import time, numpy as np, requests, argparse
SAMPLE={"age":41,"job":"technician","marital":"married","education":"secondary",
"default":"no","balance":1200,"housing":"yes","loan":"no","contact":"cellular",
"day":15,"month":"may","campaign":1,"pdays":-1,"previous":0,"poutcome":"unknown"}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--n",type=int,default=300)
    p.add_argument("--url",default="http://127.0.0.1:8000/predict"); a=p.parse_args()
    ms=[]
    for _ in range(a.n):
        t=time.perf_counter(); r=requests.post(a.url,json=SAMPLE,timeout=10); r.raise_for_status()
        ms.append((time.perf_counter()-t)*1000)
    x=np.asarray(ms)
    print({"requests":len(x),"p50_ms":float(np.percentile(x,50)),
           "p95_ms":float(np.percentile(x,95)),"p99_ms":float(np.percentile(x,99))})
if __name__=="__main__": main()
