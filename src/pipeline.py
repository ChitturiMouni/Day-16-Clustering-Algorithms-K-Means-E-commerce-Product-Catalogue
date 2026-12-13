import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES=["annual_spend","orders_per_year","avg_order_value","days_since_last_order"]

def load_config(path):
    p=Path(path)
    if not p.is_file(): raise FileNotFoundError(f"Configuration file not found: {p}")
    cfg=json.loads(p.read_text(encoding="utf-8"))
    required={"data_path","output_dir","n_clusters_min","n_clusters_max","sample_size","random_state","max_iter","n_init","record_target"}
    missing=required-set(cfg)
    if missing: raise ValueError(f"Missing config keys: {sorted(missing)}")
    if cfg["n_clusters_min"]<2 or cfg["n_clusters_max"]<cfg["n_clusters_min"]: raise ValueError("Invalid cluster range.")
    if cfg["sample_size"]<2: raise ValueError("sample_size must be at least 2.")
    return cfg

def validate_data(df):
    required={"customer_id",*FEATURES}
    missing=required-set(df.columns)
    if missing: raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    if df.empty: raise ValueError("Dataset is empty.")
    if df.customer_id.isna().any() or df.customer_id.duplicated().any(): raise ValueError("customer_id must be present and unique.")
    out=df.copy()
    for c in FEATURES: out[c]=pd.to_numeric(out[c],errors="coerce")
    if out[FEATURES].isna().any().any(): raise ValueError("Feature columns must be numeric and non-missing.")
    if not np.isfinite(out[FEATURES].to_numpy(float)).all(): raise ValueError("Feature values must be finite.")
    if (out[FEATURES]<0).any().any(): raise ValueError("Customer metrics cannot be negative.")
    return out

def evaluate_clusters(X,cfg):
    upper=min(cfg["n_clusters_max"],len(X)-1)
    if upper<cfg["n_clusters_min"]: raise ValueError("Not enough records for configured cluster range.")
    rng=np.random.default_rng(cfg["random_state"])
    idx=np.arange(len(X))
    if len(X)>cfg["sample_size"]: idx=rng.choice(idx,size=cfg["sample_size"],replace=False)
    sample=X[idx]; scores=[]
    for k in range(cfg["n_clusters_min"],upper+1):
        model=KMeans(n_clusters=k,random_state=cfg["random_state"],n_init=cfg["n_init"],max_iter=cfg["max_iter"])
        labels=model.fit_predict(sample)
        score=float(silhouette_score(sample,labels)) if len(np.unique(labels))>1 else -1.0
        scores.append((k,score))
    return max(scores,key=lambda x:x[1])[0],scores

def run_pipeline(config_path="config.json"):
    started=time.perf_counter(); cfg=load_config(config_path)
    data=Path(cfg["data_path"])
    if not data.is_file(): raise FileNotFoundError(f"Input dataset not found: {data}")
    df=validate_data(pd.read_csv(data))
    X=StandardScaler().fit_transform(df[FEATURES].to_numpy(float))
    best,scores=evaluate_clusters(X,cfg)
    model=KMeans(n_clusters=best,random_state=cfg["random_state"],n_init=cfg["n_init"],max_iter=cfg["max_iter"])
    df["cluster"]=model.fit_predict(X)
    out=Path(cfg["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/"customer_segments.csv",index=False)
    df.groupby("cluster")[FEATURES].mean().round(2).to_csv(out/"cluster_profile.csv")
    ks,vals=zip(*scores)
    plt.figure(figsize=(8,5)); plt.plot(ks,vals,marker="o"); plt.title("Silhouette Score by Number of Clusters")
    plt.xlabel("Number of clusters (k)"); plt.ylabel("Silhouette score"); plt.xticks(list(ks)); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(out/"silhouette_scores.png",dpi=150); plt.close()
    result={"records_processed":int(len(df)),"optimal_k":int(best),"silhouette_scores":{str(k):round(float(v),5) for k,v in scores},
            "elapsed_seconds":round(time.perf_counter()-started,3),"output_dir":str(out)}
    (out/"run_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def main():
    p=argparse.ArgumentParser(description="E-commerce customer K-Means segmentation")
    p.add_argument("--config",default="config.json"); a=p.parse_args()
    try: print(json.dumps(run_pipeline(a.config),indent=2))
    except (ValueError,FileNotFoundError,json.JSONDecodeError) as e: p.exit(2,f"ERROR: {e}\n")

if __name__=="__main__": main()
