from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def generate(path="data/ecommerce_customers.csv", n=20000, seed=42):
    if n < 10: raise ValueError("n must be at least 10.")
    rng = np.random.default_rng(seed)
    groups = rng.choice(4, size=n, p=[.25,.30,.25,.20])
    centers = np.array([[450,2,180,180],[1800,8,225,60],[5200,18,290,20],[950,3,310,110]])
    scales = np.array([[120,.7,35,25],[350,2,45,18],[900,4,55,10],[220,1,50,22]])
    x = np.vstack([rng.normal(centers[g], scales[g]) for g in groups])
    x = np.maximum(x, 0)
    df = pd.DataFrame(x, columns=["annual_spend","orders_per_year","avg_order_value","days_since_last_order"])
    df.insert(0, "customer_id", [f"CUST{i:06d}" for i in range(1,n+1)])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--records",type=int,default=20000); p.add_argument("--output",default="data/ecommerce_customers.csv")
    a=p.parse_args(); print("Created", generate(a.output,a.records))
