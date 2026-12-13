import json
import numpy as np
import pandas as pd
import pytest
from src.pipeline import validate_data, load_config, evaluate_clusters, FEATURES

def sample(n=20):
    d={"customer_id":[f"C{i}" for i in range(n)]}
    for j,c in enumerate(FEATURES): d[c]=np.arange(n,dtype=float)+j+1
    return pd.DataFrame(d)

def test_valid_data(): assert len(validate_data(sample()))==20
def test_missing_column():
    with pytest.raises(ValueError,match="missing columns"): validate_data(sample().drop(columns=["annual_spend"]))
def test_duplicate_id():
    d=sample(); d.loc[1,"customer_id"]=d.loc[0,"customer_id"]
    with pytest.raises(ValueError,match="unique"): validate_data(d)
def test_missing_value():
    d=sample(); d.loc[0,"annual_spend"]=np.nan
    with pytest.raises(ValueError,match="non-missing"): validate_data(d)
def test_negative_value():
    d=sample(); d.loc[0,"annual_spend"]=-1
    with pytest.raises(ValueError,match="negative"): validate_data(d)
def test_empty_data():
    with pytest.raises(ValueError,match="empty"): validate_data(sample(0))
def test_config_load(tmp_path):
    cfg={"data_path":"x","output_dir":"out","n_clusters_min":2,"n_clusters_max":4,"sample_size":10,"random_state":42,"max_iter":100,"n_init":5,"record_target":20000}
    p=tmp_path/"config.json"; p.write_text(json.dumps(cfg))
    assert load_config(p)["n_clusters_max"]==4
def test_cluster_search():
    X=np.random.default_rng(1).normal(size=(80,4))
    cfg={"n_clusters_min":2,"n_clusters_max":4,"sample_size":50,"random_state":42,"max_iter":100,"n_init":5}
    best,scores=evaluate_clusters(X,cfg)
    assert best in [2,3,4] and len(scores)==3
