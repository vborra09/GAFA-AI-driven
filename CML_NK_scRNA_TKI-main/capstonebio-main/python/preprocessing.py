import numpy as np, pandas as pd, scanpy as sc, anndata as ad

in_dir_10x = "/Users/santoshiborra/Downloads/final9/"
meta_csv   = os.path.join(in_dir_10x, "metadata.csv")
out_dir    = "/Users/santoshiborra/Downloads/NK_export_scvi"
os.makedirs(out_dir, exist_ok=True)

adata = sc.read_10x_mtx(in_dir_10x, var_names='gene_symbols', cache=False)
meta  = pd.read_csv(meta_csv, index_col=0)
adata = adata[adata.obs_names.intersection(meta.index)].copy()
adata.obs = meta.loc[adata.obs_names].copy()
adata.var_names_make_unique()
adata.layers["counts"] = adata.X.copy()
sc.pp.calculate_qc_metrics(adata, qc_vars=["MT-","mt-","MT"], percent_top=None, log1p=False, inplace=True)

adata = adata[adata.obs["n_genes_by_counts"] >= 200].copy()
mito_cols = [c for c in adata.obs.columns if "pct_counts_mt" in c or "pct_counts_MT" in c]
if len(mito_cols): adata = adata[adata.obs[mito_cols[0]] < 10].copy()
sc.pp.filter_genes(adata, min_cells=5)
sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)

orig = adata.obs.get("orig.ident", adata.obs.columns[0]).astype(str).values
batches, tptoks = [], []
for s in orig:
    m = re.search(r"Batch\s*(\d+)\s*([A-Za-z0-9]+)", s.strip())
    if m: batches.append(int(m.group(1))); tptoks.append(m.group(2).lower())
    else: batches.append(np.nan); tptoks.append(None)

def map_tp(tok):
    if tok is None: return ("baseline_on_tki","base")
    t = str(tok).lower()
    if t in {"baseline","base","ontki","on-tki","on"}: return ("baseline_on_tki","base")
    if t in {"6m","m6","6mo","6mos"}: return ("m6_post_stop","6m")
    if t in {"12m","m12","12mo","12mos"}: return ("m12_post_stop","12m")
    if t in {"relapse","relap"}: return ("relapse","relapse")
    return (t,t)

canon_tp, short_tp = zip(*[map_tp(t) for t in tptoks])
outcome_map = {2:"late_relapse",3:"late_relapse",4:"TFR",5:"TFR",6:"early_relapse",7:"early_relapse"}

adata.obs["patient_id"]       = pd.Categorical([f"P{int(b)}" if pd.notna(b) else None for b in batches])
adata.obs["timepoint"]        = pd.Categorical(canon_tp, categories=["baseline_on_tki","m6_post_stop","m12_post_stop","relapse"])
adata.obs["timepoint_short"]  = pd.Categorical(short_tp)
adata.obs["outcome_group"]    = pd.Categorical([outcome_map.get(int(b)) if pd.notna(b) else None for b in batches],
                                               categories=["TFR","late_relapse","early_relapse"])
adata.obs["sample_id"]        = pd.Categorical([f"P{int(b)}_{s}" if (pd.notna(b) and s is not None) else None
                                               for b,s in zip(batches, short_tp)])
adata.obs["batch_key"]        = adata.obs["sample_id"]

adata.write(os.path.join(out_dir, "adata_preprocessed.h5ad"), compression="gzip")

print("N_cells:", adata.n_obs)
print("N_genes:", adata.n_vars)
print("Patients:", adata.obs["patient_id"].nunique())
print("Samples:", adata.obs["sample_id"].nunique())
