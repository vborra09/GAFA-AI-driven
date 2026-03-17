#!/usr/bin/env python3
import os, numpy as np, pandas as pd, scanpy as sc, networkx as nx
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

BASE = "/Users/santoshiborra/Downloads/NK_export_scvi"
H5   = os.path.join(BASE, "nk_with_pseudotime.h5ad")
EDGES= os.path.join(BASE, "scorpion_edges.csv")
OUT  = os.path.join(BASE, "grn_unified"); os.makedirs(OUT, exist_ok=True)
GO_DIR = os.path.join(OUT, "go"); os.makedirs(GO_DIR, exist_ok=True)

MIN_ABS_WEIGHT = 0.30
DELTA_EXPR     = 0.10
PR_ALPHA       = 0.85
MERGE_RELAPSE  = True
TFR_LABEL      = "TFR"
RELAPSE_LABEL  = "Relapse"
USE_BASELINE_ONLY = True
PT_COLS = ["pseudotime_501_scaled","pseudotime_503_scaled"]

try:
    import gseapy as gp
    HAVE_GSEA = True
except Exception:
    HAVE_GSEA = False

adata = sc.read_h5ad(H5)
edges = pd.read_csv(EDGES)
edges.columns = [c.lower() for c in edges.columns]
edges = edges.dropna(subset=["tf","target","weight"])
edges = edges.loc[edges["weight"].abs() >= MIN_ABS_WEIGHT].copy()

grp = adata.obs["outcome_group"].astype(str)
if MERGE_RELAPSE:
    grp = grp.replace({"early_relapse":RELAPSE_LABEL,"late_relapse":RELAPSE_LABEL})
if USE_BASELINE_ONLY and "timepoint" in adata.obs.columns:
    keep = (adata.obs["timepoint"].astype(str).str.contains("baseline", case=False, regex=False))
    mask = keep.values
else:
    mask = np.ones(adata.n_obs, dtype=bool)
adata = adata[mask].copy()
grp = grp[mask].fillna("NA")
adata.obs["group_simple"] = grp.values

X = adata.raw.X if adata.raw is not None else adata.X
if hasattr(X, "toarray"): X = X.toarray()
expr = pd.DataFrame(X, index=adata.obs_names, columns=adata.var_names)
expr["group_simple"] = adata.obs["group_simple"].values
pb = expr.groupby("group_simple").mean()
if TFR_LABEL not in pb.index or RELAPSE_LABEL not in pb.index:
    expr = pd.DataFrame(adata.raw.X.toarray() if hasattr(adata.raw.X,"toarray") else adata.raw.X,
                        index=adata.obs_names, columns=adata.var_names) if adata.raw is not None else pd.DataFrame(adata.X, index=adata.obs_names, columns=adata.var_names)
    expr["group_simple"] = adata.obs["group_simple"].values
    pb = expr.groupby("group_simple").mean()

delta = (pb.loc[TFR_LABEL, edges["target"]].fillna(0.0) - pb.loc[RELAPSE_LABEL, edges["target"]].fillna(0.0))
edges["delta_TFR_minus_Relapse"] = edges["target"].map(delta.to_dict()).astype(float)
def call_module(d):
    if d >  DELTA_EXPR:  return "up_in_TFR"
    if d < -DELTA_EXPR:  return "up_in_Relapse"
    return "near_equal"
edges["module_call"] = edges["delta_TFR_minus_Relapse"].apply(call_module)
if "mor" not in edges.columns: edges["mor"] = np.nan

G = nx.DiGraph()
for _, r in edges.iterrows():
    G.add_edge(str(r["tf"]), str(r["target"]), weight=float(r["weight"]))
pagerank = nx.pagerank(G, alpha=PR_ALPHA, weight="weight")
outdeg_w = dict(G.out_degree(weight="weight"))
betw     = nx.betweenness_centrality(G, weight="weight", normalized=True, k=None)

cent = pd.DataFrame({
    "gene": list(pagerank.keys()),
    "pagerank": [pagerank[g] for g in pagerank.keys()],
    "outdeg_w": [outdeg_w.get(g, 0.0) for g in pagerank.keys()],
    "betweenness": [betw.get(g, 0.0) for g in pagerank.keys()],
})
cent["is_tf"] = cent["gene"].isin(edges["tf"].unique())
cent_tf = cent.loc[cent["is_tf"]].sort_values("pagerank", ascending=False)
cent_tf.to_csv(os.path.join(OUT, "centrality_tfs.csv"), index=False)

def pt_spearman(adata, tf_gene, pt_col):
    if tf_gene not in expr.columns or pt_col not in adata.obs.columns: return np.nan, 1.0
    y = expr[tf_gene].values
    x = pd.to_numeric(adata.obs[pt_col], errors="coerce").values
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20: return np.nan, 1.0
    rho, p = spearmanr(x[m], y[m])
    return (rho if np.isfinite(rho) else np.nan, p if np.isfinite(p) else 1.0)

pt_rows = []
tfs = sorted(edges["tf"].unique())
for tf in tfs:
    rec = {"tf": tf}
    for col in PT_COLS:
        rho, p = pt_spearman(adata, tf, col)
        rec[f"{col}_rho"] = rho
        rec[f"{col}_p"]   = p
    pt_rows.append(rec)
pt_df = pd.DataFrame(pt_rows)
pvals = pt_df[[f"{c}_p" for c in PT_COLS]].values.ravel()
mask = np.isfinite(pvals)
padj = np.ones_like(pvals)
padj[mask] = multipletests(pvals[mask], method="fdr_bh")[1]
pt_df[[f"{c}_padj" for c in PT_COLS]] = pd.DataFrame(padj.reshape(-1, len(PT_COLS)), index=pt_df.index)
sig_any = np.zeros(len(pt_df), dtype=bool)
for c in PT_COLS:
    sig_any |= (pt_df[f"{c}_padj"] < 0.05)
pt_df["sig_in_any_lineage"] = sig_any
pt_df.to_csv(os.path.join(OUT, "pseudotime_tf_stats.csv"), index=False)

topk = max(20, int(0.10 * len(cent_tf)))
top_tf_set = set(cent_tf.head(topk)["gene"])
pt_sig_set = set(pt_df.loc[pt_df["sig_in_any_lineage"], "tf"])
selected_tfs = sorted(top_tf_set | pt_sig_set)
pd.Series(selected_tfs, name="selected_tfs").to_csv(os.path.join(OUT, "selected_tfs.txt"), index=False)

tf_set = set(edges["tf"].unique())
tf_tf = edges.loc[edges["target"].isin(tf_set)].copy()
tf_tf.to_csv(os.path.join(OUT, "tf_tf_edges.csv"), index=False)

try:
    from networkx.algorithms.community import louvain_communities
    H = nx.DiGraph()
    for _, r in tf_tf.iterrows():
        H.add_edge(str(r["tf"]), str(r["target"]), weight=float(r["weight"]))
    und = H.to_undirected()
    comms = louvain_communities(und, weight="weight", resolution=1.0)
    comm_map = {}
    for i, com in enumerate(comms):
        for g in com: comm_map[g] = i
    tf_comm = pd.DataFrame({"tf": list(comm_map.keys()), "tf_module_id": [comm_map[t] for t in comm_map.keys()]})
except Exception:
    from networkx.algorithms.community import greedy_modularity_communities
    H = nx.DiGraph()
    for _, r in tf_tf.iterrows():
        H.add_edge(str(r["tf"]), str(r["target"]), weight=float(r["weight"]))
    und = H.to_undirected()
    comms = greedy_modularity_communities(und, weight="weight")
    comm_map = {}
    for i, com in enumerate(comms):
        for g in com: comm_map[g] = i
    tf_comm = pd.DataFrame({"tf": list(comm_map.keys()), "tf_module_id": [comm_map[t] for t in comm_map.keys()]})
tf_comm.to_csv(os.path.join(OUT, "tf_communities.csv"), index=False)

def pack(df, label):
    s = df.loc[df["module_call"]==label, "target"].dropna().astype(str).tolist()
    return ";".join(s)

rows = []
for tf, d in edges.groupby("tf"):
    d = d.sort_values(["module_call","weight"], ascending=[True, False])
    out_tf = os.path.join(OUT, f"{tf}_edges.csv")
    d[["tf","target","weight","mor","delta_TFR_minus_Relapse","module_call"]].to_csv(out_tf, index=False)
    rows.append({
        "tf": tf,
        "n_edges": int(d.shape[0]),
        "n_up_in_TFR": int((d["module_call"]=="up_in_TFR").sum()),
        "n_up_in_Relapse": int((d["module_call"]=="up_in_Relapse").sum()),
        "n_near_equal": int((d["module_call"]=="near_equal").sum()),
        "up_in_TFR_targets": pack(d, "up_in_TFR"),
        "up_in_Relapse_targets": pack(d, "up_in_Relapse"),
        "near_equal_targets": pack(d, "near_equal")
    })
model_df = pd.DataFrame(rows).sort_values(["n_up_in_TFR","n_up_in_Relapse","n_edges"], ascending=False)
model_df.to_csv(os.path.join(OUT, "grn_tf_models.csv"), index=False)
edges.to_csv(os.path.join(OUT, "grn_edges_labeled.csv"), index=False)

if HAVE_GSEA:
    bg = sorted(edges["target"].dropna().unique().tolist())
    for tf, d in edges.groupby("tf"):
        for lab in ["up_in_TFR","up_in_Relapse","near_equal"]:
            genes = d.loc[d["module_call"]==lab, "target"].dropna().unique().tolist()
            if len(genes) < 5: continue
            try:
                enr = gp.enrichr(gene_list=genes, gene_sets=["GO_Biological_Process_2021"],
                                 background=bg, cutoff=1.0, outdir=None, no_plot=True)
                res = enr.results.sort_values("Adjusted P-value").head(25)
                res.to_csv(os.path.join(GO_DIR, f"{tf}__{lab}__GO_BP.csv"), index=False)
            except Exception:
                pass

print("Edges_kept", edges.shape[0])
print("Unique_TFs", len(tfs))
print("Selected_TFs", len(selected_tfs))
print("TF_TF_edges", tf_tf.shape[0])
print("Centrality_TFs", cent_tf.shape[0])
print("Pseudotime_sig_TFs", int(pt_df["sig_in_any_lineage"].sum()))
