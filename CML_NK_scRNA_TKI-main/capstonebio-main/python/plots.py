#!/usr/bin/env python3
import os, numpy as np, pandas as pd, scanpy as sc
from celltypist import models, annotate
import matplotlib.pyplot as plt, seaborn as sns

base = "/Users/santoshiborra/Downloads/NK_export_scvi"
figdir = os.path.join(base, "figures"); os.makedirs(figdir, exist_ok=True)
adata  = sc.read_h5ad(os.path.join(base, "adata_scvi.h5ad"))
assert "X_scVI" in adata.obsm, "X_scVI missing; run scVI first"

model_path = models.Model.load(models.default_model("Immune_All_Low"))
pred = annotate(adata, model=model_path, majority_voting=True)
adata.obs["celltypist_label"] = pred.predicted_labels.values

is_nk = adata.obs["celltypist_label"].str.contains("NK", case=False, na=False)
nk = adata[is_nk].copy()

sc.pp.neighbors(nk, use_rep="X_scVI", n_neighbors=15)
sc.tl.umap(nk)
sc.tl.leiden(nk, resolution=0.3, key_added="cluster_use")
nk.obs["cluster_use"] = nk.obs["cluster_use"].astype("category")
#alter the markers list with this to see different genes, 
#"NCAM1","FCGR3A","NCR1","KLRD1","XCL1","XCL2","SELL","FOS","CD69","PMAIP1","DNAJB6","FTH1","STRAP","DSTN","TMA7","ZEB2","CXCR4","IL7R","CCR7","RAC2","GZMA","UCP2","JUN", "PIK3R1","LGALS1","RPS4Y1","CD52","HLA-DRA","HLA-DRB1"
markers = []
sc.pl.umap(nk, color=["cluster_use","patient_id","outcome_group","timepoint"], wspace=0.3, frameon=False, save=None)
sc.pl.dotplot(nk, markers, groupby="cluster_use", standard_scale="var", dendrogram=False, save=None)

def stackplot(df, cat, outfile):
    tab = (df.obs.groupby([cat,"cluster_use"]).size().unstack(fill_value=0))
    (tab.div(tab.sum(1),0)*100).plot(kind="bar", stacked=True, figsize=(10,4))
    plt.ylabel("% of NK"); plt.tight_layout(); plt.savefig(outfile, dpi=300); plt.close()

stackplot(nk, "sample_id", os.path.join(figdir,"comp_per_sample.png"))
stackplot(nk, "patient_id", os.path.join(figdir,"comp_per_patient.png"))

nk.obs["timepoint_simplified"] = nk.obs["timepoint"].astype(str).replace(
    {"baseline_on_tki":"baseline","m6_post_stop":"6m","m12_post_stop":"12m"})
nk.obs["combined_group"] = nk.obs["timepoint_simplified"].astype(str)+"_"+nk.obs["outcome_group"].astype(str)

abund = (nk.obs.groupby(["patient_id","combined_group","cluster_use"]).size().reset_index(name="n"))
tot   = (nk.obs.groupby(["patient_id","combined_group"]).size().reset_index(name="N"))
abund = abund.merge(tot, on=["patient_id","combined_group"]); abund["frac"] = abund["n"]/abund["N"]*100

def box_for(clu, outfile):
    d = abund[abund["cluster_use"]==clu].copy()
    if d.empty: return
    plt.figure(figsize=(9,4)); sns.boxplot(d,x="combined_group",y="frac",palette="Set2")
    sns.stripplot(d,x="combined_group",y="frac",color="black",size=2,alpha=0.6)
    plt.ylabel("% NK in cluster"); plt.xticks(rotation=60); plt.tight_layout(); plt.savefig(outfile, dpi=300); plt.close()

for c,out in [("1","box_cluster1.png"),("5","box_cluster5.png"),("3","box_cluster3.png")]:
    box_for(c, os.path.join(figdir, out))

nk.write(os.path.join(base,"nk_reclustered.h5ad"), compression="gzip")
print("NK_cells:", nk.n_obs)
print("NK_clusters:", nk.obs["cluster_use"].nunique())
