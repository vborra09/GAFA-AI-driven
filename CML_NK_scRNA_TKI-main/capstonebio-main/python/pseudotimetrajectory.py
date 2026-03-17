import os, numpy as np, pandas as pd, scanpy as sc, matplotlib.pyplot as plt, seaborn as sns, scipy.sparse as sp
from scipy.stats import spearmanr, mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests
from pygam import LinearGAM, s
import plotly.graph_objects as go

BASE = "/Users/santoshiborra/Downloads/NK_export_scvi"
IN_H5AD = f"{BASE}/nk_filt_fullraw.h5ad"
OUT = f"{BASE}/pstime_out"
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{OUT}/figs", exist_ok=True); os.makedirs(f"{OUT}/csv", exist_ok=True)

ad = sc.read_h5ad(IN_H5AD)
if "X_scVI" in ad.obsm: use_rep = "X_scVI"
elif "X_pca" in ad.obsm: use_rep = "X_pca"
else: use_rep = None
if "cluster_use" not in ad.obs.columns: ad.obs["cluster_use"] = ad.obs["leiden"].astype(str)
ad.obs["cluster_use"] = ad.obs["cluster_use"].astype(str)
for c in ["patient_id","sample_id","outcome_group","timepoint"]:
    if c in ad.obs.columns: ad.obs[c] = ad.obs[c].astype(str)
root_cluster = "5"
lineage_501 = ["5","0","1"]
lineage_503 = ["5","0","3"]

def subset_by_path(a, path):
    m = a.obs["cluster_use"].isin(path)
    return a[m].copy()

def compute_dpt(a, rep, n_neighbors=30):
    b = a.copy()
    if rep is not None and rep in b.obsm:
        sc.pp.neighbors(b, use_rep=rep, n_neighbors=n_neighbors)
    else:
        sc.pp.scale(b, max_value=10)
        sc.tl.pca(b, svd_solver="arpack")
        sc.pp.neighbors(b, n_neighbors=n_neighbors, n_pcs=30)
    sc.tl.diffmap(b)
    rc = b.obs_names[b.obs["cluster_use"] == root_cluster]
    b.uns["iroot"] = 0 if len(rc)==0 else int(np.where(b.obs_names==rc[0])[0][0])
    sc.tl.dpt(b)
    return b

def scale01(x):
    x = np.asarray(x).astype(float)
    mn = np.nanmin(x); mx = np.nanmax(x)
    if mx-mn==0: return np.zeros_like(x)
    return (x - mn) / (mx - mn)

ad501 = subset_by_path(ad, lineage_501)
ad503 = subset_by_path(ad, lineage_503)
ad501 = compute_dpt(ad501, use_rep)
ad503 = compute_dpt(ad503, use_rep)
ad.obs["pseudotime_501"] = np.nan
ad.obs["pseudotime_503"] = np.nan
ad.obs.loc[ad501.obs_names,"pseudotime_501"] = ad501.obs["dpt_pseudotime"].values
ad.obs.loc[ad503.obs_names,"pseudotime_503"] = ad503.obs["dpt_pseudotime"].values
ad.obs["pseudotime_501_scaled"] = scale01(ad.obs["pseudotime_501"].values)
ad.obs["pseudotime_503_scaled"] = scale01(ad.obs["pseudotime_503"].values)
ad.write(f"{OUT}/nk_with_pseudotime.h5ad")

plt.figure(figsize=(9,4))
ax=plt.subplot(1,2,1); sc.pl.umap(ad, color="pseudotime_501_scaled", show=False, ax=ax); ax.set_title("pseudotime_501_scaled")
ax=plt.subplot(1,2,2); sc.pl.umap(ad, color="pseudotime_503_scaled", show=False, ax=ax); ax.set_title("pseudotime_503_scaled")
plt.tight_layout(); plt.savefig(f"{OUT}/figs/umap_pseudotimes.png", dpi=300); plt.close()

def occupancy_by_bins(a, pt_col, group_col, bins=20):
    d = a.obs[[pt_col, group_col]].copy()
    d = d[np.isfinite(pd.to_numeric(d[pt_col], errors="coerce"))]
    edges = np.linspace(0,1,bins+1)
    d["bin"] = np.digitize(pd.to_numeric(d[pt_col], errors="coerce"), edges)-1
    t = pd.crosstab(d["bin"], d[group_col], normalize="index")
    return t, edges

occ501,_ = occupancy_by_bins(ad, "pseudotime_501_scaled", "outcome_group", bins=20)
occ503,_ = occupancy_by_bins(ad, "pseudotime_503_scaled", "outcome_group", bins=20)
occ501.to_csv(f"{OUT}/csv/occupancy_501.csv")
occ503.to_csv(f"{OUT}/csv/occupancy_503.csv")

plt.figure(figsize=(12,3.5))
plt.subplot(1,2,1); occ501.plot(kind="line", marker="o", ax=plt.gca()); plt.title("Lineage 501 – smoothed occupancy"); plt.xlabel("Bins"); plt.ylabel("Proportion")
plt.subplot(1,2,2); occ503.plot(kind="line", marker="o", ax=plt.gca()); plt.title("Lineage 503 – smoothed occupancy"); plt.xlabel("Bins"); plt.ylabel("Proportion")
plt.tight_layout(); plt.savefig(f"{OUT}/figs/occupancy_lines.png", dpi=300); plt.close()

def sankey_phase_terminal(a, pt_col, lineage_label, outcome_col="outcome_group", bins=3, term_quant=0.15):
    d = a.obs[[pt_col, outcome_col, "cluster_use"]].copy()
    d = d[np.isfinite(pd.to_numeric(d[pt_col], errors="coerce"))]
    x = pd.to_numeric(d[pt_col], errors="coerce").values
    ql = np.quantile(x, term_quant); qh = np.quantile(x, 1-term_quant)
    term = np.where(x<=ql, "intermediate", np.where(x>=qh, f"{lineage_label}.term", "mid"))
    d["phase"] = np.where(term=="mid","mid", np.where(term=="intermediate","early","late"))
    d["terminal"] = np.where(term=="mid","intermediate", np.where(term=="intermediate","intermediate", f"{lineage_label}.term"))
    d["src1"] = d[outcome_col]; d["mid1"]=d["phase"]; d["dst1"]=d["terminal"]
    t1 = d.groupby(["src1","mid1"]).size().reset_index(name="value")
    t2 = d.groupby(["mid1","dst1"]).size().reset_index(name="value")
    nodes = pd.Index(sorted(set(t1["src1"])|set(t1["mid1"])|set(t2["dst1"]))).tolist()
    idx = {k:i for i,k in enumerate(nodes)}
    l1 = dict(source=t1["src1"].map(idx), target=t1["mid1"].map(idx), value=t1["value"])
    l2 = dict(source=t2["mid1"].map(idx), target=t2["dst1"].map(idx), value=t2["value"])
    fig = go.Figure(data=[go.Sankey(node=dict(label=nodes), link=dict(
        source=list(l1["source"])+list(l2["source"]),
        target=list(l1["target"])+list(l2["target"]),
        value=list(l1["value"])+list(l2["value"])
    ))])
    fig.write_html(f"{OUT}/figs/sankey_{lineage_label}.html")
    try:
        fig.write_image(f"{OUT}/figs/sankey_{lineage_label}.png", scale=2)
    except Exception:
        pass

sankey_phase_terminal(ad501, "pseudotime_501_scaled", "L501")
sankey_phase_terminal(ad503, "pseudotime_503_scaled", "L503")

def X(a, raw=False):
    m = a.raw.X if (raw and a.raw is not None) else a.X
    return m.toarray() if sp.issparse(m) else np.asarray(m)

def spearman_vs_pt(a, pt_col, top_n=3000, raw=False):
    M = X(a, raw=raw); genes = (a.raw.var_names if (raw and a.raw is not None) else a.var_names).to_list()
    pt = pd.to_numeric(a.obs[pt_col], errors="coerce").values
    m = np.isfinite(pt)
    if m.sum()<10: return pd.DataFrame()
    cor, pv = [], []
    for i in range(M.shape[1]):
        r, p = spearmanr(M[m, i], pt[m])
        cor.append(r); pv.append(p)
    df = pd.DataFrame({"gene":genes, "rho":cor, "p":pv})
    df["padj"] = multipletests(df["p"].fillna(1), method="fdr_bh")[1]
    df["abs_rho"] = df["rho"].abs()
    df = df.sort_values("abs_rho", ascending=False).head(top_n)
    return df

dyn501 = spearman_vs_pt(ad501, "pseudotime_501_scaled", top_n=2000, raw=True)
dyn503 = spearman_vs_pt(ad503, "pseudotime_503_scaled", top_n=2000, raw=True)
dyn501.to_csv(f"{OUT}/csv/dynamic_501.csv", index=False)
dyn503.to_csv(f"{OUT}/csv/dynamic_503.csv", index=False)

def branch_deg(a, pt_col, group_col, low_q=0.2, high_q=0.8, raw=True):
    M = X(a, raw=raw); genes = (a.raw.var_names if (raw and a.raw is not None) else a.var_names).to_list()
    pt = pd.to_numeric(a.obs[pt_col], errors="coerce").values
    grp = a.obs[group_col].astype(str).values
    l = pt<=np.nanquantile(pt, low_q); h = pt>=np.nanquantile(pt, high_q)
    g1 = (grp=="TFR"); g2 = np.isin(grp, ["early_relapse","EarlyRelapse","late_relapse","LateRelapse"])
    m_low1 = l & g1; m_low2 = l & g2; m_hi1 = h & g1; m_hi2 = h & g2
    res = []
    for i, g in enumerate(genes):
        x1 = M[m_low1, i]; x2 = M[m_low2, i]; y1 = M[m_hi1, i]; y2 = M[m_hi2, i]
        if np.sum(np.isfinite(x1))<5 or np.sum(np.isfinite(x2))<5 or np.sum(np.isfinite(y1))<5 or np.sum(np.isfinite(y2))<5:
            res.append((g,np.nan,np.nan,np.nan,np.nan)); continue
        t1, p1 = ttest_ind(x1, x2, equal_var=False)
        t2, p2 = ttest_ind(y1, y2, equal_var=False)
        res.append((g, p1, p2, np.nanmean(y1)-np.nanmean(y2), np.nanmean(x1)-np.nanmean(x2)))
    df = pd.DataFrame(res, columns=["gene","p_low","p_high","delta_high","delta_low"])
    df["padj_low"] = multipletests(df["p_low"].fillna(1), method="fdr_bh")[1]
    df["padj_high"] = multipletests(df["p_high"].fillna(1), method="fdr_bh")[1]
    return df

deg501 = branch_deg(ad501, "pseudotime_501_scaled", "outcome_group", raw=True)
deg503 = branch_deg(ad503, "pseudotime_503_scaled", "outcome_group", raw=True)
deg501.to_csv(f"{OUT}/csv/branch_deg_501.csv", index=False)
deg503.to_csv(f"{OUT}/csv/branch_deg_503.csv", index=False)

def pick_gam_genes(dyn_df, deg_df, k=60, frac_dyn=0.7):
    dyn_list = [] if dyn_df is None or dyn_df.empty else dyn_df.sort_values("abs_rho", ascending=False)["gene"].tolist()
    deg_list = []
    if deg_df is not None and not deg_df.empty:
        u = deg_df.sort_values("padj_high").head(k)["gene"].tolist()
        v = deg_df.sort_values("padj_low").head(k)["gene"].tolist()
        deg_list = u + v
    n_dyn = int(round(k*frac_dyn)); n_deg = k - n_dyn
    sel = []
    for g in dyn_list:
        if g not in sel: sel.append(g)
        if len(sel)>=n_dyn: break
    for g in deg_list:
        if g not in sel: sel.append(g)
        if len(sel)>=k: break
    return sel

gam_genes_501 = pick_gam_genes(dyn501, deg501, k=60, frac_dyn=0.7)
gam_genes_503 = pick_gam_genes(dyn503, deg503, k=60, frac_dyn=0.7)
pd.Series(gam_genes_501).to_csv(f"{OUT}/csv/gam_genes_501.txt", index=False, header=False)
pd.Series(gam_genes_503).to_csv(f"{OUT}/csv/gam_genes_503.txt", index=False, header=False)

def extract_matrix(a, genes, raw=True):
    if raw and a.raw is not None:
        idx = [i for i,g in enumerate(a.raw.var_names) if g in genes]
        Xg = X(a, raw=True)[:, idx]; glist = [a.raw.var_names[i] for i in idx]
    else:
        idx = [i for i,g in enumerate(a.var_names) if g in genes]
        Xg = X(a)[:, idx]; glist = [a.var_names[i] for i in idx]
    return Xg, glist

def gam_curve(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum()<30: return None, None
    Xgrid = np.linspace(0,1,200)
    gam = LinearGAM(s(0, n_splines=10)).fit(x[m][:,None], y[m])
    mu = gam.predict(Xgrid[:,None])
    return Xgrid, mu

def plot_gam_panel(a, pt_col, genes, tag):
    x = pd.to_numeric(a.obs[pt_col], errors="coerce").values
    Xg, gl = extract_matrix(a, genes, raw=True)
    n = len(gl); r = int(np.ceil(n/6)); c = 6 if n>=6 else n
    fig = plt.figure(figsize=(3*c, 2.6*r))
    for i,g in enumerate(gl):
        ax = fig.add_subplot(r,c,i+1)
        xi, yi = x, Xg[:,i]
        Xgrid, mu = gam_curve(scale01(xi), yi)
        if Xgrid is None:
            ax.axis("off"); continue
        ax.plot(Xgrid, mu, lw=2)
        ax.set_title(g, fontsize=9); ax.set_xlabel("Pseudotime"); ax.set_ylabel("Expr")
    plt.tight_layout()
    plt.savefig(f"{OUT}/figs/gam_panel_{tag}.png", dpi=300); plt.close()

plot_gam_panel(ad501, "pseudotime_501_scaled", gam_genes_501, "L501")
plot_gam_panel(ad503, "pseudotime_503_scaled", gam_genes_503, "L503")

def bidirectional_heatmap(a, pt_col, genes, tag, bins=40):
    x = pd.to_numeric(a.obs[pt_col], errors="coerce").values
    M, gl = extract_matrix(a, genes, raw=True)
    ix = np.argsort(x)
    Mz = (M[ix] - np.nanmean(M[ix],axis=0)) / (np.nanstd(M[ix],axis=0)+1e-9)
    plt.figure(figsize=(5, max(4,0.12*len(gl))))
    sns.heatmap(Mz.T, cmap="coolwarm", center=0, cbar_kws={"label":"z-score"})
    plt.yticks(np.arange(len(gl))+0.5, gl, fontsize=6)
    plt.xticks([])
    plt.title(f"Pseudotime heatmap {tag}")
    plt.savefig(f"{OUT}/figs/heatmap_{tag}.png", dpi=300); plt.close()

top50_501 = dyn501.sort_values("abs_rho", ascending=False).head(50)["gene"].tolist()
top50_503 = dyn503.sort_values("abs_rho", ascending=False).head(50)["gene"].tolist()
bidirectional_heatmap(ad501, "pseudotime_501_scaled", top50_501, "L501")
bidirectional_heatmap(ad503, "pseudotime_503_scaled", top50_503, "L503")

def branch_label(a, pt_col, q=0.85):
    x = pd.to_numeric(a.obs[pt_col], errors="coerce").values
    thr = np.nanquantile(x, q)
    lab = np.where(x>=thr, "terminal", np.where(x<=np.nanquantile(x,1-q), "intermediate", "mid"))
    return pd.Series(lab, index=a.obs_names)

ad.obs["L501_terminal"] = np.nan
ad.obs.loc[ad501.obs_names, "L501_terminal"] = branch_label(ad501, "pseudotime_501_scaled").values
ad.obs["L503_terminal"] = np.nan
ad.obs.loc[ad503.obs_names, "L503_terminal"] = branch_label(ad503, "pseudotime_503_scaled").values
ad.obs["lineage_label"] = np.where(ad.obs["pseudotime_501"].notna(),"L501", np.where(ad.obs["pseudotime_503"].notna(),"L503","other"))
ad.obs["terminal_label"] = np.where(ad.obs["lineage_label"]=="L501", np.where(ad.obs["L501_terminal"]=="terminal","L501_term","intermediate"),
                                    np.where(ad.obs["lineage_label"]=="L503", np.where(ad.obs["L503_terminal"]=="terminal","L503_term","intermediate"),"intermediate"))

tab = ad.obs.groupby(["sample_id","lineage_label"]).size().groupby(level=0).apply(lambda x: x/x.sum()).unstack().fillna(0)
tab.to_csv(f"{OUT}/csv/branch_occupancy_by_sample.csv")

plt.figure(figsize=(10,3))
(tab[["L501","L503"]].clip(0,1)).plot(kind="bar", stacked=True, width=0.9, ax=plt.gca(), colormap="tab20")
plt.xticks(rotation=60, ha="right"); plt.ylabel("Fraction"); plt.title("Branch occupancy per sample")
plt.tight_layout(); plt.savefig(f"{OUT}/figs/branch_occupancy_per_sample.png", dpi=300); plt.close()

def group_smooth(a, pt_col, group_col, bins=21, fname=""):
    d = a.obs[[pt_col, group_col]].copy()
    d = d[np.isfinite(pd.to_numeric(d[pt_col], errors="coerce"))]
    edges = np.linspace(0,1,bins); d["bin"]=np.digitize(pd.to_numeric(d[pt_col], errors="coerce"), edges)-1
    agg = d.groupby(["bin",group_col]).size().reset_index(name="n")
    tot = d.groupby("bin").size().rename("tot").reset_index()
    m = agg.merge(tot, on="bin"); m["prop"]=m["n"]/m["tot"]
    piv = m.pivot(index="bin", columns=group_col, values="prop").fillna(0)
    piv.to_csv(f"{OUT}/csv/{fname}.csv")
    plt.figure(figsize=(6,2.8))
    for c in piv.columns:
        plt.plot(piv.index, piv[c], label=c)
    plt.legend(frameon=False); plt.xlabel("Bins"); plt.ylabel("Proportion"); plt.title(fname.replace("_"," "))
    plt.tight_layout(); plt.savefig(f"{OUT}/figs/{fname}.png", dpi=300); plt.close()

group_smooth(ad501, "pseudotime_501_scaled", "outcome_group", fname="smooth_occ_L501")
group_smooth(ad503, "pseudotime_503_scaled", "outcome_group", fname="smooth_occ_L503")

def per_gene_association(a, pt_col, group_col):
    pt = pd.to_numeric(a.obs[pt_col], errors="coerce")
    grp = a.obs[group_col].astype(str)
    M = X(a, raw=True); genes = a.raw.var_names.to_list()
    res=[]
    for i,g in enumerate(genes):
        y = M[:,i]
        m = np.isfinite(pt) & np.isfinite(y)
        if m.sum()<50: res.append((g,np.nan,np.nan,np.nan,np.nan)); continue
        r,p = spearmanr(pt[m], y[m])
        g1 = grp[m]=="TFR"; g2 = np.isin(grp[m],["early_relapse","EarlyRelapse","late_relapse","LateRelapse"])
        if g1.sum()<20 or g2.sum()<20: t=np.nan; q=np.nan
        else:
            t,q = ttest_ind(y[m][g1], y[m][g2], equal_var=False)
        res.append((g,r,p,t,q))
    df = pd.DataFrame(res, columns=["gene","rho","p_rho","t_tfr_rel","p_tfr_rel"])
    df["padj_rho"]=multipletests(df["p_rho"].fillna(1), method="fdr_bh")[1]
    df["padj_tfr_rel"]=multipletests(df["p_tfr_rel"].fillna(1), method="fdr_bh")[1]
    return df

assoc501 = per_gene_association(ad501, "pseudotime_501_scaled", "outcome_group")
assoc503 = per_gene_association(ad503, "pseudotime_503_scaled", "outcome_group")
assoc501.to_csv(f"{OUT}/csv/gene_association_501.csv", index=False)
assoc503.to_csv(f"{OUT}/csv/gene_association_503.csv", index=False)

def save_top_tables():
    a1 = dyn501.sort_values("padj").head(100)[["gene","rho","padj"]]; a1.to_csv(f"{OUT}/csv/top_dynamic_501.csv", index=False)
    a2 = dyn503.sort_values("padj").head(100)[["gene","rho","padj"]]; a2.to_csv(f"{OUT}/csv/top_dynamic_503.csv", index=False)
    b1 = deg501.sort_values("padj_high").head(100)[["gene","delta_high","padj_high"]]; b1.to_csv(f"{OUT}/csv/top_branch_high_501.csv", index=False)
    b2 = deg503.sort_values("padj_high").head(100)[["gene","delta_high","padj_high"]]; b2.to_csv(f"{OUT}/csv/top_branch_high_503.csv", index=False)

save_top_tables()
