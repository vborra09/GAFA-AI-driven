#!/usr/bin/env python3
import os, scanpy as sc, scvi
base = "/Users/santoshiborra/Downloads/NK_export_scvi"
in_h5ad  = os.path.join(base, "adata_preprocessed.h5ad")
out_h5ad = os.path.join(base, "adata_scvi.h5ad")

adata = sc.read_h5ad(in_h5ad)
if "counts" not in adata.layers: adata.layers["counts"] = adata.X.copy()
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="batch_key")
model = scvi.model.SCVI(adata, n_layers=2, n_latent=20, gene_likelihood="nb")
model.train(max_epochs=200, check_val_every_n_epoch=10)

adata.obsm["X_scVI"] = model.get_latent_representation()
sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=15)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=1.0, key_added="leiden_global")

adata.write(out_h5ad, compression="gzip")
print("SCVI_latent_dim:", adata.obsm["X_scVI"].shape[1])
