suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(dplyr)
  library(tibble)
  library(data.table)
  library(dorothea)
  library(viper)
  library(STRINGdb)
})

BASE_DIR <- "/Users/santoshiborra/Downloads/NK_export_scvi"
SEURAT_RDS <- file.path(BASE_DIR, "nk_seurat.rds")
OUT_DIR <- file.path(BASE_DIR, "scorpion_out"); dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

CONF_LEVELS <- c("A","B","C")
STRING_SCORE_MIN <- 700L
SCORPION_ALPHA <- 0.05
SCORPION_LAMBDA <- 0.10
SCORPION_NITER <- 150L

nk <- readRDS(SEURAT_RDS)
DefaultAssay(nk) <- "RNA"
if (!"counts" %in% slotNames(nk@assays$RNA)) stop()
mat <- nk@assays$RNA@counts
if (!is(mat, "dgCMatrix")) mat <- as(as.matrix(mat), "dgCMatrix")

genes <- rownames(mat)
genes <- make.unique(genes)
rownames(mat) <- genes

data(dorothea_hs, package = "dorothea")
reg <- dorothea_hs %>%
  filter(confidence %in% CONF_LEVELS) %>%
  select(tf, target, mor, confidence) %>%
  distinct()

reg <- reg %>% filter(tf %in% genes, target %in% genes)

string_db <- STRINGdb$new(version = "12", species = 9606, score_threshold = 0, input_directory = "")
tf_genes <- unique(reg$tf)

map_df <- string_db$map(data.frame(gene=tf_genes), "gene", removeUnmappedRows = TRUE)
tf_map <- map_df %>% select(gene, STRING_id)

ppi <- string_db$get_interactions(map_df$STRING_id) %>%
  as_tibble() %>%
  mutate(combined_score = as.integer(combined_score)) %>%
  filter(combined_score >= STRING_SCORE_MIN)

id2gene <- tf_map %>% select(STRING_id, gene)
ppi_named <- ppi %>%
  left_join(id2gene, by = c("from" = "STRING_id")) %>%
  rename(tf1 = gene) %>%
  left_join(id2gene, by = c("to" = "STRING_id")) %>%
  rename(tf2 = gene) %>%
  filter(!is.na(tf1), !is.na(tf2)) %>%
  distinct(tf1, tf2, combined_score)

fwrite(reg, file.path(OUT_DIR, "prior_tf_target_dorothea.csv"))
fwrite(ppi_named, file.path(OUT_DIR, "prior_tftf_string700.csv"))

norm <- Seurat::GetAssayData(nk, slot = "data", assay = "RNA")
regulons <- dorothea::df2regulon(reg %>% select(tf, target, mor))
tfact <- viper::viper(as.matrix(norm), regulons, method = "none", minsize = 5)
write.csv(tfact, file.path(OUT_DIR, "scorpion_activity.csv"), quote = FALSE)

has_scorpion <- requireNamespace("scorpion", quietly = TRUE) || requireNamespace("SCORPION", quietly = TRUE)

edges_out <- file.path(OUT_DIR, "scorpion_edges.csv")

if (has_scorpion) {
  pkg <- if (requireNamespace("scorpion", quietly = TRUE)) "scorpion" else "SCORPION"

  run_fit <- NULL
  if (pkg == "scorpion") {
    run_fit <- try({
      getNamespace("scorpion")$scorpion(
        expr = mat,
        tf_target = reg %>% select(tf, target, mor),
        ppi = ppi_named %>% select(tf1, tf2, combined_score),
        alpha = SCORPION_ALPHA,
        lambda = SCORPION_LAMBDA,
        n_iter = SCORPION_NITER,
        verbose = FALSE
      )
    }, silent = TRUE)
  } else {
    run_fit <- try({
      getNamespace("SCORPION")$run_scorpion(
        expr = mat,
        tf_target = reg %>% select(tf, target, mor),
        ppi = ppi_named %>% select(tf1, tf2, combined_score),
        alpha = SCORPION_ALPHA,
        lambda = SCORPION_LAMBDA,
        n_iter = SCORPION_NITER,
        verbose = FALSE
      )
    }, silent = TRUE)
  }

  if (!inherits(run_fit, "try-error") && !is.null(run_fit)) {
    edges <- NULL
    if (!is.null(run_fit$edges)) {
      edges <- run_fit$edges
    } else if (!is.null(run_fit$network)) {
      edges <- run_fit$network
    }
    if (!is.null(edges)) {
      edges <- as_tibble(edges) %>%
        rename_with(tolower) %>%
        rename(tf = any_of(c("tf","source","from")),
               target = any_of(c("target","to","sink")),
               weight = any_of(c("weight","w"))) %>%
        select(tf, target, weight, any_of("mor")) %>%
        distinct()
      fwrite(edges, edges_out)
    } else {
      stop()
    }
  } else {
    stop()
  }
} else {
  stop()
}
