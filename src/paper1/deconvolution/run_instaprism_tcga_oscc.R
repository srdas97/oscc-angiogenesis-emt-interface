suppressPackageStartupMessages({
    library(InstaPrism)
})

ROOT <- "/blue/rcstudents/sr.das/oscc_project"

bulk_file <- file.path(
    ROOT,
    "data_processed_new",
    "tcga_rna_oscc.csv"
)

sc_file <- file.path(
    ROOT,
    "data_processed_new",
    "puram_GSE103322",
    "puram_expression.csv.gz"
)

meta_file <- file.path(
    ROOT,
    "data_processed_new",
    "puram_GSE103322",
    "puram_metadata.csv"
)

outdir <- file.path(
    ROOT,
    "results",
    "03_deconvolution_input"
)

dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

cat("=============================================\n")
cat(" STEP 3 — InstaPrism TCGA OSCC deconvolution\n")
cat("=============================================\n\n")

# ---------------------------------------------------------
# 1. Bulk TCGA expression
# ---------------------------------------------------------

cat("Loading TCGA bulk expression...\n")

bulk <- read.csv(
    bulk_file,
    row.names=1,
    check.names=FALSE
)

bulk <- as.matrix(bulk)
storage.mode(bulk) <- "numeric"

cat(
    "Bulk original dimensions:",
    nrow(bulk), "genes x",
    ncol(bulk), "samples\n"
)

# Xena HiSeqV2:
# log2(RSEM normalized expression + 1)
#
# Invert transformation to linear RSEM-like abundance.
bulk_linear <- (2^bulk) - 1

bulk_linear[!is.finite(bulk_linear)] <- 0
bulk_linear[bulk_linear < 0] <- 0

cat(
    "Bulk linearized range:",
    range(bulk_linear, na.rm=TRUE),
    "\n"
)

# ---------------------------------------------------------
# 2. Puram single-cell expression
# ---------------------------------------------------------

cat("\nLoading Puram single-cell expression...\n")

sc <- read.csv(
    gzfile(sc_file),
    row.names=1,
    check.names=FALSE
)

sc <- as.matrix(sc)
storage.mode(sc) <- "numeric"

meta <- read.csv(
    meta_file,
    check.names=FALSE,
    stringsAsFactors=FALSE
)

stopifnot("cell_id" %in% colnames(meta))
stopifnot("cell_type" %in% colnames(meta))

rownames(meta) <- meta$cell_id

common_cells <- intersect(
    colnames(sc),
    rownames(meta)
)

sc <- sc[, common_cells, drop=FALSE]
meta <- meta[common_cells, , drop=FALSE]

cat(
    "Puram classified cells:",
    ncol(sc),
    "\n"
)

# Puram processed values approximately:
# log2(TPM/10 + 1)
#
# Back-transform to TPM-like abundance.
sc_linear <- 10 * ((2^sc) - 1)

sc_linear[!is.finite(sc_linear)] <- 0
sc_linear[sc_linear < 0] <- 0

# ---------------------------------------------------------
# 3. Cell labels
# ---------------------------------------------------------

cell_type <- as.character(meta$cell_type)

# Merge tiny '-Fibroblast' annotation into Fibroblast.
cell_type[cell_type == "-Fibroblast"] <- "Fibroblast"

tab <- table(cell_type)

cat("\nCell-type counts before filtering:\n")
print(tab)

# Exclude compartments with fewer than 20 cells.
keep_types <- names(tab)[tab >= 20]
keep_cells <- cell_type %in% keep_types

sc_linear <- sc_linear[, keep_cells, drop=FALSE]
cell_type <- cell_type[keep_cells]

cat("\nCell types used:\n")
print(table(cell_type))

# InstaPrism requires a state label as well.
# Use a unique state identifier within each annotated type.
cell_state <- paste0(
    cell_type,
    "_state"
)

# ---------------------------------------------------------
# 4. Intersect genes
# ---------------------------------------------------------

genes <- intersect(
    rownames(bulk_linear),
    rownames(sc_linear)
)

cat(
    "\nGenes shared between bulk and Puram:",
    length(genes),
    "\n"
)

if (length(genes) < 5000) {
    stop("Too few shared genes.")
}

bulk_use <- bulk_linear[
    genes,
    ,
    drop=FALSE
]

sc_use <- sc_linear[
    genes,
    ,
    drop=FALSE
]

# Remove genes with zero abundance across either dataset.
keep_gene <- (
    rowSums(bulk_use, na.rm=TRUE) > 0 &
    rowSums(sc_use, na.rm=TRUE) > 0
)

bulk_use <- bulk_use[
    keep_gene,
    ,
    drop=FALSE
]

sc_use <- sc_use[
    keep_gene,
    ,
    drop=FALSE
]

cat(
    "Genes after zero-expression filtering:",
    nrow(bulk_use),
    "\n"
)

# ---------------------------------------------------------
# 5. Prepare InstaPrism reference
# ---------------------------------------------------------

cat("\nPreparing InstaPrism reference...\n")

ref <- refPrepare(
    sc_Expr = sc_use,
    cell.type.labels = cell_type,
    cell.state.labels = cell_state,
    pseudo.min = 1e-08
)

cat("Reference preparation complete.\n")

# ---------------------------------------------------------
# 6. Deconvolution
# ---------------------------------------------------------

cat("\nRunning InstaPrism...\n")
cat(
    "Samples:",
    ncol(bulk_use),
    "\n"
)

set.seed(42)

deconv_res <- InstaPrism(
    bulk_Expr = bulk_use,
    refPhi_cs = ref,
    filter = TRUE,
    pseudo.min = 1e-08,
    verbose = TRUE,
    convergence.plot = FALSE,
    n.core = 4,
    input_type = "refPhi_cs"
)

cat("\nInstaPrism completed.\n")

# ---------------------------------------------------------
# 7. Extract cell-type fractions
# ---------------------------------------------------------

fractions <- t(
    deconv_res@Post.ini.ct@theta
)

fractions <- as.data.frame(
    fractions,
    check.names=FALSE
)

fractions$sample_id <- rownames(fractions)

fractions <- fractions[
    ,
    c(
        "sample_id",
        setdiff(
            colnames(fractions),
            "sample_id"
        )
    )
]

outfile <- file.path(
    outdir,
    "tcga_oscc_instaprism_fractions.csv"
)

write.csv(
    fractions,
    outfile,
    row.names=FALSE
)

# ---------------------------------------------------------
# 8. Basic QC
# ---------------------------------------------------------

frac_cols <- setdiff(
    colnames(fractions),
    "sample_id"
)

frac_matrix <- as.matrix(
    fractions[, frac_cols, drop=FALSE]
)

storage.mode(frac_matrix) <- "numeric"

sums <- rowSums(
    frac_matrix,
    na.rm=TRUE
)

cat("\n=============================================\n")
cat(" FRACTION QC\n")
cat("=============================================\n")

cat(
    "Fraction table:",
    nrow(fractions),
    "samples x",
    length(frac_cols),
    "cell types\n"
)

cat(
    "Fraction-sum min:",
    min(sums),
    "\n"
)

cat(
    "Fraction-sum median:",
    median(sums),
    "\n"
)

cat(
    "Fraction-sum max:",
    max(sums),
    "\n"
)

cat("\nMean inferred fractions:\n")

means <- sort(
    colMeans(
        frac_matrix,
        na.rm=TRUE
    ),
    decreasing=TRUE
)

print(means)

qc <- data.frame(
    sample_id = fractions$sample_id,
    fraction_sum = sums
)

write.csv(
    qc,
    file.path(
        outdir,
        "tcga_oscc_instaprism_fraction_qc.csv"
    ),
    row.names=FALSE
)

saveRDS(
    deconv_res,
    file.path(
        outdir,
        "tcga_oscc_instaprism_result.rds"
    )
)

cat("\nSaved fractions:\n")
cat(outfile, "\n")

cat("\nSaved full InstaPrism object.\n")
cat("\nSTEP 3 DECONVOLUTION COMPLETE\n")
