suppressPackageStartupMessages({
    library(estimate)
})

project <- "/blue/rcstudents/sr.das/oscc_project"

input_csv <- file.path(
    project,
    "data_processed_new",
    "tcga_rna_oscc.csv"
)

outdir <- file.path(
    project,
    "results",
    "01_estimate_input"
)

dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

# IMPORTANT:
# filterCommonGenes() expects a normal tab-delimited matrix,
# not a GCT file. It will create the filtered GCT itself.
input_txt <- file.path(
    outdir,
    "tcga_oscc_estimate_input.txt"
)

filtered_gct <- file.path(
    outdir,
    "tcga_oscc_expression_common_genes.gct"
)

score_gct <- file.path(
    outdir,
    "tcga_oscc_estimate_scores.gct"
)

score_csv <- file.path(
    outdir,
    "tcga_oscc_estimate_scores.csv"
)

# ------------------------------------------------------------
# Load TCGA OSCC expression matrix
# rows    = genes
# columns = samples
# ------------------------------------------------------------

x <- read.csv(
    input_csv,
    row.names=1,
    check.names=FALSE
)

cat(
    "Input dimensions:",
    nrow(x),
    "genes x",
    ncol(x),
    "samples\n"
)

if (anyNA(x)) {
    stop("Expression matrix contains missing values.")
}

# Ensure numeric matrix
x[] <- lapply(x, as.numeric)

# ------------------------------------------------------------
# ESTIMATE INPUT
# ------------------------------------------------------------

write.table(
    x,
    file=input_txt,
    sep="\t",
    quote=FALSE,
    col.names=NA
)

cat(
    "ESTIMATE input table written:",
    input_txt,
    "\n"
)

# ------------------------------------------------------------
# Match against ESTIMATE common-gene universe
# This function itself creates the GCT.
# ------------------------------------------------------------

filterCommonGenes(
    input.f=input_txt,
    output.f=filtered_gct,
    id="GeneSymbol"
)

cat(
    "Common-gene GCT written:",
    filtered_gct,
    "\n"
)

# ------------------------------------------------------------
# Calculate stromal, immune, and ESTIMATE scores
# ------------------------------------------------------------

estimateScore(
    input.ds=filtered_gct,
    output.ds=score_gct,
    platform="illumina"
)

cat(
    "ESTIMATE score GCT written:",
    score_gct,
    "\n"
)

# ------------------------------------------------------------
# Read ESTIMATE output
# ------------------------------------------------------------

scores <- read.delim(
    score_gct,
    skip=2,
    header=TRUE,
    check.names=FALSE,
    stringsAsFactors=FALSE
)

cat(
    "Score table dimensions:",
    nrow(scores),
    "rows x",
    ncol(scores),
    "columns\n"
)

print(scores[, seq_len(min(6, ncol(scores)))])

rownames(scores) <- scores[,1]

required <- c(
    "StromalScore",
    "ImmuneScore",
    "ESTIMATEScore"
)

missing_scores <- setdiff(
    required,
    rownames(scores)
)

if (length(missing_scores) > 0) {
    stop(
        paste(
            "Missing ESTIMATE rows:",
            paste(missing_scores, collapse=", ")
        )
    )
}

sample_columns <- colnames(scores)[-(1:2)]

# ------------------------------------------------------------
# Produce clean per-sample CSV for Python Step 1
# ------------------------------------------------------------

out <- data.frame(
    sample=sample_columns,
    StromalScore=as.numeric(
        scores["StromalScore", sample_columns]
    ),
    ImmuneScore=as.numeric(
        scores["ImmuneScore", sample_columns]
    ),
    ESTIMATEScore=as.numeric(
        scores["ESTIMATEScore", sample_columns]
    ),
    stringsAsFactors=FALSE
)

write.csv(
    out,
    score_csv,
    row.names=FALSE
)

cat("\n======================================\n")
cat("ESTIMATE COMPLETE\n")
cat("======================================\n")
cat("Samples:", nrow(out), "\n")
cat("Output:", score_csv, "\n\n")

print(head(out))

cat("\nScore summaries:\n")
print(
    summary(
        out[, c(
            "StromalScore",
            "ImmuneScore",
            "ESTIMATEScore"
        )]
    )
)
