suppressPackageStartupMessages({
  library(minfi)
  library(IlluminaHumanMethylation450kanno.ilmn12.hg19)
})

anno <- minfi::getAnnotation(
  IlluminaHumanMethylation450kanno.ilmn12.hg19
)

anno_df <- as.data.frame(anno)
anno_df$Name <- rownames(anno_df)

outdir <- "/blue/rcstudents/sr.das/oscc_project/data_raw/annotation"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

outfile <- file.path(outdir, "450k_annotation.csv")
write.csv(anno_df, outfile, row.names = FALSE)

cat("Saved:", outfile, "\n")
cat("Rows:", nrow(anno_df), "\n")
cat("Cols:", ncol(anno_df), "\n")
print(colnames(anno_df))
