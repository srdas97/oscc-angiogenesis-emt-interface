suppressPackageStartupMessages({
  library(minfi)
})

rda_path <- "/blue/rcstudents/sr.das/oscc_project/data_raw/xena/IlluminaHumanMethylation450kanno.ilmn12.hg19/data/IlluminaHumanMethylation450kanno.ilmn12.hg19.rda"

load(rda_path)

obj_name <- "IlluminaHumanMethylation450kanno.ilmn12.hg19"
obj <- get(obj_name)

anno <- getAnnotation(obj)
anno_df <- as.data.frame(anno)

anno_df$Name <- rownames(anno_df)

outdir <- "/blue/rcstudents/sr.das/oscc_project/data_raw/annotation"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

outfile <- file.path(outdir, "450k_annotation.csv")
write.csv(anno_df, outfile, row.names = FALSE)

cat("Saved:", outfile, "\n")
cat("Rows:", nrow(anno_df), "\n")
cat("Cols:", ncol(anno_df), "\n")
cat("Columns:\n")
print(colnames(anno_df))
