# Score a fleet with the CNAIM package, one pole per call, as its API requires.
# Usage  Rscript bench_cnaim.R fleet.csv out.csv [cores]
if (!requireNamespace("CNAIM", quietly = TRUE)) install.packages("CNAIM", repos = "https://cloud.r-project.org")
suppressMessages({library(CNAIM); library(parallel)})
a <- commandArgs(TRUE)
cores <- if (length(a) > 2) as.integer(a[3]) else 1L
f <- read.csv(a[1], stringsAsFactors = FALSE)
observed <- list(
  visual_pole_cond = list("Condition Criteria: Pole Top Rot Present?" = "Default"),
  pole_leaning = list("Condition Criteria: Pole Leaning?" = "Default"),
  bird_animal_damage = list("Condition Criteria: Bird/Animal Damage?" = "Default"),
  top_rot = list("Condition Criteria: Pole Top Rot Present?" = "Default"))
score <- function(i) {
  r <- pof_poles(
    pole_asset_category = f$category[i], sub_division = "Wood", placement = "Outdoor",
    altitude_m = f$altitude_m[i], distance_from_coast_km = f$coast_km[i],
    corrosion_category_index = f$corrosion[i], age = f$age[i],
    measured_condition_inputs = list(pole_decay = list(
      "Condition Criteria: Degree of Decay/Deterioration" = f$decay_band[i])),
    observed_condition_inputs = observed)
  c(r$pof, r$chs)
}
t <- system.time(out <- mclapply(seq_len(nrow(f)), score, mc.cores = cores))
out <- do.call(rbind, out)
write.csv(data.frame(pole_id = f$pole_id, pof = out[, 1], health = out[, 2]), a[2], row.names = FALSE)
cat(sprintf("CNAIM %s poles=%d cores=%d seconds=%.2f\n", packageVersion("CNAIM"), nrow(f), cores, t["elapsed"]))
