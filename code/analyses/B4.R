suppressPackageStartupMessages({library(lme4); library(lmerTest); library(emmeans); library(pbkrtest); library(jsonlite)})
out <- "outputs/B4"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
options(contrasts = c("contr.sum", "contr.poly"), width = 200)
sink(file.path(out, "B4_full_output.txt"), split = TRUE)

## ---- Data (identical construction to robustness_models.R section 5 / null_effect_cis.R) ----
infile <- "data/experiment_2/trials.csv"
atm <- read.csv(infile)
atm$rep <- atm$corrected_error_distance * sign(atm$angle_diff_rdk1_rdk2)  # sign-normalized: + = repulsion
atm$abs <- abs(atm$angle_diff_rdk1_rdk2)
atm$Validity <- ifelse(atm$Congruence == "congruent", "valid", "invalid")
atm$Predictiveness <- ifelse(atm$Experiment == "65-congruent", "65%", "80%")
cat("Input:", infile, "\nTrials:", nrow(atm), " Participants:", length(unique(atm$participant)), "\n")
cat("Outcome: rep = corrected_error_distance * sign(angle_diff_rdk1_rdk2); averaged per participant x condition x |angle| cell\n")
cat("Coding: contr.sum; REML; Type III F tests (lmerTest)\n\n")

models <- list(Predictiveness = "Predictiveness", Correctness = "Validity")
res <- list(); all_anova <- list(); all_contr <- list(); all_emm <- list()

for (nm in names(models)) {
  fct <- models[[nm]]
  cell <- aggregate(atm$rep, list(participant = atm$participant, cond = atm[[fct]], abs = atm$abs), mean)
  ntr  <- aggregate(atm$rep, list(participant = atm$participant, cond = atm[[fct]], abs = atm$abs), length)
  names(cell)[4] <- "rep"; cell$n_trials <- ntr$x
  cell$participant <- factor(cell$participant); cell$cond <- factor(cell$cond); cell$abs <- factor(cell$abs)
  write.csv(cell, file.path(out, paste0("cells_", nm, ".csv")), row.names = FALSE)
  cat("==================================================================\n")
  cat("MODEL:", nm, "(", fct, ") x |angle|  -- cells:", nrow(cell), "; participants:", nlevels(cell$participant),
      "; trials per cell: min", min(cell$n_trials), "median", median(cell$n_trials), "max", max(cell$n_trials), "\n")
  print(table(cell$cond, cell$abs))

  fits <- list(
    `RE-B (1|participant)+(1|participant:cond)` = lmer(rep ~ cond * abs + (1 | participant) + (1 | participant:cond), data = cell, REML = TRUE))

  for (re in names(fits)) {
    m <- fits[[re]]
    cat("\n------------------------------------------------------------------\n", nm, "|", re, "\n")
    cat("Singular:", isSingular(m), " Convergence msgs:", paste(m@optinfo$conv$lme4$messages, collapse = "; "), "\n")
    print(summary(m)$coefficients)
    cat("\nVariance components:\n"); print(as.data.frame(VarCorr(m)))
    for (ddf in c("Satterthwaite", "Kenward-Roger")) {
      a <- as.data.frame(anova(m, type = 3, ddf = ddf))
      a <- data.frame(model = nm, re = re, ddf = ddf, term = rownames(a), NumDF = a$NumDF, DenDF = a$DenDF,
                      F = a[["F value"]], p = a[["Pr(>F)"]])
      cat("\nType III ANOVA (", ddf, "):\n"); print(a[, -(1:3)], row.names = FALSE, digits = 6)
      all_anova[[length(all_anova) + 1]] <- a

      mode <- if (ddf == "Satterthwaite") "satterthwaite" else "kenward-roger"
      e_c <- emmeans(m, ~cond, lmer.df = mode)
      e_ca <- emmeans(m, ~cond | abs, lmer.df = mode)
      e_a <- emmeans(m, ~abs, lmer.df = mode)
      pc <- as.data.frame(confint(pairs(e_c), level = 0.95)); pt <- as.data.frame(test(pairs(e_c)))
      pc$t.ratio <- pt$t.ratio; pc$p.value <- pt$p.value
      pca <- as.data.frame(confint(pairs(e_ca), level = 0.95)); pta <- as.data.frame(test(pairs(e_ca)))
      pca$t.ratio <- pta$t.ratio; pca$p.value <- pta$p.value
      pa <- summary(pairs(e_a, adjust = "holm"), infer = c(TRUE, TRUE))
      cat("\nEMMs by condition (", mode, "df):\n"); print(as.data.frame(confint(e_c)), row.names = FALSE)
      cat("\nCondition contrast, averaged over |angle| (95% CI, unadjusted):\n"); print(pc, row.names = FALSE)
      cat("\nCondition contrast at each |angle| (95% CI, unadjusted):\n"); print(pca, row.names = FALSE)
      cat("\nEMMs by condition x |angle|:\n"); print(as.data.frame(confint(e_ca)), row.names = FALSE)
      cat("\nEMMs by |angle| and Holm-adjusted pairwise |angle| contrasts:\n")
      print(as.data.frame(confint(e_a)), row.names = FALSE); print(as.data.frame(pa), row.names = FALSE)

      tag <- data.frame(model = nm, re = re, df_method = mode)
      all_contr[[length(all_contr) + 1]] <- cbind(tag, scope = "averaged over |angle|", abs = NA, pc)
      all_contr[[length(all_contr) + 1]] <- cbind(tag, scope = "at |angle|", pca)
      all_emm[[length(all_emm) + 1]] <- cbind(tag, as.data.frame(confint(e_ca)))
      all_emm[[length(all_emm) + 1]] <- cbind(tag, abs = "averaged", as.data.frame(confint(e_c)))
    }
    res[[nm]][[re]] <- list(singular = isSingular(m), nobs = nobs(m), fixed = as.data.frame(summary(m)$coefficients),
                            varcorr = as.data.frame(VarCorr(m)))
  }
}
bind <- function(l) { cols <- unique(unlist(lapply(l, names))); do.call(rbind, lapply(l, function(d) { d[setdiff(cols, names(d))] <- NA; d[cols] })) }
write.csv(bind(all_anova), file.path(out, "anova_type3_all.csv"), row.names = FALSE)
write.csv(bind(all_contr), file.path(out, "condition_contrasts_95CI.csv"), row.names = FALSE)
write.csv(bind(all_emm), file.path(out, "emmeans_95CI.csv"), row.names = FALSE)
write_json(res, file.path(out, "model_details.json"), pretty = TRUE, auto_unbox = TRUE, digits = 10, dataframe = "rows")
cat("\n"); print(sessionInfo())
sink()