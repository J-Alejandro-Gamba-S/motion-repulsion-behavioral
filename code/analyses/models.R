setwd("outputs")
suppressPackageStartupMessages({
  library(lme4); library(lmerTest); library(emmeans); library(car); library(jsonlite)
})
specs <- fromJSON("../code/analyses/model_specifications.json", simplifyVector=FALSE)
tables <- fromJSON("../code/analyses/model_tables.json", simplifyVector=FALSE)
dir.create("model_results", showWarnings=FALSE)
writeLines(capture.output(sessionInfo()), "R_session_info.txt")
as_rows <- function(x) {
  x <- as.data.frame(x)
  if (!"term" %in% colnames(x)) x <- cbind(term=rownames(x),x)
  rownames(x) <- NULL
  x
}

fit_one <- function(spec) {
  id <- spec$id
  cat("Fitting", id, "\n"); flush.console()
  e <- new.env(parent=globalenv())
  info <- tables[[spec$table]]
  d <- read.csv(info$path, stringsAsFactors=FALSE, check.names=FALSE)
  for (col in intersect(names(info$factors),names(d))) {
    levels <- info$factors[[col]]
    if (is.null(levels)) d[[col]] <- factor(d[[col]])
    else d[[col]] <- factor(d[[col]],levels=unlist(levels))
  }
  options(contrasts=c(if(spec$contrasts=="sum") "contr.sum" else "contr.treatment","contr.poly"))
  assign(spec$data_name,d,envir=e)
  warnings <- character(); messages <- character()
  capture <- function(expr) withCallingHandlers(expr,
    warning=function(w) { warnings <<- c(warnings,conditionMessage(w)); invokeRestart("muffleWarning") },
    message=function(m) { messages <<- c(messages,conditionMessage(m)); invokeRestart("muffleMessage") })
  result <- list(id=id, source=spec$source, source_line=spec$line, contrasts=getOption("contrasts"),
                 input_rows=nrow(d), input_participants=length(unique(d[[grep("^participant",names(d),value=TRUE)[1]]])))
  tryCatch({
    capture(eval(parse(text=spec$R_code),envir=e))
    m <- get(spec$model,envir=e)
    saveRDS(m,file.path("model_results",paste0(id,".rds")))
    result$formula <- deparse(formula(m))
    result$nobs <- nobs(m)
    result$singular <- isSingular(m,tol=1e-4)
    result$optimizer <- m@optinfo$optimizer
    result$optimizer_code <- m@optinfo$conv$opt
    result$convergence_messages <- m@optinfo$conv$lme4$messages
    gradient <- m@optinfo$derivs$gradient
    result$max_abs_gradient <- if(is.numeric(gradient)) max(abs(gradient)) else NA_real_
    result$gradient_available <- is.numeric(gradient)
    if (!is.null(m@optinfo$derivs$Hessian)) result$min_hessian_eigenvalue <- min(eigen(m@optinfo$derivs$Hessian,symmetric=TRUE,only.values=TRUE)$values)
    result$coefficients <- as_rows(coef(summary(m)))
    result$anova <- capture(as_rows(if (spec$glmm) car::Anova(m,type=3) else
                                  if(spec$test=="car") car::Anova(m,type=3,test.statistic="F") else anova(m,type=3)))
    result$dropped_fixed_columns <- attr(getME(m,"X"),"col.dropped")
    result$residual_variance <- sigma(m)^2
    result$random_effect_variances <- as.data.frame(VarCorr(m))
    saveRDS(m,file.path("model_results",paste0(id,".rds")))
    writeLines(capture.output(summary(m)),file.path("model_results",paste0(id,"_summary.txt")))
    # Follow-ups from the existing models; do not replace models with t-tests.
    result$followups <- list()
    if(id=="CL_precision") {
      result$followups$angle_tukey <- capture(as_rows(pairs(emmeans(m,~signed_angle),adjust="tukey")))
      ce <- emmeans(m,~Experiment)
      result$followups$condition_tukey <- capture(as_rows(pairs(ce,adjust="tukey")))
      result$followups$four_vs_others <- capture(as_rows(contrast(ce,list("4-properties vs others"=c(-1/3,-1/3,-1/3,1)))))
    }
    if(id=="ATM_attention") {
      ce <- emmeans(m,~Experiment|signed_angle)
      # Exact source implementation: adjust='holm' within by-angle groups.
      pair <- contrast(ce,method="pairwise",adjust="holm")
      result$followups$source_by_angle_holm <- capture(as_rows(summary(pair,infer=c(TRUE,TRUE))))
      # Expose the difference between source code and claimed six-test family.
      result$followups$global_six_angle_holm_diagnostic <- capture(as_rows(test(pair,by=NULL,adjust="holm")))
    }
    if(id %in% c("combined_MED","no1_MED","combined_frequency","no1_frequency")) {
      ce <- emmeans(m,~Side|AbsoluteAngle)
      pair <- contrast(ce,method="revpairwise",adjust="none")
      result$followups$side_contrasts_holm <- capture(as_rows(test(pair,by=NULL,adjust="holm")))
    }
    if(id=="ATM_property_cued") {
      # The manuscript describes all six angle-specific interactions, although
      # the current archived source explicitly follows up +30 and +90 only.
      # Report the six-angle family separately without changing the fitted model.
      joint <- do.call(rbind,lapply(levels(d$signed_angle),function(angle) {
        tab <- as.data.frame(joint_tests(emmeans(m,~Category*Validity,at=list(signed_angle=angle))))
        tab$angle <- angle; tab
      }))
      joint$holm_across_six <- NA_real_
      term_column <- if("model term" %in% names(joint)) "model term" else "model.term"
      interaction <- grep("Category:Validity",joint[[term_column]],fixed=TRUE)
      joint$holm_across_six[interaction] <- p.adjust(joint$p.value[interaction],method="holm")
      result$followups$angle_specific_joint_tests <- joint
      for(angle in c("30","90")) {
        ce <- emmeans(m,~Validity|Category,at=list(signed_angle=angle))
        ve <- contrast(ce,method="revpairwise",adjust="none")
        result$followups[[paste0("validity_effects_",angle)]] <- capture(as_rows(ve))
        did <- contrast(ve,method="pairwise",by=NULL,adjust="none")
        result$followups[[paste0("property_DID_",angle)]] <- capture(as_rows(test(did,by=NULL,adjust="holm")))
      }
    }
    if(grepl("decomp_LMM",id)) {
      vf <- var(as.numeric(predict(m,re.form=NA)))
      vr <- sum(as.data.frame(VarCorr(m))$vcov)
      result$R2_marginal <- vf/(vf+vr+sigma(m)^2)
      result$R2_conditional <- (vf+vr)/(vf+vr+sigma(m)^2)
    }
  },error=function(err) { result$error <<- conditionMessage(err) })
  result$warnings <- unique(warnings); result$messages <- unique(messages)
  write_json(result,file.path("model_results",paste0(id,".json")),pretty=TRUE,auto_unbox=TRUE,
             dataframe="rows",na="null",null="null",digits=16)
  cat("Completed",id,if(is.null(result$error)) "OK" else result$error,"\n");flush.console()
  invisible(result)
}

job <- commandArgs(trailingOnly=TRUE)[1]
prefix <- switch(job, experiment_1="^CL_", experiment_2="^ATM_", combined="^(combined|no1)_",stop("Unknown job"))
for(spec in specs) if(grepl(prefix,spec$id)) {
  result <- fit_one(spec)
  if(!is.null(result$error)) stop(result$error)
}
