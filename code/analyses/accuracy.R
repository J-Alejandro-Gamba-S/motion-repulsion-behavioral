suppressPackageStartupMessages({library(lme4);library(numDeriv);library(jsonlite)})
result<-list()
for(suffix in c('validity','experiment','interaction')) {
 id<-paste0('ATM_model_accuracy_',suffix)
 cat('Joint likelihood curvature:',id,'\n');flush.console()
 path<-file.path('outputs','model_results',paste0(id,'.rds'))
 m<-readRDS(path)
 r<-list(fit_source=path)
 tryCatch({
  f<-update(m,data=model.frame(m),devFunOnly=TRUE)
  par<-c(getME(m,'theta'),fixef(m))
  g<-numDeriv::grad(f,par);h<-numDeriv::hessian(f,par)
  ev<-eigen(h,symmetric=TRUE,only.values=TRUE)$values
  r$hessian_eigenvalues<-ev;r$max_abs_gradient<-max(abs(g))
  r$max_scaled_gradient<-if(min(ev)>0)max(abs(solve(chol(h),g))) else NA_real_
  if(min(ev)>0) {
   se<-sqrt(tail(diag(2*solve(h)),length(fixef(m))))
   r$fixed<-data.frame(term=names(fixef(m)),Estimate=fixef(m),SE=se,
    z=fixef(m)/se,p=2*pnorm(abs(fixef(m)/se),lower.tail=FALSE))
  }
 },error=function(e){r$error<<-conditionMessage(e)})
 if(!is.null(r$error) || is.null(r$fixed)) stop("Check joint curvature")
 result[[id]]<-r
 write_json(result,'outputs/accuracy_joint_hessian_uncertainty.json',pretty=TRUE,auto_unbox=TRUE,digits=16)
}
cat('Joint curvature calculation complete.\n')
