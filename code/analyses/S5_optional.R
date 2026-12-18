# S5A sensitivity excluding the one-property condition.
library(lmerTest)
library(emmeans)
options(contrasts=c("contr.sum","contr.poly"))
x <- read.csv("outputs/combined.csv")
ids <- unique(x$participant_combined[x$Experiment != "1-property"])
d <- read.csv("outputs/combined_sides.csv")
d <- subset(d,participant_combined %in% ids)
stopifnot(length(ids)==100,nrow(d)==600)
d$Side <- factor(d$Side,levels=c("negative","positive"))
d$AbsoluteAngle <- factor(d$AbsoluteAngle)
for(y in c("mean_signed_mre","repulsion_frequency")){
  m <- lmer(as.formula(paste(y,"~ Side * AbsoluteAngle + (1|participant_combined)")),data=d,REML=TRUE)
  write.csv(anova(m,type=3),paste0("outputs/S5_",y,".csv"))
  pairs <- contrast(emmeans(m,~Side|AbsoluteAngle),"revpairwise",adjust="none")
  write.csv(as.data.frame(test(pairs,by=NULL,adjust="holm")),paste0("outputs/S5_",y,"_holm.csv"))
}
