# S3C, original multiple-property allocation model
library(lmerTest)
options(contrasts=c("contr.treatment","contr.poly"))
df_MRE_property_validity_multiple_R <- read.csv("outputs/ATM_property_multiple.csv")
d <- df_MRE_property_validity_multiple_R
stopifnot(nrow(d)==1173,length(unique(d$participant))==40)
for(k in c("participant","Category","Validity","signed_angle"))
  df_MRE_property_validity_multiple_R[[k]] <- factor(d[[k]])

model_MRE_property_validity_multiple <- lmer(
    corrected_error_distance ~
    Category * Validity * signed_angle +
    (1 | participant),
    data = df_MRE_property_validity_multiple_R,
    REML = TRUE
)

a <- anova(model_MRE_property_validity_multiple,type=3)
print(a)
write.csv(a,"outputs/S3_multiple.csv")
