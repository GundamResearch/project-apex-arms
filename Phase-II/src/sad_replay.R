# BL. Reuse the actual published 2021 functions and search body.
# Transferred inputs come from 2023. Never describe this as the 2023 script.
# Usage from project root: Rscript --vanilla src/sad_replay.R
# ENVIRONMENT, input and output can be passed by the optional WebAssembly harness.
if (!exists("script")) script <- readLines("data/life/SAD_survivorship_curves_extant_species_dinosaurs.R", encoding="latin1", warn=FALSE)
if (!exists("inputs")) inputs <- read.csv("results/life/extracted.csv", stringsAsFactors = FALSE)
if (!exists("target")) target <- "results/life/legacy_R.csv"
stopifnot(length(script)>699, grepl("annual_egg_number",script[52]), grepl("Euler",script[647]),
          grepl("delta_eps <- 0.1",script[677],fixed=TRUE),grepl("shape_survivorship_curve",script[697]))
suppressWarnings(eval(parse(text=script[c(11:66,517:665)])))
loop <- parse(text=script[670:697])
options(digits=16)
arr <- list()
for (i in seq_len(nrow(inputs))) {
    u <- inputs[i,]
    if (u$model == "MTR") next
    ASM <- u$sm
    max_longevity <- u$end
    bx_model <- switch(u$form,step="s",hyperbolic="h",linear="l",Weibull="w")
    for (which.aen in (if(u$model == "GTR") c("printed","allometry") else "printed")) {
        annual_offspring_number <- if(which.aen == "printed") u$aen else annual_egg_number(u$m,if(u$type=="Reptile") "r" else "b")
        suppressWarnings(eval(loop))
        x <- seq.int(0, max_longevity)
        b <- vapply(x, function(y) fecundity(y,bx_model), numeric(1))
        for (which.shape in c("reported","legacy","root")) {
            error <- function(lam) Euler_minus_r(lam,bx_model,1)
            discrepancy <- tryCatch(uniroot(error, c(-100,100), tol=1e-12,check.conv=TRUE)$root,error=function(e) NA_real_)
            lam <- switch(which.shape, reported=u$shape,legacy=shape_survivorship_curve,root=discrepancy)
            y <- survival(x,lam)
            age <- sum(x*b*y)
            key <- length(arr)+1
            arr[[key]] <- data.frame(id=u$id,which_aen=which.aen,which_shape=which.shape,amount=annual_offspring_number,
                lambda=lam,residual=error(lam),R0=sum(b*y),gross=sum(b),moment=age,mean_age=age/sum(b*y),
                iterations=Iteration,lo_error=error(-100),hi_error=error(100))
        }
    }
}
out <- do.call(rbind,arr)
write.csv(out,target,row.names=FALSE)
cat(R.version.string,"\nRows ",nrow(out),"\n")
