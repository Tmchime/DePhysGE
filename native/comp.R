TASK_ROOT <- normalizePath(Sys.getenv("TASK_ROOT"),mustWork=TRUE)
C <- file.path(TASK_ROOT,"native")
stopifnot(startsWith(normalizePath(getwd()),paste0(file.path(TASK_ROOT,"runs"),.Platform$file.sep)))
library(bWGR)
stopifnot(packageVersion("bWGR") >= "2.2.18")
set.seed(42)
args <- commandArgs(TRUE)
kind <- args[1]; n <- as.integer(args[2]); p <- as.integer(args[3]); q <- as.integer(args[4]); known <- args[5]=="1"
mat <- function(f,k) matrix(readBin(f,"numeric",n*k,size=4,endian="little"),n,k,byrow=TRUE)
X <- mat("basis",p)
Z <- mat("dose",q)
rownames(X) <- as.character(seq_len(n));colnames(X) <- paste0("pc",seq_len(p))
d <- read.csv("plots",colClasses=c("character","character","numeric"))
t <- read.csv("roster",colClasses=c("character","character","integer"))
state <- function(x) substr(x,1,2)
# Restrict to the trial network covered by target states, without using their phenotypes.
take <- state(d$Env) %in% unique(state(t$Env))
valid <- function(x) names(which(table(x)>100))
if(length(valid(d$Env[take]))>=10)d <- d[take,,drop=FALSE]
env <- valid(d$Env)
d <- d[d$Env %in% env,,drop=FALSE]
ids <- sort(unique(d$Hybrid))
ix <- as.integer(ids)
Y <- matrix(NA_real_,length(ids),length(env),dimnames=list(ids,env))
Y[cbind(match(d$Hybrid,ids),match(d$Env,env))] <- d$Yield_Mg_ha
stopifnot(sum(is.finite(Y))==nrow(d),length(env)>=10L,all(is.finite(X)),all(is.finite(Z)))
Y <- scale(Y,center=TRUE,scale=kind=="mega")
x <- X[ids,,drop=FALSE]
stopifnot(identical(rownames(x),rownames(Y)))
diag0 <- c(train_env=length(env),train_hybrids=length(ids),used_rows=nrow(d))
if(kind=="mm"){
    source(file.path(C,"mm_fix.R"))
    mm_new <- make_mm_fixed()
    fit <- mm_new(y=Yield_Mg_ha,random=~Env+Hybrid,data=d,M=list(Hybrid=x),verb=FALSE)
    b <- fit$Mrk$Hybrid
    M <- X %*% ZSEMF(Y,x,npc=-1)$b
    genetic <- drop(X %*% b)
} else {
    stopifnot(kind=="mega")
    H <- X %*% XSEMF(Y,x,npc=10)$b
    U <- Y-H[ix,,drop=FALSE]
    br <- vapply(seq_len(ncol(U)),function(j){
        a <- U[,j];ok <- which(is.finite(a))
        as.numeric(MRR3F(as.matrix(a[ok]),Z[ix[ok],,drop=FALSE],NonLinearFactor=3,cores=1)$b)
    },numeric(q))
    extra <- Z %*% br
    M <- H + .2*extra
    stopifnot(sd(c(H))>0,sd(c(extra))>0)
    diag0 <- c(diag0,sd_XSEMF=sd(c(H)),sd_MRR3F=sd(c(extra)))
}
stopifnot(all(is.finite(M)))
st <- state(env); states <- sort(unique(st))
means <- function(a,lab,lev) vapply(lev,function(k) rowMeans(a[,lab==k,drop=FALSE]),numeric(n))
S <- means(M,st,states)
# Cluster on training hybrids. Preserve the unscaled ZSEMF score for addition to mm.
if(length(states)>1){
    K <- cor(S[ix,,drop=FALSE])
    stopifnot(all(is.finite(K)))
    cl <- cutree(hclust(as.dist(pmax(1-K,0)),method="ward.D2"),k=min(10,length(states)))
    S <- means(S,cl,sort(unique(cl)))[,cl,drop=FALSE]
}
if(kind=="mega"){
    mu <- colMeans(S[ix,,drop=FALSE]);sc <- apply(S[ix,,drop=FALSE],2,sd)
    stopifnot(all(sc>0))
    S <- scale(S,center=mu,scale=sc)
}
idx <- as.integer(t$Hybrid); si <- match(state(t$Env),states)
val <- S[cbind(idx,si)]
absent <- is.na(si)
if(any(absent))val[absent] <- rowMeans(S)[idx[absent]]
loc <- match(t$Env,env)
direct <- known & !is.na(loc)
val[direct] <- M[cbind(idx[direct],loc[direct])]
good <- t$missing==0
val[!good] <- 0
pred <- val
if(kind=="mm"){
    pred <- val+genetic[idx];pred[!good] <- 0
    norm <- function(v) ave(v,t$Env,FUN=function(a)(a-mean(a))/sqrt(var(a)+1e-6))
    z1 <- norm(pred);z0 <- norm(val)
    stats <- check_mm(fit,X,idx[good],M,z1,z0)
    diag0 <- c(diag0,stats,sd_ZSEMF=sd(val[good]),cor_mmZ_Z=cor(pred[good],val[good]),cor_z_mmZ_Z=cor(z1,z0))
}
stopifnot(all(is.finite(pred)),sd(pred)>0)
diag0 <- c(diag0,direct=sum(direct),state_fallback=sum(absent & !direct),states=length(states))
write.csv(as.data.frame(as.list(diag0)),"diagnostics.csv",row.names=FALSE)
writeBin(as.double(pred),"out",size=8,endian="little")
