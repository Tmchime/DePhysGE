# Preserve the marker coefficients and shrinkage estimates returned by GSRR.
make_mm_fixed <- function() {
    stopifnot(utils::packageVersion("bWGR") >= "2.2.18")
    fn <- get("mm", envir = asNamespace("bWGR"), inherits = FALSE)
    count <- 0L
    amend <- function(expr) {
        if (!is.call(expr)) return(expr)
        if (length(expr) == 3L && as.character(expr[[1L]])[1L] %in% c("=", "<-") &&
            identical(expr[[2L]], quote(G_update)) && is.call(expr[[3L]]) &&
            identical(expr[[3L]][[1L]], quote(GSRR))) {
            count <<- count + 1L
            return(substitute({
                ORIGINAL
                stopifnot(length(G_update$b) == ncol(M[[w]]),
                          length(G_update$Lmb) == ncol(M[[w]]),
                          all(is.finite(G_update$b)), all(is.finite(G_update$Lmb)))
                Beta[[w]] <- as.numeric(G_update$b)
                LMB[[w]] <- as.numeric(G_update$Lmb)
            }, list(ORIGINAL = expr)))
        }
        # Keep empty indices such as x[, i] unchanged.
        for (i in seq_along(expr)) {
            if (is.call(expr[[i]])) expr[[i]] <- amend(expr[[i]])
        }
        expr
    }
    patched <- amend(body(fn))
    if (count == 0L && utils::packageVersion("bWGR") > "2.2.18") {
        # Updated implementations are checked by check_mm() after fitting.
        return(fn)
    }
    body(fn) <- patched
    stopifnot(count == 1L, identical(environment(fn), asNamespace("bWGR")))
    fn
}

check_mm <- function(fit, basis, used, zsemf, score_pair, score_z) {
    b <- fit$Mrk$Hybrid
    stopifnot(!is.null(b), length(b) == ncol(basis), all(is.finite(b)),
              identical(names(b), colnames(basis)), any(b != 0))
    genetic <- drop(basis %*% b)
    stopifnot(all(is.finite(genetic)), stats::sd(genetic[used]) > 1e-10,
              is.matrix(zsemf), nrow(zsemf) == nrow(basis), all(is.finite(zsemf)),
              length(score_pair) == length(score_z), all(is.finite(score_pair)),
              all(is.finite(score_z)), max(abs(score_pair - score_z)) > 1e-8)
    c(coefficient_norm = sqrt(sum(b^2)), mm_sd = stats::sd(genetic[used]),
      max_standardized_difference = max(abs(score_pair - score_z)))
}
