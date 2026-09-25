# test_estimate_DEbeta.R
#
# Genuine end-to-end test of estimate_DEbeta (the full CM/E/M block-coordinate
# descent loop over beta, D, and E), run through the real Rcpp/RcppEigen
# machinery rather than a standalone C++ harness -- estimate_DEbeta builds
# Rcpp::List/checkUserInterrupt output that only makes sense inside an actual
# R session.
#
# Simulates data from a known true D, E, beta and checks:
#   (1) both the default (CV-driven burn-in) and custom_theta (CV skipped)
#       code paths run to completion without error,
#   (2) the returned D is finite, symmetric, and positive definite, and
#       Lambda_D %*% t(Lambda_D) reproduces it,
#   (3) E is finite and positive,
#   (4) all_err (the likelihood gain each pass of the convergence loop) is
#       never negative beyond floating-point noise -- EnsureLikelihoodIncrease
#       is supposed to guarantee this,
#   (5) converged is consistent with n_iter vs max_itr,
#   (6) beta/D/E recovery is in a sane ballpark (loose bounds -- this is a
#       smoke test of the pipeline, not a statistical-accuracy benchmark).
#
# a2_threshold_D's cross-validation fold assignment uses std::default_random_
# engine/std::shuffle, whose exact output sequence is standard-library-defined
# (same portability caveat as test_ensure_likelihood_increase.cpp's RNG note),
# so exact-value assertions are avoided here in favour of the invariants above
# plus generous recovery-error bounds.
#
# Run from the repository root:
#     Rscript test/estimate_DEbeta.R

suppressMessages({
  library(Rcpp)
  library(RcppEigen)
})

# Resolve the repo root from this script's own path when run via
# `Rscript test/estimate_DEbeta.R`; fall back to assuming the working
# directory is the repository root (e.g. when sourced interactively).
script_path <- {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) normalizePath(sub("^--file=", "", file_arg[1])) else NA
}
repo_root <- if (!is.na(script_path)) dirname(dirname(script_path)) else getwd()
if (!file.exists(file.path(repo_root, "src", "algo2v2.cpp"))) {
  stop("Could not locate src/algo2v2.cpp -- run this script from the repository root: ",
       "Rscript test/estimate_DEbeta.R")
}
src_dir <- file.path(repo_root, "src")

# utils.h has no include guard, so pulling both .cpp files into a single
# translation unit (needed since estimate_DEbeta in algo2v2.cpp calls
# functions defined in utils.cpp) requires stripping algo2v2.cpp's own
# `#include "utils.h"` -- utils.cpp already provides it once. Done here at
# test time so the real source files are never touched.
algo_src <- readLines(file.path(src_dir, "algo2v2.cpp"))
algo_src <- algo_src[!grepl('#include\\s*"utils\\.h"', algo_src)]

combined_dir <- file.path(tempdir(), "dcent_estimate_DEbeta_test")
dir.create(combined_dir, showWarnings = FALSE)
writeLines(algo_src, file.path(combined_dir, "algo2v2_body.inc"))

combined_cpp <- file.path(combined_dir, "combined.cpp")
writeLines(c(
  "// [[Rcpp::depends(RcppEigen)]]",
  sprintf('#include "%s"', file.path(src_dir, "utils.cpp")),
  '#include "algo2v2_body.inc"'
), combined_cpp)

sourceCpp(combined_cpp)

# ------------------------------------------------------------------ fixture
simulate <- function(n, k, t, p, seed, missing_prob = 0.85) {
  set.seed(seed)
  q <- 2 * k
  kt <- k * t

  tt <- (0:(t - 1)) - mean(0:(t - 1))
  Z <- matrix(0, kt, q)
  for (kap in 0:(k - 1)) {
    Z[(kap * t + 1):(kap * t + t), 2 * kap + 1] <- 1
    Z[(kap * t + 1):(kap * t + t), 2 * kap + 2] <- tt
  }

  A <- matrix(rnorm(q * q), q, q)
  D_true <- A %*% t(A) + 0.5 * diag(q)
  L_true <- t(chol(D_true))

  E_true <- 0.5 + 1.5 * runif(k)
  Efull <- rep(E_true, each = t)

  beta_true <- rnorm(p)

  MAP <- matrix(1L, n, kt)
  for (i in 1:n) {
    keep <- runif(kt) < missing_prob
    if (!any(keep)) keep[1] <- TRUE
    MAP[i, ] <- as.integer(keep)
  }

  X_rows <- vector("list", n)
  y_rows <- vector("list", n)
  for (i in 1:n) {
    b_i <- L_true %*% rnorm(q)
    idx <- which(MAP[i, ] == 1)
    Xi <- matrix(rnorm(length(idx) * p), length(idx), p)
    yi <- Xi %*% beta_true + Z[idx, , drop = FALSE] %*% b_i +
      rnorm(length(idx), sd = sqrt(Efull[idx]))
    X_rows[[i]] <- Xi
    y_rows[[i]] <- yi
  }

  list(X = do.call(rbind, X_rows), y = do.call(c, y_rows), Z = Z, MAP = MAP,
       D_true = D_true, E_true = E_true, beta_true = beta_true,
       n = n, k = k, t = t, p = p)
}

# ------------------------------------------------------------------- driver
failures <- 0
check <- function(name, ok, detail = "") {
  status <- if (ok) "PASS" else "FAIL"
  cat(sprintf("  %-40s %s%s\n", name, status, if (nzchar(detail)) paste0("  (", detail, ")") else ""))
  if (!ok) failures <<- failures + 1
}

run_case <- function(label, custom_theta) {
  cat(sprintf("\n%s (custom_theta=%s)\n", label, custom_theta))

  f <- simulate(n = 25, k = 3, t = 4, p = 2, seed = 1)
  theta0 <- matrix(0.1, 2 * f$k, 2 * f$k)

  res <- estimate_DEbeta(f$X, f$y, f$Z, f$MAP, f$n, f$k, f$t, theta0,
                          max_itr = 30, n_burn = 5, convergence_cutoff = 1e-4,
                          REML = FALSE, verbose = FALSE, timings = FALSE,
                          n_fold = 5, custom_theta = custom_theta,
                          n_threads = 1, seed = 42)

  D <- res$D; Lambda_D <- res$Lambda_D; E <- res$E; beta <- res$beta
  all_err <- res$all_err

  check("D finite", all(is.finite(D)))
  check("D symmetric", isSymmetric(D, tol = 1e-8))
  eig_D <- eigen(D, symmetric = TRUE, only.values = TRUE)$values
  check("D positive definite", min(eig_D) > 0, sprintf("min eig=%.3g", min(eig_D)))

  LLt <- Lambda_D %*% t(Lambda_D)
  check("Lambda_D reproduces D", max(abs(LLt - D)) < 1e-6 * max(1, max(abs(D))))

  check("E finite", all(is.finite(E)))
  check("E positive", all(E > 0))

  check("likelihood gain never negative", all(all_err[is.finite(all_err)] >= -1e-6))
  check("converged flag consistent with n_iter", res$converged == (res$n_iter < 30))

  D_rel_err <- norm(D - f$D_true, "F") / norm(f$D_true, "F")
  E_rel_err <- sqrt(sum((E - f$E_true)^2)) / sqrt(sum(f$E_true^2))
  beta_rel_err <- sqrt(sum((beta - f$beta_true)^2)) / sqrt(sum(f$beta_true^2))

  check("beta recovered (rel err < 0.5)", beta_rel_err < 0.5, sprintf("%.3f", beta_rel_err))
  check("E recovered (rel err < 0.5)", E_rel_err < 0.5, sprintf("%.3f", E_rel_err))
  check("D recovered (rel err < 0.8)", D_rel_err < 0.8, sprintf("%.3f", D_rel_err))

  cat(sprintf("  n_iter=%d converged=%s\n", res$n_iter, res$converged))
}

run_case("CV burn-in", custom_theta = FALSE)
run_case("custom_theta (burn-in skipped)", custom_theta = TRUE)

cat(sprintf("\n%s (%d failure%s)\n", if (failures) "FAILED" else "ALL PASS",
            failures, if (failures == 1) "" else "s"))
quit(status = if (failures) 1 else 0)
