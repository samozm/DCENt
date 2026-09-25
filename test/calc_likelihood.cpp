// test_calc_likelihood.cpp
//
// Compares calc_likelihood (Woodbury + determinant lemma, per-subject gathers)
// against a brute-force dense computation
//
//     ell = -1/2 sum_i [ log det V_i  +  u_i' V_i^{-1} u_i ],
//     V_i = R_i (Z D Z' + E) R_i',
//
// under three missingness patterns. The identity being checked was verified
// numerically to 1e-14 before this file was written, so a failure here is a bug
// in the gathers, the transposes, or the slot ordering -- not in the maths.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         test_calc_likelihood.cpp -o test_ll && ./test_ll
//
// Slot convention: s = kappa*t + tau  (protein-major), matching the nested
// vectorisation of Y. Zt is stored TRANSPOSED, q x (k*t).

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
#include <limits>

#ifdef TEST_NO_RCPP
  #include <stdexcept>
  namespace Rcpp { template <typename... A> void stop(const char* m, A...) {
      throw std::runtime_error(m); } }
#else
  #include <Rcpp.h>
#endif

// ---------------------------------------------------------------- under test
// Declare exactly the signatures your source provides; link this file against it.
double calc_likelihood(const Eigen::VectorXd& E, const Eigen::MatrixXd& Lambda_D,
                       const Eigen::MatrixXd& Zt, const Eigen::VectorXd& u,
                       const std::vector<int>& off, const std::vector<int>& m,
                       const Eigen::MatrixXd& D, const Eigen::MatrixXd& threshold,
                       const std::vector<Eigen::VectorXi>& map_idxs_kt,
                       int n, int k, int t);

// ------------------------------------------------------------------ fixtures
struct Fixture {
    int n, k, t, q, kt, M;
    Eigen::MatrixXd Z, Zt, D, Lambda_D, threshold;
    Eigen::VectorXd E, Efull, u;
    std::vector<Eigen::VectorXi> mask;
    std::vector<int> off, m;
};

static Fixture build(int n, int k, int t, int pattern, unsigned seed)
{
    Fixture f;
    f.n = n; f.k = k; f.t = t; f.q = 2*k; f.kt = k*t;
    std::mt19937 gen(seed);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // centred time
    Eigen::VectorXd tt(t);
    for (int i = 0; i < t; ++i) tt(i) = i;
    tt.array() -= tt.mean();

    f.Z = Eigen::MatrixXd::Zero(f.kt, f.q);
    for (int kap = 0; kap < k; ++kap) {
        f.Z.block(kap*t, 2*kap,     t, 1).setOnes();
        f.Z.block(kap*t, 2*kap + 1, t, 1) = tt;
    }
    f.Zt = f.Z.transpose();

    Eigen::MatrixXd A(f.q, f.q);
    for (int i = 0; i < f.q; ++i) for (int j = 0; j < f.q; ++j) A(i,j) = nrm(gen);
    f.D = A * A.transpose() + 0.5 * Eigen::MatrixXd::Identity(f.q, f.q);
    f.Lambda_D = f.D.llt().matrixL();

    f.E.resize(k);
    for (int i = 0; i < k; ++i) f.E(i) = 0.5 + 1.5 * unif(gen);
    f.Efull.resize(f.kt);
    for (int s = 0; s < f.kt; ++s) f.Efull(s) = f.E(s / t);

    f.threshold = Eigen::MatrixXd::Zero(f.q, f.q);   // no penalty in this test

    // masks
    f.mask.resize(n);
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXi msk = Eigen::VectorXi::Ones(f.kt);
        if (pattern == 1) {                                  // slot-level
            for (int s = 0; s < f.kt; ++s) msk(s) = (unif(gen) < 0.7) ? 1 : 0;
        } else if (pattern == 2) {                           // whole visits
            std::vector<int> keep(t);
            bool any = false;
            for (int tau = 0; tau < t; ++tau) {
                keep[tau] = (unif(gen) < 0.75); any = any || keep[tau];
            }
            if (!any) keep[0] = 1;
            for (int kap = 0; kap < k; ++kap)
                for (int tau = 0; tau < t; ++tau) msk(kap*t + tau) = keep[tau];
        }
        if (msk.sum() == 0) msk(0) = 1;
        f.mask[i] = msk;
    }

    f.off.resize(n); f.m.resize(n); f.M = 0;
    for (int i = 0; i < n; ++i) { f.m[i] = f.mask[i].sum(); f.off[i] = f.M; f.M += f.m[i]; }

    f.u.resize(f.M);
    for (int i = 0; i < f.M; ++i) f.u(i) = nrm(gen);
    return f;
}

// ------------------------------------------------------------ dense reference
static double ell_dense(const Fixture& f)
{
    Eigen::MatrixXd V0 = f.Z * f.D * f.Z.transpose();
    V0.diagonal() += f.Efull;

    double ell = 0.0;
    for (int i = 0; i < f.n; ++i) {
        const int mi = f.m[i];
        if (mi == 0) continue;

        std::vector<int> idx;
        idx.reserve(mi);
        for (int s = 0; s < f.kt; ++s) if (f.mask[i](s)) idx.push_back(s);

        Eigen::MatrixXd Vi(mi, mi);
        for (int a = 0; a < mi; ++a)
            for (int b = 0; b < mi; ++b) Vi(a,b) = V0(idx[a], idx[b]);

        Eigen::VectorXd ui = f.u.segment(f.off[i], mi);

        Eigen::LLT<Eigen::MatrixXd> llt(Vi);
        if (llt.info() != Eigen::Success) return std::numeric_limits<double>::quiet_NaN();
        const Eigen::MatrixXd L = llt.matrixL();
        const double logdet = 2.0 * L.diagonal().array().log().sum();
        ell -= 0.5 * (logdet + ui.dot(llt.solve(ui)));
    }
    return ell;
}

// ------------------------------------------------------------------- driver
int main()
{
    const char* names[3] = {"complete", "slot-missing", "visit-missing"};
    const double tol = 1e-9;
    int failures = 0;

    for (int pattern = 0; pattern < 3; ++pattern) {
        for (unsigned seed : {1u, 2u, 3u}) {
            Fixture f = build(/*n=*/6, /*k=*/3, /*t=*/4, pattern, seed);

            const double ref  = ell_dense(f);
            const double got  = calc_likelihood(f.E, f.Lambda_D, f.Zt, f.u,
                                                f.off, f.m, f.D, f.threshold,
                                                f.mask, f.n, f.k, f.t);
            const double rel  = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
            const bool ok     = rel < tol;
            if (!ok) ++failures;

            std::printf("%-14s seed=%u  ref=%16.10f  got=%16.10f  rel=%.2e  %s\n",
                        names[pattern], seed, ref, got, rel, ok ? "PASS" : "FAIL");
        }
    }

    // penalty term: with a nonzero Psi the difference must equal sum Psi_kl |D_kl|
    {
        Fixture f = build(6, 3, 4, 1, 11u);
        Eigen::MatrixXd Psi = Eigen::MatrixXd::Constant(f.q, f.q, 0.3);
        Psi.diagonal().setZero();
        const double bare = calc_likelihood(f.E, f.Lambda_D, f.Zt, f.u, f.off, f.m,
                                            f.D, f.threshold, f.mask, f.n, f.k, f.t);
        const double pen  = calc_likelihood(f.E, f.Lambda_D, f.Zt, f.u, f.off, f.m,
                                            f.D, Psi, f.mask, f.n, f.k, f.t);
        const double want = f.D.cwiseAbs().cwiseProduct(Psi).sum();
        const double rel  = std::fabs((bare - pen) - want) / std::max(1.0, want);
        if (rel >= tol) ++failures;
        std::printf("%-14s          want=%16.10f  got=%16.10f  rel=%.2e  %s\n",
                    "penalty", want, bare - pen, rel, rel < tol ? "PASS" : "FAIL");
    }

    // scale equivariance: y -> c*y with D,E -> c^2 D, c^2 E shifts ell by a
    // known constant, so a wrong power of E or a missing transpose shows up here
    {
        Fixture f = build(6, 3, 4, 1, 12u);
        const double base = calc_likelihood(f.E, f.Lambda_D, f.Zt, f.u, f.off, f.m,
                                            f.D, f.threshold, f.mask, f.n, f.k, f.t);
        const double c = 3.0;
        Fixture g = f;
        g.u *= c; g.D *= c*c; g.E *= c*c; g.Lambda_D = g.D.llt().matrixL();
        const double scaled = calc_likelihood(g.E, g.Lambda_D, g.Zt, g.u, g.off, g.m,
                                              g.D, g.threshold, g.mask, g.n, g.k, g.t);
        const double want = base - std::log(c) * static_cast<double>(f.M);
        const double rel  = std::fabs(scaled - want) / std::max(1.0, std::fabs(want));
        if (rel >= tol) ++failures;
        std::printf("%-14s          want=%16.10f  got=%16.10f  rel=%.2e  %s\n",
                    "scale", want, scaled, rel, rel < tol ? "PASS" : "FAIL");
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}