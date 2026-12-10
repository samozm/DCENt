// test_e_step.cpp
//
// Compares e_step's B_hat, b_hat, r_out and post_var_out (Woodbury +
// determinant-lemma-style per-subject computation) against a brute-force
// dense computation of the same EM E-step quantities:
//
//     B_hat = (1/n) sum_i [ Var(b_i | data) + E[b_i | data] E[b_i | data]' ],
//     b_hat_i      = E[b_i | data]
//     r_out_i      = r_i - Z_i E[b_i | data]
//     post_var_i   = diag(Z_i Var(b_i | data) Z_i')
//
//     V_i        = R_i (Z D Z' + E) R_i'
//     E[b_i|data] = D Z_i' V_i^{-1} r_i
//     Var(b_i|data) = D - D Z_i' V_i^{-1} Z_i D
//
// under three missingness patterns, mirroring test_calc_likelihood.cpp's
// fixture and verification style.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         e_step.cpp your_source.cpp -o test_e_step && ./test_e_step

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
void e_step(const Eigen::MatrixXd & X,
            const Eigen::VectorXd & r0,
            const Eigen::MatrixXd & Zt,
            const Eigen::MatrixXd & Lambda_D,
            const Eigen::VectorXd & E,
            const std::vector<int> & off,
            const std::vector<int> & m,
            const std::vector<Eigen::VectorXi> & map_idxs_kt,
            Eigen::MatrixXd & B_hat,
            Eigen::MatrixXd & b_hat,
            Eigen::VectorXd & r_out,
            Eigen::VectorXd & post_var_out,
            int n, int k, int t, int nkt);

// ------------------------------------------------------------------ fixtures
struct Fixture {
    int n, k, t, q, kt, M;
    Eigen::MatrixXd Z, Zt, D, Lambda_D;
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
static Eigen::MatrixXd Bhat_dense(const Fixture& f, Eigen::MatrixXd& b_ref,
                                  Eigen::VectorXd& r_ref,
                                  Eigen::VectorXd& post_var_ref)
{
    Eigen::MatrixXd V0 = f.Z * f.D * f.Z.transpose();
    V0.diagonal() += f.Efull;

    b_ref = Eigen::MatrixXd::Zero(f.n, f.q);
    r_ref = Eigen::VectorXd::Zero(f.M);
    post_var_ref = Eigen::VectorXd::Zero(f.M);

    Eigen::MatrixXd Bhat = Eigen::MatrixXd::Zero(f.q, f.q);
    for (int i = 0; i < f.n; ++i) {
        const int mi = f.m[i];
        if (mi == 0) continue;

        std::vector<int> idx;
        idx.reserve(mi);
        for (int s = 0; s < f.kt; ++s) if (f.mask[i](s)) idx.push_back(s);

        Eigen::MatrixXd Vi(mi, mi);
        for (int a = 0; a < mi; ++a)
            for (int b = 0; b < mi; ++b) Vi(a,b) = V0(idx[a], idx[b]);

        Eigen::MatrixXd Zi(mi, f.q);
        for (int a = 0; a < mi; ++a) Zi.row(a) = f.Z.row(idx[a]);

        Eigen::VectorXd ri = f.u.segment(f.off[i], mi);

        Eigen::LLT<Eigen::MatrixXd> llt(Vi);
        if (llt.info() != Eigen::Success) continue; // matches e_step's bail-out

        Eigen::MatrixXd ViInvZi = llt.solve(Zi);   // mi x q
        Eigen::VectorXd ViInvR  = llt.solve(ri);   // mi

        Eigen::VectorXd bi   = f.D * (Zi.transpose() * ViInvR);            // q
        Eigen::MatrixXd Vari = f.D - f.D * (Zi.transpose() * ViInvZi) * f.D; // q x q

        Bhat += Vari + bi * bi.transpose();
        b_ref.row(i) = bi.transpose();
        r_ref.segment(f.off[i], mi) = ri - Zi * bi;
        post_var_ref.segment(f.off[i], mi) = (Zi * Vari).cwiseProduct(Zi).rowwise().sum();
    }
    return Bhat / f.n;
}

// ------------------------------------------------------------------- driver
int main()
{
    const char* names[3] = {"complete", "slot-missing", "visit-missing"};
    const double tol = 1e-8;
    int failures = 0;

    Eigen::MatrixXd X_unused; // e_step never touches X

    for (int pattern = 0; pattern < 3; ++pattern) {
        for (unsigned seed : {1u, 2u, 3u}) {
            Fixture f = build(/*n=*/6, /*k=*/3, /*t=*/4, pattern, seed);

            Eigen::MatrixXd b_ref;
            Eigen::VectorXd r_ref, post_var_ref;
            const Eigen::MatrixXd ref = Bhat_dense(f, b_ref, r_ref, post_var_ref);

            Eigen::MatrixXd got, b_got;
            Eigen::VectorXd r_got, post_var_got;
            e_step(X_unused, f.u, f.Zt, f.Lambda_D, f.E, f.off, f.m, f.mask,
                   got, b_got, r_got, post_var_got, f.n, f.k, f.t, f.M);

            const double diff = (got - ref).norm();
            const double denom = std::max(1.0, ref.norm());
            const double rel = diff / denom;

            const double asym = (got - got.transpose()).norm() / denom;

            const double b_rel = (b_got - b_ref).norm() / std::max(1.0, b_ref.norm());
            const double r_rel = (r_got - r_ref).norm() / std::max(1.0, r_ref.norm());
            const double pv_rel = (post_var_got - post_var_ref).norm()
                                 / std::max(1.0, post_var_ref.norm());

            const bool ok = rel < tol && asym < 1e-12 && b_rel < tol && r_rel < tol && pv_rel < tol;
            if (!ok) ++failures;

            std::printf("%-14s seed=%u  |ref|=%10.4f  rel=%.2e  asym=%.2e  b_rel=%.2e  "
                        "r_rel=%.2e  pv_rel=%.2e  %s\n",
                        names[pattern], seed, ref.norm(), rel, asym, b_rel, r_rel, pv_rel,
                        ok ? "PASS" : "FAIL");
        }
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
