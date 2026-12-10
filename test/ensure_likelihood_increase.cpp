// test_ensure_increase.cpp
//
// Exercises the control flow of EnsureLikelihoodIncrease. Assumes
// calc_likelihood is already passing test_calc_likelihood.cpp -- this file
// tests the backtracking wrapper, not the likelihood itself.
//
// The scale factors below were checked numerically first (macOS/libc++
// std::normal_distribution and std::uniform_real_distribution -- these are
// implementation-defined, so a different standard library will draw a
// different fixture from the same seed and shift these boundaries): with
// D_old = 0.3*D_true, D_tmp = s*D_true accepts at alpha = 1 for s = 5,
// alpha = 1/4 for s = 20, and alpha = 1/16 for s = 60. So the three cases
// take 0, 2 and 4 halvings respectively.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         test_ensure_increase.cpp your_source.cpp -o test_eli && ./test_eli
//
// Postconditions checked, for every case:
//   (P1) the returned alpha and the returned D agree:
//        D == (1-a)*D_old + a*D_tmp   (or D == D_old when a == 0)
//   (P2) the `likelihood` out-param equals calc_likelihood at the returned D
//        -- this is the stale-value check
//   (P3) a > 0  =>  likelihood >= likelihood_old        (GEM monotonicity)
//   (P4) D is symmetric positive definite

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>

#ifdef TEST_NO_RCPP
  #include <stdexcept>
  namespace Rcpp { template <typename... A> void stop(const char* m, A...) {
      throw std::runtime_error(m); } }
#else
  #include <Rcpp.h>
#endif

// Link-satisfying stub only: algo2v2.o's a2_initial_estimates() (part of
// estimate_DEbeta, which this test never calls) references covCalc, whose
// real definition lives in utils.cpp. This test only exercises
// EnsureLikelihoodIncrease/calc_likelihood directly, so a no-op body is
// fine -- it exists purely so the linker has something to resolve to.
void covCalc(const Eigen::MatrixXd &, const std::vector<std::vector<int>> &,
            Eigen::MatrixXd &, int) {}

// ---------------------------------------------------------------- under test
double calc_likelihood(const Eigen::VectorXd& E, const Eigen::MatrixXd& Lambda_D,
                       const Eigen::MatrixXd& Zt, const Eigen::VectorXd& u,
                       const std::vector<int>& off, const std::vector<int>& m,
                       const Eigen::MatrixXd& D, const Eigen::MatrixXd& threshold,
                       const std::vector<Eigen::VectorXi>& mask,
                       int n, int k, int t);

double EnsureLikelihoodIncrease(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                const Eigen::MatrixXd& Zt,
                                const Eigen::VectorXd& beta,
                                const Eigen::VectorXd& E,
                                const std::vector<Eigen::VectorXi>& mask,
                                const std::vector<int>& off,
                                const std::vector<int>& m,
                                Eigen::MatrixXd& D,
                                const Eigen::MatrixXd& D_old,
                                Eigen::MatrixXd& threshold,
                                double likelihood_old,
                                double& likelihood,
                                int n, int k, int t,
                                double alpha_min,
                                double alpha_max = 8.0);

// ------------------------------------------------------------------ fixture
struct Fix {
    int n, k, t, p, q, kt, M;
    Eigen::MatrixXd X, Z, Zt, D_true, threshold;
    Eigen::VectorXd y, beta, E, u;
    std::vector<Eigen::VectorXi> mask;
    std::vector<int> off, m;
};

static Fix build(int n, int k, int t, int p, unsigned seed)
{
    Fix f; f.n=n; f.k=k; f.t=t; f.p=p; f.q=2*k; f.kt=k*t;
    std::mt19937 gen(seed);
    std::normal_distribution<double> nrm(0.0,1.0);
    std::uniform_real_distribution<double> unif(0.0,1.0);

    Eigen::VectorXd tt(t);
    for (int i=0;i<t;++i) tt(i)=i;
    tt.array() -= tt.mean();

    f.Z = Eigen::MatrixXd::Zero(f.kt, f.q);
    for (int kap=0; kap<k; ++kap) {
        f.Z.block(kap*t, 2*kap,   t,1).setOnes();
        f.Z.block(kap*t, 2*kap+1, t,1) = tt;
    }
    f.Zt = f.Z.transpose();

    Eigen::MatrixXd A(f.q,f.q);
    for (int i=0;i<f.q;++i) for (int j=0;j<f.q;++j) A(i,j)=0.6*nrm(gen);
    f.D_true = A*A.transpose() + 0.4*Eigen::MatrixXd::Identity(f.q,f.q);

    f.E.resize(k);
    for (int i=0;i<k;++i) f.E(i)=0.5+unif(gen);
    Eigen::VectorXd Efull(f.kt);
    for (int s=0;s<f.kt;++s) Efull(s)=f.E(s/t);

    f.beta.resize(p);
    for (int i=0;i<p;++i) f.beta(i)=nrm(gen);
    f.threshold = Eigen::MatrixXd::Zero(f.q,f.q);

    // masks and sizes
    f.mask.resize(n); f.off.resize(n); f.m.resize(n); f.M=0;
    for (int i=0;i<n;++i) {
        Eigen::VectorXi msk(f.kt);
        for (int s=0;s<f.kt;++s) msk(s) = (unif(gen)<0.8)?1:0;
        if (msk.sum()==0) msk(0)=1;
        f.mask[i]=msk; f.m[i]=msk.sum(); f.off[i]=f.M; f.M+=f.m[i];
    }

    // simulate y from the model, compacted and stacked in ascending slot order
    Eigen::LLT<Eigen::MatrixXd> lltT(f.D_true);
    Eigen::MatrixXd LT = lltT.matrixL();
    f.X.resize(f.M, p); f.y.resize(f.M);
    int row = 0;
    for (int i=0;i<n;++i) {
        Eigen::VectorXd z(f.q);
        for (int j=0;j<f.q;++j) z(j)=nrm(gen);
        Eigen::VectorXd b = LT*z;
        for (int s=0;s<f.kt;++s) {
            if (!f.mask[i](s)) continue;
            for (int j=0;j<p;++j) f.X(row,j)=nrm(gen);
            f.y(row) = f.X.row(row).dot(f.beta) + f.Z.row(s).dot(b)
                     + std::sqrt(Efull(s))*nrm(gen);
            ++row;
        }
    }
    f.u = f.y - f.X*f.beta;
    return f;
}

static double ell_at(const Fix& f, const Eigen::MatrixXd& D)
{
    Eigen::MatrixXd Lam = D.llt().matrixL();
    return calc_likelihood(f.E, Lam, f.Zt, f.u, f.off, f.m, D, f.threshold,
                           f.mask, f.n, f.k, f.t);
}

// ------------------------------------------------------------------- driver
static int failures = 0;

static void check(const char* name, bool ok, const char* what)
{
    if (!ok) { ++failures; std::printf("    FAIL  %-18s %s\n", name, what); }
}

static void run_case(const char* name, const Fix& f,
                     const Eigen::MatrixXd& D_old, const Eigen::MatrixXd& D_tmp,
                     double ell_old_override, double alpha_min,
                     double expect_alpha /* <0 to skip */)
{
    Eigen::MatrixXd D = D_tmp;                 // enters already thresholded+clipped
    Eigen::MatrixXd thr = f.threshold;
    const double ell_old = std::isnan(ell_old_override) ? ell_at(f, D_old)
                                                        : ell_old_override;
    double ell_out = 0.0;

    const double a = EnsureLikelihoodIncrease(f.X, f.y, f.Zt, f.beta, f.E,
                                              f.mask, f.off, f.m, D, D_old, thr,
                                              ell_old, ell_out,
                                              f.n, f.k, f.t, alpha_min);

    // (P1) returned alpha and returned D agree
    Eigen::MatrixXd D_expect = (a == 0.0) ? D_old
                                          : ((1.0-a)*D_old + a*D_tmp);
    check(name, (D - D_expect).norm() <= 1e-10*std::max(1.0, D_expect.norm()),
          "returned D does not match returned alpha");

    // (P2) likelihood out-param is not stale
    check(name, std::fabs(ell_out - ell_at(f, D))
                  <= 1e-9*std::max(1.0, std::fabs(ell_out)),
          "likelihood out-param does not match returned D");

    // (P3) monotonicity when a step was accepted
    if (a > 0.0)
        check(name, ell_out >= ell_old - 1e-9, "accepted a step that lowers ell");

    // (P4) D usable downstream
    Eigen::LLT<Eigen::MatrixXd> llt(D);
    check(name, llt.info() == Eigen::Success, "returned D is not positive definite");
    check(name, (D - D.transpose()).norm() <= 1e-12*std::max(1.0, D.norm()),
          "returned D is not symmetric");

    if (expect_alpha >= 0.0)
        check(name, std::fabs(a - expect_alpha) < 1e-12, "unexpected alpha");

    std::printf("  %-18s alpha=%.6f  ell_old=%12.4f  ell=%12.4f\n",
                name, a, ell_old, ell_out);
}

int main()
{
    Fix f = build(/*n=*/40, /*k=*/3, /*t=*/4, /*p=*/2, /*seed=*/11u);
    const double NA = std::numeric_limits<double>::quiet_NaN();
    const Eigen::MatrixXd D_old = 0.3 * f.D_true;

    std::printf("EnsureLikelihoodIncrease\n");

    // no move: D == D_old is a fixed point of the interpolation
    run_case("fixed-point", f, D_old, D_old, NA, 1.0/64.0, 1.0);

    // accepted immediately: a better D needs no backtracking
    run_case("accept-at-1", f, D_old, 0.9*f.D_true, NA, 1.0/64.0, 1.0);

    // zero halvings (verified: s=5 accepts at alpha = 1, same as accept-at-1)
    run_case("backtrack-1", f, D_old, 5.0*f.D_true, NA, 1.0/64.0, 1.0);

    // two halvings  (verified: s=20 accepts at alpha = 1/4)
    run_case("backtrack-2", f, D_old, 20.0*f.D_true, NA, 1.0/64.0, 0.25);

    // four halvings (verified: s=60 accepts at alpha = 1/16)
    run_case("backtrack-4", f, D_old, 60.0*f.D_true, NA, 1.0/64.0, 0.0625);

    // alpha_min bites before acceptance -> must fall back, NOT accept
    run_case("floor-blocks", f, D_old, 60.0*f.D_true, NA, 1.0/4.0, 0.0);

    // fallback: an unreachable ell_old forces exhaustion. The out-param must be
    // recomputed at D_old, not left at the last failed trial value.
    run_case("fallback", f, D_old, 5.0*f.D_true,
             ell_at(f, D_old) + 1e6, 1.0/64.0, 0.0);

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
                failures, failures==1 ? "" : "s");
    return failures ? 1 : 0;
}