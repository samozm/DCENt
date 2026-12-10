// test_estimate_omega.cpp
//
// Compares estimate_omega's closed-form Omega estimate (man/algos.tex,
// "New DCENt 1", "Closed form estimate of Omega") against a brute-force
// dense computation of the same quantities:
//
//     D0_jl = (1/(|N_jl| - p/KT)) sum_i r_ij*r_il   (pairwise-complete,
//             uncentered, with a bias correction for the p fixed-effect
//             parameters spent estimating beta)
//     H     = [1_t,times] ([1_t,times]' [1_t,times])^{-1} [1_t,times]'
//             (computed once by calc_H_L, passed in as an input rather
//             than recomputed here -- H doesn't depend on subject data)
//     omega_k = (1/(T-2)) sum_{l in node k} (D0 - H D0 H)_ll   (per node,
//               using node k's diagonal T x T block of D0)
//     omega = max(omega, epsilon)
//
// under a few missingness patterns, mirroring e_step.cpp's fixture and
// verification style. Also checks the epsilon floor engages and that
// t <= 2 is rejected.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         estimate_omega.cpp -o test_estimate_omega && ./test_estimate_omega

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
#include <stdexcept>

#ifdef TEST_NO_RCPP
  namespace Rcpp { template <typename... A> void stop(const char* m, A...) {
      throw std::runtime_error(m); } }
#else
  #include <Rcpp.h>
#endif

// ---------------------------------------------------------------- under test
void calc_H_L(const Eigen::MatrixXd & Zt, int t, Eigen::MatrixXd & H, Eigen::MatrixXd & L)
{
	Eigen::MatrixXd Z0 = Zt.block(0, 0, 2, t).transpose();
	Eigen::MatrixXd Gram0 = Z0.transpose() * Z0;
	H = Z0 * Gram0.ldlt().solve(Z0.transpose());

	Eigen::MatrixXd Gram = Zt * Zt.transpose();   // q x q, full Gram across all K nodes
	L = Gram.llt().matrixL();
}

void estimate_omega_core(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                         const std::vector<int> & off, const std::vector<int> & m,
                         const std::vector<Eigen::VectorXi> & map_idxs_kt,
                         const std::vector<char> & include,
                         const Eigen::MatrixXd & H,
                         Eigen::VectorXd & omega,
                         Eigen::MatrixXd & D0,
                         int n, int k, int t, int p,
                         double epsilon=1e-4)
{
	if (t <= 2) {
		Rcpp::stop("estimate_omega requires t > 2 timepoints per node (the closed-form estimator divides by T-2).");
	}
	const int kt = k*t;

	Eigen::MatrixXd SumRR  = Eigen::MatrixXd::Zero(kt, kt);
	Eigen::MatrixXd Ncount = Eigen::MatrixXd::Zero(kt, kt);

	for (int i = 0; i < n; ++i)
	{
		if (!include[i]) continue;
		int mi = m[i];
		if (mi == 0) continue;

		const Eigen::VectorXi & mask = map_idxs_kt[i];
		std::vector<int> active;
		active.reserve(mi);
		for (int s = 0; s < mask.size(); ++s) if (mask(s)) active.push_back(s);

		auto ri = r0.segment(off[i], mi);

		for (int a = 0; a < mi; ++a)
		{
			int c1 = active[a];
			double x1 = ri(a);
			for (int b = 0; b <= a; ++b)
			{
				int c2 = active[b];
				double x2 = ri(b);
				SumRR(c1, c2)  += x1 * x2;
				Ncount(c1, c2) += 1.0;
			}
		}
	}

	D0 = Eigen::MatrixXd::Zero(kt, kt);
	const double p_correction = double(p) / double(kt);
	for (int c1 = 0; c1 < kt; ++c1)
		for (int c2 = 0; c2 <= c1; ++c2)
			if (Ncount(c1, c2) > 0.0)
			{
				double denom = Ncount(c1, c2) - p_correction;
				if (denom > 0.0)
				{
					double val = SumRR(c1, c2) / denom;
					D0(c1, c2) = val;
					D0(c2, c1) = val;
				}
			}

	omega = Eigen::VectorXd(k);
	for (int j = 0; j < k; ++j)
	{
		Eigen::MatrixXd block = D0.block(j*t, j*t, t, t);
		Eigen::MatrixXd HDH = H * block * H;
		omega(j) = (block - HDH).diagonal().sum() / double(t - 2);
	}

	omega = omega.array().max(epsilon).matrix();
}

void estimate_omega(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                    const std::vector<int> & off, const std::vector<int> & m,
                    const std::vector<Eigen::VectorXi> & map_idxs_kt,
                    const Eigen::MatrixXd & H,
                    Eigen::VectorXd & omega,
                    Eigen::MatrixXd & D0,
                    int n, int k, int t, int p,
                    double epsilon=1e-4)
{
	std::vector<char> include(n, 1);
	estimate_omega_core(r0,Zt,off,m,map_idxs_kt,include,H,omega,D0,n,k,t,p,epsilon);
}

// ------------------------------------------------------------------ fixture
struct Fixture {
    int n, k, t, kt, p;
    Eigen::MatrixXd Zt;                     // 2k x kt
    Eigen::MatrixXd H, L;
    std::vector<Eigen::VectorXi> mask;      // n masks, each length kt
    std::vector<int> off, m;
    Eigen::VectorXd r0;                     // length M (sum of m)
    int M;
};

// pattern 0: complete (everyone observes every slot)
// pattern 1: whole nodes randomly missing per subject
// pattern 2: individual (node,time) slots randomly missing per subject
static Fixture build(int n, int k, int t, int p, int pattern, unsigned seed)
{
    Fixture f;
    f.n = n; f.k = k; f.t = t; f.kt = k*t; f.p = p;

    std::mt19937 gen(seed);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // times: distinct, not necessarily centered
    Eigen::VectorXd times(t);
    for (int j = 0; j < t; ++j) times(j) = 1.0 + 0.7*j;

    Eigen::MatrixXd masterZ = Eigen::MatrixXd::Zero(f.kt, 2*k);
    for (int l = 0; l < k; ++l) {
        for (int j = 0; j < t; ++j) {
            masterZ(l*t + j, 2*l)     = 1.0;
            masterZ(l*t + j, 2*l + 1) = times(j);
        }
    }
    f.Zt = masterZ.transpose();
    calc_H_L(f.Zt, t, f.H, f.L);

    f.mask.resize(n);
    f.off.resize(n);
    f.m.resize(n);
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXi mk = Eigen::VectorXi::Ones(f.kt);
        if (pattern == 1) {
            for (int l = 0; l < k; ++l)
                if (unif(gen) < 0.25) for (int j = 0; j < t; ++j) mk(l*t+j) = 0;
        } else if (pattern == 2) {
            for (int s = 0; s < f.kt; ++s) if (unif(gen) < 0.2) mk(s) = 0;
        }
        // guarantee at least one full node observed so N_jl>0 somewhere
        if (mk.sum() == 0) for (int j = 0; j < t; ++j) mk(j) = 1;
        f.mask[i] = mk;
        f.off[i] = cnt;
        f.m[i] = (int)mk.sum();
        cnt += f.m[i];
    }
    f.M = cnt;

    f.r0.resize(f.M);
    for (int i = 0; i < f.M; ++i) f.r0(i) = nrm(gen);

    return f;
}

// ------------------------------------------------------------- dense reference
static Eigen::VectorXd omega_dense(const Fixture& f, double epsilon, Eigen::MatrixXd & D0_ref)
{
    Eigen::MatrixXd SumRR  = Eigen::MatrixXd::Zero(f.kt, f.kt);
    Eigen::MatrixXd Ncount = Eigen::MatrixXd::Zero(f.kt, f.kt);

    for (int i = 0; i < f.n; ++i) {
        std::vector<int> idx;
        for (int s = 0; s < f.kt; ++s) if (f.mask[i](s)) idx.push_back(s);
        Eigen::VectorXd ri = f.r0.segment(f.off[i], f.m[i]);
        for (size_t a = 0; a < idx.size(); ++a) {
            for (size_t b = 0; b < idx.size(); ++b) {
                int j = idx[a], l = idx[b];
                SumRR(j,l) += ri(a) * ri(b);
                Ncount(j,l) += 1.0;
            }
        }
    }

    const double p_correction = double(f.p) / double(f.kt);
    D0_ref = Eigen::MatrixXd::Zero(f.kt, f.kt);
    for (int j = 0; j < f.kt; ++j)
        for (int l = 0; l < f.kt; ++l)
            if (Ncount(j,l) > 0) {
                double denom = Ncount(j,l) - p_correction;
                if (denom > 0.0) D0_ref(j,l) = SumRR(j,l) / denom;
            }

    Eigen::MatrixXd masterZ = f.Zt.transpose();
    Eigen::MatrixXd Z0 = masterZ.block(0, 0, f.t, 2);
    Eigen::MatrixXd H = Z0 * (Z0.transpose()*Z0).inverse() * Z0.transpose();

    Eigen::VectorXd omega(f.k);
    for (int node = 0; node < f.k; ++node) {
        Eigen::MatrixXd block = D0_ref.block(node*f.t, node*f.t, f.t, f.t);
        Eigen::MatrixXd HDH = H * block * H;
        double s = 0;
        for (int l = 0; l < f.t; ++l) s += (block - HDH)(l,l);
        omega(node) = s / double(f.t - 2);
    }
    return omega.array().max(epsilon).matrix();
}

// ------------------------------------------------------------------- driver
int main()
{
    const char* names[3] = {"complete", "node-missing", "slot-missing"};
    const double tol = 1e-8;
    const double epsilon = 1e-4;
    const int p = 4;   // fixed-effect parameter count used to exercise the p/KT correction
    int failures = 0;

    for (int pattern = 0; pattern < 3; ++pattern) {
        for (unsigned seed : {1u, 2u, 3u}) {
            Fixture f = build(/*n=*/30, /*k=*/3, /*t=*/6, p, pattern, seed);

            Eigen::MatrixXd D0_ref;
            const Eigen::VectorXd ref = omega_dense(f, epsilon, D0_ref);

            Eigen::VectorXd got;
            Eigen::MatrixXd D0_got;
            estimate_omega(f.r0, f.Zt, f.off, f.m, f.mask, f.H, got, D0_got, f.n, f.k, f.t, f.p, epsilon);

            const double rel = (got - ref).norm() / std::max(1.0, ref.norm());
            const double d0_rel = (D0_got - D0_ref).norm() / std::max(1.0, D0_ref.norm());
            const bool floor_ok = (got.array() >= epsilon - 1e-15).all();
            const bool ok = rel < tol && d0_rel < tol && floor_ok;
            if (!ok) ++failures;

            std::printf("%-14s seed=%u  |ref|=%10.4f  rel=%.2e  d0_rel=%.2e  %s\n",
                        names[pattern], seed, ref.norm(), rel, d0_rel, ok ? "PASS" : "FAIL");
        }
    }

    // p/KT correction actually changes D0 relative to the plain average
    // (sanity check that the correction isn't a no-op)
    {
        Fixture f = build(30, 3, 6, p, 0, 5);
        Eigen::MatrixXd D0_ref;
        omega_dense(f, epsilon, D0_ref);
        // compare against the *uncorrected* (p=0) denominator version
        Fixture f0 = f; f0.p = 0;
        Eigen::MatrixXd D0_uncorrected;
        omega_dense(f0, epsilon, D0_uncorrected);
        bool differs = (D0_ref - D0_uncorrected).norm() > 1e-10;
        if (!differs) ++failures;
        std::printf("%-14s %-16s %s\n", "p/KT correction active", "", differs ? "PASS" : "FAIL");
    }

    // epsilon floor actually engages when residuals are ~0
    {
        Fixture f = build(20, 2, 5, p, 0, 42);
        f.r0.setConstant(1e-8);
        Eigen::VectorXd got;
        Eigen::MatrixXd D0_got;
        estimate_omega(f.r0, f.Zt, f.off, f.m, f.mask, f.H, got, D0_got, f.n, f.k, f.t, f.p, epsilon);
        bool ok = (got.array() == epsilon).all();
        if (!ok) ++failures;
        std::printf("%-14s %-16s %s\n", "floor-engages", "", ok ? "PASS" : "FAIL");
    }

    // t <= 2 must be rejected
    {
        Fixture f = build(10, 2, 2, p, 0, 7);
        Eigen::VectorXd got;
        Eigen::MatrixXd D0_got;
        bool threw = false;
        try { estimate_omega(f.r0, f.Zt, f.off, f.m, f.mask, f.H, got, D0_got, f.n, f.k, f.t, f.p, epsilon); }
        catch (const std::exception&) { threw = true; }
        if (!threw) ++failures;
        std::printf("%-14s %-16s %s\n", "t<=2 rejected", "", threw ? "PASS" : "FAIL");
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
