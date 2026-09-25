// test_block_threshold.cpp
//
// Part 1: compares block_threshold's core (man/algos.tex, "BlockThreshold")
// against a brute-force dense computation, for a fixed delta:
//
//     Gamma  = Delta + G   (computed by the caller, e.g. block_threshold_D)
//     Psi_jl = delta * sqrt(tr(Gamma_jj)*tr(Gamma_ll)*log(k)/n)
//     C_jl   = max(1 - Psi_jl/||G_jl||_F, 0) * G_jl,  j != l
//     C_jj   = G_jj
//
// Part 2: block_threshold_D (the cross-validated delta search, man/algos.tex
// "New DCENt 1" call site: C_hat <- BlockThreshold(G,K,N,Delta), where
// BlockThreshold itself derives Gamma = Delta+G internally). Since
// std::shuffle's exact fold assignment is standard-library-defined (same
// non-portability caveat noted elsewhere in this project, e.g.
// a2_threshold_D / test/estimate_DEbeta.R), this is checked via
// invariants rather than an exact dense reference:
//   - C is symmetric
//   - diagonal 2x2 blocks of C equal G's diagonal blocks exactly
//     (BlockThreshold never penalizes C_jj)
//   - every off-diagonal block's shrinkage factor is in [0,1], i.e.
//     ||C_jl||_F <= ||G_jl||_F
//   - exact reproducibility: same seed -> bit-identical C
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         block_threshold.cpp -o test_block_threshold && ./test_block_threshold

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <numeric>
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
void Z_assemble_IP_loc(const Eigen::Ref<const Eigen::MatrixXd>& masterZt,
                       const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                       Eigen::Ref<Eigen::MatrixXd> Zt_out)
{
    int col = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Zt_out.col(col++) = masterZt.col(s);
}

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

void whiten_D_Z(const Eigen::MatrixXd & Zt,
				const Eigen::MatrixXd & L,
				const Eigen::VectorXd & omega,
				const Eigen::MatrixXd & D0,
				Eigen::MatrixXd & G,
				Eigen::MatrixXd & Delta,
				int k, int t)
{
	Eigen::VectorXd Omega_full(k*t);
	for (int j = 0; j < k; ++j)
		for (int l = 0; l < t; ++l)
			Omega_full(j*t + l) = omega(j);

	Eigen::MatrixXd LZ = L.triangularView<Eigen::Lower>().solve(Zt);  // L^{-1} Z^T, q x kt

	G     = LZ * (D0 - Eigen::MatrixXd(Omega_full.asDiagonal())) * LZ.transpose();
	Delta = LZ * Omega_full.asDiagonal() * LZ.transpose();
}

void block_threshold(const Eigen::MatrixXd & G,
					 const Eigen::MatrixXd & Gamma,
					 double delta,
					 int k, int n,
					 Eigen::MatrixXd & C)
{
	C = G;
	for (int j = 0; j < k; ++j)
	{
		for (int l = 0; l < j; ++l)
		{
			double psi_jl = delta * std::sqrt(Gamma.block(2*j,2*j,2,2).trace() *
			                                   Gamma.block(2*l,2*l,2,2).trace() *
			                                   std::log((double)k) / double(n));
			Eigen::MatrixXd Gjl = G.block(2*j,2*l,2,2);
			double gnorm = Gjl.norm();
			double shrink = (gnorm > 0.0) ? std::max(1.0 - psi_jl/gnorm, 0.0) : 0.0;
			C.block(2*j,2*l,2,2) = shrink * Gjl;
			C.block(2*l,2*j,2,2) = shrink * Gjl.transpose();
		}
	}
}

void individual_threshold(const Eigen::MatrixXd & G,
                          const Eigen::MatrixXd & Gamma,
                          double delta,
                          int k, int n,
                          Eigen::MatrixXd & C)
{
	C = G;
	int q = 2*k;
	for (int r = 0; r < q; ++r)
	{
		for (int c = 0; c < q; ++c)
		{
			if (r == c) continue;
			double psi_rc = delta * std::sqrt(Gamma(r,r) * Gamma(c,c) *
			                                   std::log((double)q) / double(n));
			double g = G(r,c);
			double shrink = std::max(std::abs(g) - psi_rc, 0.0);
			C(r,c) = (g >= 0.0 ? 1.0 : -1.0) * shrink;
		}
	}
}

void block_threshold_D(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                       const Eigen::MatrixXd & H, const Eigen::MatrixXd & L,
                       const std::vector<int> & off, const std::vector<int> & m,
                       const std::vector<Eigen::VectorXi> & map_idxs_kt,
                       const Eigen::MatrixXd & G,
                       const Eigen::MatrixXd & Delta,
                       Eigen::MatrixXd & C,
                       int n, int k, int t, int p,
                       bool use_individual_threshold=true,
                       int n_fold=5, int seed=1234, bool timings=false)
{
	auto rng = std::default_random_engine(seed);
	const int q = 2*k;

	Eigen::MatrixXd Gamma = Delta + G;

	double upper = 0.0;
	if (use_individual_threshold) {
		for (int r = 0; r < q; ++r) {
			for (int c = 0; c < r; ++c) {
				double scale = std::sqrt(Gamma(r,r) * Gamma(c,c) *
				                          std::log((double)q) / double(n));
				if (scale <= 0.0) continue;
				upper = std::max(upper, std::abs(G(r,c)) / scale);
			}
		}
	} else {
		for (int j = 0; j < k; ++j) {
			for (int l = 0; l < j; ++l) {
				double scale = std::sqrt(Gamma.block(2*j,2*j,2,2).trace() *
				                          Gamma.block(2*l,2*l,2,2).trace() *
				                          std::log((double)k) / double(n));
				if (scale <= 0.0) continue;
				double gnorm = G.block(2*j,2*l,2,2).norm();
				upper = std::max(upper, gnorm / scale);
			}
		}
	}
	if (upper <= 0.0) { C = G; return; }

	int actual_folds = std::min(n_fold, n);
	if (actual_folds < 2) {
		if (use_individual_threshold) individual_threshold(G, Gamma, 1.0, k, n, C);
		else                           block_threshold(G, Gamma, 1.0, k, n, C);
		return;
	}

	int nParam = 100;
	std::vector<double> params(nParam);
	double lower = 0.0;
	double jump = (upper - lower) / double(nParam);
	double ctr = lower;
	std::generate(params.begin(), params.end(), [&ctr,&jump]{ return ctr += jump; });

	std::vector<int> part(n);
	std::iota(part.begin(), part.end(), 0);
	std::shuffle(part.begin(), part.end(), rng);
	for (int i = 0; i < (int)part.size(); ++i) part[i] = part[i] % actual_folds;

	Eigen::MatrixXd error = Eigen::MatrixXd::Zero(actual_folds, nParam);

	for (int i = 0; i < actual_folds; ++i)
	{
		std::vector<char> include_train(n), include_test(n);
		for (int s = 0; s < n; ++s) {
			bool is_test = (part[s] == i);
			include_train[s] = !is_test;
			include_test[s]  = is_test;
		}

		Eigen::VectorXd omega_train, omega_test;
		Eigen::MatrixXd D0_train, D0_test;
		estimate_omega_core(r0,Zt,off,m,map_idxs_kt,include_train,H,omega_train,D0_train,n,k,t,p);
		estimate_omega_core(r0,Zt,off,m,map_idxs_kt,include_test, H,omega_test, D0_test, n,k,t,p);

		Eigen::MatrixXd G_train, Delta_train_unused, G_test, Delta_test_unused;
		whiten_D_Z(Zt, L, omega_train, D0_train, G_train, Delta_train_unused, k, t);
		whiten_D_Z(Zt, L, omega_test,  D0_test,  G_test,  Delta_test_unused,  k, t);

		for (int jp = 0; jp < nParam; ++jp)
		{
			Eigen::MatrixXd C_train;
			if (use_individual_threshold) individual_threshold(G_train, Gamma, params[jp], k, n, C_train);
			else                           block_threshold(G_train, Gamma, params[jp], k, n, C_train);
			double sq_err = 0.0;
			for (int r = 0; r < q; ++r)
				for (int c = 0; c < q; ++c) {
					double diff = C_train(r,c) - G_test(r,c);
					sq_err += diff*diff;
				}
			error(i,jp) = (std::isnan(sq_err) || std::isinf(sq_err))
			            ? std::numeric_limits<double>::max()/10000.0
			            : std::sqrt(sq_err);
		}
	}

	Eigen::Index minIndex;
	error.colwise().sum().minCoeff(&minIndex);
	if (use_individual_threshold) individual_threshold(G, Gamma, params[minIndex], k, n, C);
	else                           block_threshold(G, Gamma, params[minIndex], k, n, C);
}

// ------------------------------------------------------------- dense reference (Part 1)
static Eigen::MatrixXd block_threshold_dense(const Eigen::MatrixXd& G, const Eigen::MatrixXd& Gamma,
                                             double delta, int k, int n)
{
    Eigen::MatrixXd C = G;
    for (int j = 0; j < k; ++j) {
        for (int l = 0; l < k; ++l) {
            if (j == l) continue;
            double trj = Gamma.block(2*j,2*j,2,2).trace();
            double trl = Gamma.block(2*l,2*l,2,2).trace();
            double psi = delta * std::sqrt(trj * trl * std::log((double)k) / double(n));
            Eigen::MatrixXd Gjl = G.block(2*j,2*l,2,2);
            double gnorm = Gjl.norm();
            double shrink = (gnorm > 0.0) ? std::max(1.0 - psi/gnorm, 0.0) : 0.0;
            C.block(2*j,2*l,2,2) = shrink * Gjl;
        }
    }
    return C;
}

static Eigen::MatrixXd individual_threshold_dense(const Eigen::MatrixXd& G, const Eigen::MatrixXd& Gamma,
                                                   double delta, int k, int n)
{
    int q = 2*k;
    Eigen::MatrixXd C = G;
    for (int r = 0; r < q; ++r) {
        for (int c = 0; c < q; ++c) {
            if (r == c) continue;
            double psi = delta * std::sqrt(Gamma(r,r) * Gamma(c,c) * std::log((double)q) / double(n));
            double g = G(r,c);
            double shrink = std::max(std::abs(g) - psi, 0.0);
            C(r,c) = (g >= 0.0 ? 1.0 : -1.0) * shrink;
        }
    }
    return C;
}

// ------------------------------------------------------------------ fixture (shared)
struct Fixture {
    int n, k, t, kt, q, p;
    Eigen::MatrixXd Zt, H, L;
    std::vector<Eigen::VectorXi> mask;
    std::vector<int> off, m;
    Eigen::VectorXd r0;
    Eigen::MatrixXd G, Delta, Gamma;   // Gamma = Delta + G, what block_threshold's Psi actually uses
};

static Fixture build(int n, int k, int t, int p, unsigned seed)
{
    Fixture f;
    f.n=n; f.k=k; f.t=t; f.kt=k*t; f.q=2*k; f.p=p;

    std::mt19937 gen(seed);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    Eigen::VectorXd times(t);
    for (int j = 0; j < t; ++j) times(j) = 1.0 + 0.7*j;

    Eigen::MatrixXd masterZ = Eigen::MatrixXd::Zero(f.kt, f.q);
    for (int l = 0; l < k; ++l)
        for (int j = 0; j < t; ++j) {
            masterZ(l*t+j, 2*l) = 1.0;
            masterZ(l*t+j, 2*l+1) = times(j);
        }
    f.Zt = masterZ.transpose();
    calc_H_L(f.Zt, t, f.H, f.L);

    f.mask.resize(n); f.off.resize(n); f.m.resize(n);
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXi mk = Eigen::VectorXi::Ones(f.kt);
        for (int s = 0; s < f.kt; ++s) if (unif(gen) < 0.15) mk(s) = 0;
        if (mk.sum() == 0) for (int j = 0; j < t; ++j) mk(j) = 1;
        f.mask[i] = mk;
        f.off[i] = cnt;
        f.m[i] = (int)mk.sum();
        cnt += f.m[i];
    }
    f.r0.resize(cnt);
    for (int i = 0; i < cnt; ++i) f.r0(i) = nrm(gen);

    Eigen::VectorXd omega;
    Eigen::MatrixXd D0;
    estimate_omega(f.r0, f.Zt, f.off, f.m, f.mask, f.H, omega, D0, n, k, t, p);
    whiten_D_Z(f.Zt, f.L, omega, D0, f.G, f.Delta, k, t);
    f.Gamma = f.Delta + f.G;

    return f;
}

int main()
{
    const double tol = 1e-10;
    int failures = 0;

    // ---- Part 1: block_threshold core vs dense reference ----
    printf("-- block_threshold (fixed delta) --\n");
    for (int k : {3, 4, 5}) {
        Fixture f = build(40, k, 6, 3, 100+k);
        for (double delta : {0.0, 0.3, 1.0, 3.0, 10.0}) {
            Eigen::MatrixXd C_ref = block_threshold_dense(f.G, f.Gamma, delta, f.k, f.n);
            Eigen::MatrixXd C_got;
            block_threshold(f.G, f.Gamma, delta, f.k, f.n, C_got);
            double rel = (C_got - C_ref).norm() / std::max(1.0, C_ref.norm());
            bool diag_ok = true;
            for (int j = 0; j < f.k; ++j)
                if ((C_got.block(2*j,2*j,2,2) - f.G.block(2*j,2*j,2,2)).norm() > 1e-12) diag_ok = false;
            bool ok = rel < tol && diag_ok;
            if (!ok) ++failures;
            printf("  k=%d delta=%-5.2g  rel=%.2e  diag_ok=%d  %s\n", k, delta, rel, diag_ok, ok?"PASS":"FAIL");
        }
    }

    // delta=0 should be a no-op (C == G exactly)
    {
        Fixture f = build(40, 4, 6, 3, 555);
        Eigen::MatrixXd C;
        block_threshold(f.G, f.Gamma, 0.0, f.k, f.n, C);
        bool ok = (C - f.G).norm() < 1e-12;
        if (!ok) ++failures;
        printf("  delta=0 is no-op                          %s\n", ok?"PASS":"FAIL");
    }

    // huge delta should zero every off-diagonal block
    {
        Fixture f = build(40, 4, 6, 3, 556);
        Eigen::MatrixXd C;
        block_threshold(f.G, f.Gamma, 1e6, f.k, f.n, C);
        bool offdiag_zero = true;
        for (int j = 0; j < f.k; ++j)
            for (int l = 0; l < f.k; ++l)
                if (j != l && C.block(2*j,2*l,2,2).norm() > 1e-9) offdiag_zero = false;
        if (!offdiag_zero) ++failures;
        printf("  huge delta zeroes off-diagonal blocks      %s\n", offdiag_zero?"PASS":"FAIL");
    }

    // ---- Part 1b: individual_threshold core vs dense reference ----
    printf("\n-- individual_threshold (fixed delta) --\n");
    for (int k : {3, 4, 5}) {
        Fixture f = build(40, k, 6, 3, 100+k);
        for (double delta : {0.0, 0.3, 1.0, 3.0, 10.0}) {
            Eigen::MatrixXd C_ref = individual_threshold_dense(f.G, f.Gamma, delta, f.k, f.n);
            Eigen::MatrixXd C_got;
            individual_threshold(f.G, f.Gamma, delta, f.k, f.n, C_got);
            double rel = (C_got - C_ref).norm() / std::max(1.0, C_ref.norm());
            // Only the literal diagonal (variances) is protected -- a
            // node's own intercept/slope covariance is NOT, unlike
            // block_threshold's whole-diagonal-block pass-through.
            bool diag_ok = (C_got.diagonal() - f.G.diagonal()).norm() < 1e-12;
            bool ok = rel < tol && diag_ok;
            if (!ok) ++failures;
            printf("  k=%d delta=%-5.2g  rel=%.2e  diag_ok=%d  %s\n", k, delta, rel, diag_ok, ok?"PASS":"FAIL");
        }
    }

    // delta=0 should be a no-op (C == G exactly)
    {
        Fixture f = build(40, 4, 6, 3, 555);
        Eigen::MatrixXd C;
        individual_threshold(f.G, f.Gamma, 0.0, f.k, f.n, C);
        bool ok = (C - f.G).norm() < 1e-12;
        if (!ok) ++failures;
        printf("  delta=0 is no-op                          %s\n", ok?"PASS":"FAIL");
    }

    // huge delta should zero every off-diagonal entry, including a node's
    // own intercept/slope covariance (only the literal diagonal survives)
    {
        Fixture f = build(40, 4, 6, 3, 556);
        Eigen::MatrixXd C;
        individual_threshold(f.G, f.Gamma, 1e6, f.k, f.n, C);
        bool offdiag_zero = true;
        for (int r = 0; r < f.q; ++r)
            for (int c = 0; c < f.q; ++c)
                if (r != c && std::abs(C(r,c)) > 1e-9) offdiag_zero = false;
        bool own_pair_thresholded = false;   // proves the same-node entry isn't just always surviving
        for (int j = 0; j < f.k; ++j)
            if (std::abs(C(2*j, 2*j+1)) < 1e-9 && std::abs(f.G(2*j, 2*j+1)) > 1e-6) own_pair_thresholded = true;
        bool ok = offdiag_zero && own_pair_thresholded;
        if (!ok) ++failures;
        printf("  huge delta zeroes ALL off-diagonal entries %s\n", ok?"PASS":"FAIL");
    }

    // ---- Part 2: block_threshold_D invariants (block mode) ----
    printf("\n-- block_threshold_D, block mode (cross-validated delta) --\n");
    for (int k : {3, 4, 5}) {
        for (unsigned seed : {1u, 2u, 3u}) {
            Fixture f = build(50, k, 6, 3, 200+k*10+seed);

            Eigen::MatrixXd C;
            block_threshold_D(f.r0, f.Zt, f.H, f.L, f.off, f.m, f.mask, f.G, f.Delta, C,
                              f.n, f.k, f.t, f.p, /*use_individual_threshold=*/false,
                              /*n_fold=*/5, /*seed=*/42, false);

            bool sym_ok = (C - C.transpose()).norm() / std::max(1.0, C.norm()) < 1e-10;

            bool diag_ok = true;
            for (int j = 0; j < f.k; ++j)
                if ((C.block(2*j,2*j,2,2) - f.G.block(2*j,2*j,2,2)).norm() > 1e-10) diag_ok = false;

            bool shrink_ok = true;
            for (int j = 0; j < f.k; ++j)
                for (int l = 0; l < j; ++l)
                    if (C.block(2*j,2*l,2,2).norm() > f.G.block(2*j,2*l,2,2).norm() + 1e-10) shrink_ok = false;

            // reproducibility: same seed -> identical C
            Eigen::MatrixXd C2;
            block_threshold_D(f.r0, f.Zt, f.H, f.L, f.off, f.m, f.mask, f.G, f.Delta, C2,
                              f.n, f.k, f.t, f.p, false, 5, 42, false);
            bool repro_ok = (C - C2).norm() < 1e-14;

            bool ok = sym_ok && diag_ok && shrink_ok && repro_ok;
            if (!ok) ++failures;
            printf("  k=%d seed=%u  sym=%d diag=%d shrink=%d repro=%d  %s\n",
                   k, seed, sym_ok, diag_ok, shrink_ok, repro_ok, ok?"PASS":"FAIL");
        }
    }

    // ---- Part 2b: block_threshold_D invariants (individual mode) ----
    printf("\n-- block_threshold_D, individual mode (cross-validated delta) --\n");
    for (int k : {3, 4, 5}) {
        for (unsigned seed : {1u, 2u, 3u}) {
            Fixture f = build(50, k, 6, 3, 200+k*10+seed);

            Eigen::MatrixXd C;
            block_threshold_D(f.r0, f.Zt, f.H, f.L, f.off, f.m, f.mask, f.G, f.Delta, C,
                              f.n, f.k, f.t, f.p, /*use_individual_threshold=*/true,
                              /*n_fold=*/5, /*seed=*/42, false);

            bool sym_ok = (C - C.transpose()).norm() / std::max(1.0, C.norm()) < 1e-10;

            // Only the literal diagonal is protected in individual mode --
            // a node's own intercept/slope covariance is thresholded like
            // any other off-diagonal entry.
            bool diag_ok = (C.diagonal() - f.G.diagonal()).norm() < 1e-10;

            // entrywise shrink invariant: every off-diagonal entry's
            // magnitude can only shrink (or stay), never grow
            bool shrink_ok = true;
            for (int r = 0; r < f.q; ++r)
                for (int c = 0; c < f.q; ++c)
                    if (r != c && std::abs(C(r,c)) > std::abs(f.G(r,c)) + 1e-10) shrink_ok = false;

            // this is the one thing block mode structurally can't do: some
            // entries of an off-diagonal node-pair block zeroed while
            // others in the SAME block survive
            bool has_partial_block = false;
            for (int j = 0; j < f.k && !has_partial_block; ++j)
                for (int l = 0; l < j; ++l) {
                    Eigen::MatrixXd blk = C.block(2*j,2*l,2,2);
                    int nz = (blk.array().abs() > 1e-9).count();
                    if (nz > 0 && nz < 4) has_partial_block = true;
                }

            Eigen::MatrixXd C2;
            block_threshold_D(f.r0, f.Zt, f.H, f.L, f.off, f.m, f.mask, f.G, f.Delta, C2,
                              f.n, f.k, f.t, f.p, true, 5, 42, false);
            bool repro_ok = (C - C2).norm() < 1e-14;

            bool ok = sym_ok && diag_ok && shrink_ok && repro_ok;
            if (!ok) ++failures;
            printf("  k=%d seed=%u  sym=%d diag=%d shrink=%d repro=%d partial_block=%d  %s\n",
                   k, seed, sym_ok, diag_ok, shrink_ok, repro_ok, has_partial_block, ok?"PASS":"FAIL");
        }
    }

    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
