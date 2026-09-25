#define STRICT_R_HEADERS
#define EIGEN_PERMANENTLY_DISABLE_STUPID_WARNINGS
#include "utils.h"


void Z_assemble_IP_loc_A1(const Eigen::Ref<const Eigen::MatrixXd>& masterZt,
                       const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                       Eigen::Ref<Eigen::MatrixXd> Zt_out)
{
    int col = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Zt_out.col(col++) = masterZt.col(s);
}

void Et_assemble_IP_loc_A1(const Eigen::Ref<const Eigen::VectorXd>& E,  // length k
                        const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                        Eigen::Ref<Eigen::VectorXd> Et_out,
                        int t)
{
    int idx = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Et_out(idx++) = E(s / t);   // s / t is the protein index
}

// Diagnostic only (verbose mode): reports ||M||_F, the smallest/largest
// eigenvalue of M's symmetrized part, and how far M actually is from
// symmetric to begin with. Used at every major checkpoint of estimate_all
// below to triage a bad final Sigma into (a) a data-generation issue (bad
// values already visible in D0/omega, before any algorithm-specific code
// runs), (b) an implementation bug (e.g. asymmetry beyond floating-point
// noise, or G/Delta silently violating the invariants their comments
// claim -- see the Delta-deviation check below), or (c) the algorithm
// itself struggling (e.g. min_eig collapsing only after thresholding/
// Dykstra, with everything upstream looking sane).
static void report_matrix(const char * label, const Eigen::MatrixXd & M)
{
    double asym = (M - M.transpose()).norm();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (M + M.transpose()));
    double min_eig = es.eigenvalues().minCoeff();
    double max_eig = es.eigenvalues().maxCoeff();
    Rcpp::Rcout << "  " << label << ": dim=" << M.rows() << "x" << M.cols()
                << "  ||.||_F=" << M.norm()
                << "  min_eig=" << min_eig << "  max_eig=" << max_eig
                << "  asymmetry=" << asym << "\n";
}

// Calculate preliminaries (man/algos.tex, "New DCENt 1", "Calculate
// preliminaries"): the single, global H and L used throughout the rest
// of the algorithm. Both are pure functions of the (complete,
// all-timepoints) master design Zt/k/t, not of which subjects are
// included -- computed once here (by estimate_all) and threaded through
// as inputs to estimate_omega_core/whiten_D_Z/block_threshold_D, instead
// of each of those recomputing it (block_threshold_D in particular would
// otherwise recompute an identical H/L on every CV fold, for no reason).
//   H = Z(Z^TZ)^{-1}Z^T   (shared T x T per-node hat matrix; see
//       estimate_omega_core's comment for why the T x T per-node block
//       equals the paper's global KT x KT H)
//   L = chol(Z^TZ)        (q x q, the FULL Gram matrix across all K
//       nodes -- Z here is the whole master design, not one node's
//       block. Eigen's *lower*-triangular convention; see whiten_D_Z's
//       comment for the resulting sandwich-order swap.)
void calc_H_L(const Eigen::MatrixXd & Zt, int t, Eigen::MatrixXd & H, Eigen::MatrixXd & L)
{
	// H: shared T x T per-node hat matrix, built from any single node's
	// [1,t] design block (every node uses the identical design).
	Eigen::MatrixXd Z0 = Zt.block(0, 0, 2, t).transpose();
	Eigen::MatrixXd Gram0 = Z0.transpose() * Z0;
	H = Z0 * Gram0.ldlt().solve(Z0.transpose());

	// L: chol of the FULL q x q Gram matrix Z^T Z = Zt * Zt^T (Z = the
	// complete master design across all K nodes, Zt = Z^T) -- not just
	// one node's 2x2 block. Needed by whiten_D_Z/block_threshold_D,
	// which operate in the full q-dimensional space.
	Eigen::MatrixXd Gram = Zt * Zt.transpose();
	L = Gram.llt().matrixL();
}

// Closed-form estimate of Omega (man/algos.tex, "New DCENt 1", "Closed
// form estimate of Omega"). Returns lowercase omega, length k (one
// variance per node) -- the same role/shape as Lambda_E/E in
// algo2v2.cpp. Capital Omega in the paper is the length-k*t broadcast
// diagonal (used later as V0 = Z*D*Z' + Omega); callers broadcast omega
// to that on demand rather than this function pre-expanding it. Also
// returns D0 (kt x kt), needed downstream by whiten_D_Z so it isn't
// recomputed.
//
// Math:
//   D0_jl = (1/(|N_jl| - p/KT)) sum_i r_ij*r_il, pairwise-complete over
//           subjects observed at both slots j and l (uncentered -- r0 is
//           already ~0-mean from the initial beta fit, so no demeaning
//           term; the p/KT correction accounts for the p fixed-effect
//           parameters spent estimating beta, spread proportionally
//           across the KT slot pairs).
//   H (input, from calc_H_L) is the shared T x T hat matrix of the
//     per-node time design [1,t] (every node uses the identical design;
//     equals the diagonal block of the paper's global H = Z(Z^TZ)^{-1}Z^T
//     since the global Z is block-diagonal per node).
//   omega_k = (1/(T-2)) * sum_l (D0^(kk) - H D0^(kk) H)_ll   over node k's
//     diagonal T x T block D0^(kk) of D0. T-2 = T - tr(H) since H has
//     rank 2 (intercept + slope); this is what makes the divisor a fixed
//     constant rather than something that varies with missingness.
//   omega = max(omega, epsilon), applied per node.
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
	{
		for (int c2 = 0; c2 <= c1; ++c2)
		{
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

// Thin wrapper over estimate_omega_core with all subjects included --
// off/m are the same per-subject offset/count arrays estimate_DEbeta
// precomputes once in algo2v2.cpp (m[i] = map_idxs_kt[i].sum(); off[i] =
// running sum of m[0..i-1]).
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

// Transform D and Z into whitened space (man/algos.tex, "New DCENt 1",
// "Transform D and Z into whitened space", current revision -- no more
// per-subject loop; this is now a single closed-form transform of the
// already-computed D0/omega using the global L (from "Calculate
// preliminaries") and the global (complete, all-timepoints) master Z.
//
// Convention note: the paper writes L <- chol(Z^T Z) and the sandwich as
// L^{-T}(.)L^{-1}, which is correct if L is the *upper*-triangular
// factor (Z^TZ = L^T L, R's chol() convention). This codebase's L is
// built via Eigen's .matrixL() (*lower*-triangular, Z^TZ = L L^T, the
// convention used everywhere else here, e.g. the old ZtZ() helper) --
// with a lower L the equivalent sandwich is L^{-1}(.)L^{-T} (order
// swapped from the literal pseudocode). Verified numerically: only this
// order reproduces the paper's claimed Delta = diag(omega_1,omega_1,
// ...,omega_K,omega_K) (see test/whiten_D_Z.cpp's shortcut check); the
// literal L^{-T}(.)L^{-1} order does not, for a lower-triangular L.
//
//   Omega_full = broadcast(omega) to length k*t (node j's value repeated
//                across its t slots)
//   M     = D0 - diag(Omega_full)                    (kt x kt)
//   G     = L^{-1} Z^T M Z L^{-T}                     (q x q; "estimates C = LDL^T")
//   Delta = L^{-1} Z^T diag(Omega_full) Z L^{-T}      (q x q; algebraically
//     = diag(omega_1,omega_1,...,omega_K,omega_K) since Z, Z^TZ, and L are
//     all block-diagonal per node -- computed via the literal sandwich
//     here rather than that shortcut, to stay faithful to the pseudocode)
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

// BlockThreshold (man/algos.tex, "BlockThreshold"). Block-soft-thresholds
// G's off-diagonal 2x2 (node,node) blocks; diagonal blocks pass through
// unpenalized (C_jj = G_jj).
//
//   Gamma  = Delta + G   (computed by the caller, passed in)
//   Psi_jl = delta * sqrt(tr(Gamma_jj) * tr(Gamma_ll) * log(k) / n)
//   C_jl   = max(1 - Psi_jl/||G_jl||_F, 0) * G_jl,  j != l
//   C_jj   = G_jj
//
// n here is always the FULL subject count, even when this is called on
// a train-fold G during cross-validation (see block_threshold_D) --
// Gamma and n together only set Psi's scale and are fixed at their
// full-data values throughout CV; only delta is swept.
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

// IndividualThreshold: entrywise sibling of BlockThreshold (see
// block_threshold's comment) -- not from man/algos.tex (which only spells
// out block-level thresholding for "New DCENt 1"), but the direct entrywise
// analog of the same formula: classic Cai-Liu adaptive thresholding applied
// to each scalar entry of G independently, instead of shrinking a whole
// 2x2 node-pair block by one shared factor. Only the literal diagonal
// (r==c, the variance terms) passes through unpenalized -- unlike
// BlockThreshold, a node's own intercept/slope covariance (the off-diagonal
// entry of its 2x2 diagonal block) is thresholded like any other entry,
// since "individual-level" means every off-diagonal scalar is its own
// decision, not just cross-node ones.
//
//   Gamma  = Delta + G   (computed by the caller, passed in; q x q, q=2k)
//   Psi_rc = delta * sqrt(Gamma_rr * Gamma_cc * log(q) / n)   for r != c
//   C_rc   = sign(G_rc) * max(|G_rc| - Psi_rc, 0)             for r != c
//   C_rr   = G_rr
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
			if (r == c) continue;   // literal diagonal only: pass through
			double psi_rc = delta * std::sqrt(Gamma(r,r) * Gamma(c,c) *
			                                   std::log((double)q) / double(n));
			double g = G(r,c);
			double shrink = std::max(std::abs(g) - psi_rc, 0.0);
			C(r,c) = (g >= 0.0 ? 1.0 : -1.0) * shrink;
		}
	}
}

// Cross-validated delta for BlockThreshold/IndividualThreshold (man/algos.tex,
// "New DCENt 1", call site: C_hat <- BlockThreshold(G,K,N,Delta), "delta
// chosen through cross-validation"). Mirrors a2_threshold_D's CV structure
// exactly: Delta (hence Psi's scale) and n stay FIXED at their full-data
// values throughout CV -- only delta is swept. Per fold, only G is
// recomputed (via estimate_omega_core + whiten_D_Z, restricted to that
// fold's train/test subjects, ala e_step); D0/omega feed only G, never
// Delta.
//
// use_individual_threshold selects which of the two thresholding functions
// is cross-validated: block_threshold (whole 2x2 node-pair blocks shrink
// together) when false, or individual_threshold (each scalar entry shrinks
// on its own) when true. Everything else -- the delta grid, the CV folds,
// Gamma -- is identical between the two; only the swapped-in function
// differs.
void block_threshold_D(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                       const Eigen::MatrixXd & H, const Eigen::MatrixXd & L,
                       const std::vector<int> & off, const std::vector<int> & m,
                       const std::vector<Eigen::VectorXi> & map_idxs_kt,
                       const Eigen::MatrixXd & G,      // full-data G, from whiten_D_Z
                       const Eigen::MatrixXd & Delta,  // full-data Delta, from whiten_D_Z (fixed throughout CV)
                       Eigen::MatrixXd & C,
                       int n, int k, int t, int p,
                       bool use_individual_threshold=true,
                       int n_fold=5, int seed=1234, bool timings=false,
                       bool verbose=false)
{
	auto rng = std::default_random_engine(seed);
	const int q = 2*k;

	Eigen::MatrixXd Gamma = Delta + G;

	// Grid bounds for delta: 0 up to the value that fully zeroes even the
	// largest off-diagonal block/entry (Psi >= the corresponding magnitude
	// of G), mirroring a2_thresholdRange's ratio-of-magnitude-to-scale
	// approach for algo 2's lambda.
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
	if (upper <= 0.0) {
		if (verbose) Rcpp::Rcout << "  block_threshold_D: delta upper bound is 0 (K<2, or G already all-zero off-diagonal) -- skipping thresholding, C = G\n";
		C = G; return;   // K<2, or all off-diagonal entries/blocks already zero
	}

	int actual_folds = std::min(n_fold, n);
	if (actual_folds < 2) {
		if (verbose) Rcpp::Rcout << "  block_threshold_D: only " << n << " subject(s) -- too few for CV, applying delta=1 directly\n";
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

		#pragma omp parallel for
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
	double min_cv_error = error.colwise().sum().minCoeff(&minIndex);
	if (use_individual_threshold) individual_threshold(G, Gamma, params[minIndex], k, n, C);
	else                           block_threshold(G, Gamma, params[minIndex], k, n, C);

	if (verbose)
	{
		// delta at either end of the grid is a red flag: delta~0 means CV
		// preferred essentially no thresholding at all (support S will be
		// ~fully dense), delta~upper means it preferred zeroing out nearly
		// every off-diagonal block/entry (S will be ~diagonal-only) --
		// either extreme is worth knowing about before looking further
		// downstream at Dykstra/D.
		Rcpp::Rcout << "  block_threshold_D (" << (use_individual_threshold ? "individual" : "block")
		            << "): delta grid=[0, " << upper << "]  chosen delta=" << params[minIndex]
		            << " (index " << minIndex << "/" << nParam << ")"
		            << "  min CV error (summed over " << actual_folds << " folds)=" << min_cv_error << "\n";
	}
}

// Support pattern S (man/algos.tex, "New DCENt 1": S <- {(j,l) | C_hat_jl
// != 0}), derived from block_threshold_D's block-soft-thresholded C.
// Represented as a k x k 0/1 matrix over NODE pairs (not q x q slot
// pairs): S(j,l)=1 iff the 2x2 (j,l) sub-block of C is nonzero. The
// diagonal is always 1 (BlockThreshold never zeroes C_jj). Pairs with
// entry_support below -- expand_block_support converts this k x k
// node-pair mask into the q x q entrywise mask project_support/dykstra
// actually consume.
Eigen::MatrixXi block_support(const Eigen::MatrixXd & C, int k, double zero_tol=1e-12)
{
	Eigen::MatrixXi S = Eigen::MatrixXi::Zero(k, k);
	for (int j = 0; j < k; ++j)
	{
		S(j, j) = 1;
		for (int l = 0; l < j; ++l)
		{
			int in_support = (C.block(2*j, 2*l, 2, 2).norm() > zero_tol) ? 1 : 0;
			S(j, l) = S(l, j) = in_support;
		}
	}
	return S;
}

// Broadcast a k x k node-pair support mask (from block_support) out to the
// q x q entrywise mask project_support/dykstra operate on: every entry of
// an in-support (j,l) block becomes 1, every entry of an out-of-support
// block becomes 0 -- so block mode's "all four entries survive together or
// not at all" behavior is exactly reproduced once expanded.
Eigen::MatrixXi expand_block_support(const Eigen::MatrixXi & S_block, int k)
{
	int q = 2*k;
	Eigen::MatrixXi S = Eigen::MatrixXi::Zero(q, q);
	for (int j = 0; j < k; ++j)
		for (int l = 0; l < k; ++l)
			if (S_block(j, l))
				S.block(2*j, 2*l, 2, 2).setOnes();
	return S;
}

// Entrywise support pattern, the individual_threshold analog of
// block_support: S(r,c)=1 iff C_rc is nonzero, EXCEPT the literal diagonal
// (r==c), which is always 1 (individual_threshold never touches variance
// terms, matching BlockThreshold's C_jj = G_jj on the diagonal). A node's
// own intercept/slope covariance (r,c same node, r!=c) is NOT protected --
// it's thresholded like any other entry, so it can end up zeroed here just
// like a cross-node entry. Unlike block_support, this can also produce a
// support pattern where only SOME entries of an off-diagonal node-pair
// block survive -- the whole point of thresholding entrywise rather than
// by block.
Eigen::MatrixXi entry_support(const Eigen::MatrixXd & C, int k, double zero_tol=1e-12)
{
	int q = 2*k;
	Eigen::MatrixXi S = Eigen::MatrixXi::Zero(q, q);
	for (int r = 0; r < q; ++r)
	{
		for (int c = 0; c < q; ++c)
		{
			S(r, c) = (r == c || std::abs(C(r, c)) > zero_tol) ? 1 : 0;
		}
	}
	return S;
}

// Project X onto the support subspace: zero every entry (r,c) not in S;
// leave in-support entries untouched. S is the q x q entrywise mask (see
// expand_block_support/entry_support above); this no longer needs to know
// about 2x2 block structure at all.
static Eigen::MatrixXd project_support(const Eigen::MatrixXd & X, const Eigen::MatrixXi & S)
{
	Eigen::MatrixXd out = X;
	for (int r = 0; r < X.rows(); ++r)
		for (int c = 0; c < X.cols(); ++c)
			if (!S(r, c)) out(r, c) = 0.0;
	return out;
}

// Project X (assumed symmetric) onto {C : C >= gamma*I} via eigenvalue
// clipping -- the standard Euclidean projection onto that shifted PSD
// cone: eigendecompose, floor every eigenvalue at gamma, reconstruct.
static Eigen::MatrixXd project_psd_floor(const Eigen::MatrixXd & X, double gamma)
{
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (X + X.transpose()));
	Eigen::VectorXd evals = es.eigenvalues().cwiseMax(gamma);
	return es.eigenvectors() * evals.asDiagonal() * es.eigenvectors().transpose();
}

// Dykstra (man/algos.tex, "Dykstra"): finds
//   C_hat = argmin_C ||G - C||_F^2  s.t.  C >= gamma*I,  C_kl = 0 for (k,l) not in S
// via Dykstra's alternating projection algorithm between the support
// subspace and the gamma-shifted PSD cone. Note the target is G (the
// full, un-thresholded whitened covariance from whiten_D_Z) -- S merely
// selects which entries survive; the actual values come from re-fitting
// G under that hard support constraint, not from block_threshold_D's
// already-shrunk C, avoiding double shrinkage.
//
// S is the q x q entrywise support mask (from block_support +
// expand_block_support, or from entry_support directly) -- this one code
// path serves both block-level and individual-level thresholding, since
// in block mode S just happens to always be constant across each 2x2
// block.
bool dykstra(const Eigen::MatrixXd & G, const Eigen::MatrixXi & S,
					Eigen::MatrixXd & C,
                        double gamma,
                        double tau=1e-8, int n_max=1000,
                        bool verbose=false)
{
	C = G;
	Eigen::MatrixXd P = Eigen::MatrixXd::Zero(G.rows(), G.cols());
	Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(G.rows(), G.cols());

	int iters_run = n_max;
	double final_change = std::numeric_limits<double>::quiet_NaN();
	for (int iter = 0; iter < n_max; ++iter)
	{
		Eigen::MatrixXd C_old = C;

		// Project onto the support subspace
		Eigen::MatrixXd C_S = project_support(C + P, S);
		P = C + P - C_S;

		// Project onto the PSD cone
		C = project_psd_floor(C_S + Q, gamma);
		Q = C_S + Q - C;

		final_change = (C - C_old).norm();
		if (final_change < tau) { iters_run = iter + 1; break; }
	}
	bool converged = iters_run < n_max;

	if (verbose)
	{
		// Hitting n_max without dropping below tau (iters_run == n_max) is
		// itself informative -- it means the reported C below is whatever
		// Dykstra had reached at the iteration cap, not a converged fixed
		// point, so downstream error could partly just be non-convergence
		// here rather than a problem with G/S themselves.
		Rcpp::Rcout << "  dykstra: ran " << iters_run << "/" << n_max << " iterations"
		            << "  " << (converged ? "converged" : "DID NOT CONVERGE (hit iteration cap)")
		            << ", final change=" << final_change << " (tau=" << tau << ")"
		            << "  ||C_hat - G||_F=" << (C - G).norm() << "\n";
	}
	return converged;
}

// Recover D from the final whitened/support-constrained C (man/algos.tex,
// "New DCENt 1": D_hat <- L^{-1} C_hat L^{-T}). Convention note: same
// L-orientation swap as whiten_D_Z -- with Eigen's *lower*-triangular L
// (Z^TZ = L L^T), the correct inverse transform is D = L^{-T} C L^{-1},
// not the literal L^{-1} C L^{-T}. Verified numerically (round-tripping
// a synthetic D through the forward whiten_D_Z transform and back):
// L^{-T} C L^{-1} recovers D to ~1e-15 relative error; the literal order
// is off by more than an order of magnitude.
Eigen::MatrixXd calc_D_from_C(const Eigen::MatrixXd & C, const Eigen::MatrixXd & L)
{
	// X = L^{-T} C, via an upper-triangular solve against L^T.
	Eigen::MatrixXd X = L.transpose().triangularView<Eigen::Upper>().solve(C);
	// D = X L^{-1} = (L^{-T} X^T)^T; C (hence X^T = C L^{-1}, using C
	// symmetric) makes this a second upper-triangular solve of the same form.
	Eigen::MatrixXd D = L.transpose().triangularView<Eigen::Upper>().solve(X.transpose()).transpose();
	return D;
}

// Re-calculate Omega (man/algos.tex, "New DCENt 1", "Re-calculate Omega
// and beta"). Unlike the closed-form estimate (estimate_omega_core),
// this uses the actual fitted random-effect covariance Z*D_hat*Z^T
// (D_hat now known, from Dykstra) rather than the H-projection residual
// -- so there's no rank-2-projection degrees-of-freedom correction,
// just a plain average of T diagonal entries per node.
//   omega_k = (1/T) * sum_{j in node k} (D0 - Z*D_hat*Z^T)_jj
//   omega = max(omega, epsilon)
Eigen::VectorXd recalc_omega(const Eigen::MatrixXd & D0, const Eigen::MatrixXd & Zt,
                             const Eigen::MatrixXd & D_hat, int k, int t,
							 bool verbose=false,
                             double epsilon=1e-4)
{
	Eigen::MatrixXd ZDZ = Zt.transpose() * D_hat * Zt;   // kt x kt
	Eigen::VectorXd diagResid = D0.diagonal() - ZDZ.diagonal();

	if(verbose)
	{
		Rcpp::Rcout << "diagResid(0): " << diagResid.segment(0,t) << std::endl;
	}

	Eigen::VectorXd omega(k);
	for (int j = 0; j < k; ++j)
		omega(j) = diagResid.segment(j*t, t).sum() / double(t);

	return omega.array().max(epsilon).matrix();
}

// Re-calculate beta (man/algos.tex, "New DCENt 1", "Re-calculate Omega
// and beta"): a direct per-subject GLS refit, V_i = Z_i D_hat Z_i^T +
// Omega_i (the tex writes Omega_i as "E_i" on this one line, but "New
// DCENt 1" uses Omega -- not E -- for the residual variance everywhere
// else, including the line directly above recomputing Omega_hat; read
// as Omega_i here). Unlike algo2v2.cpp's estimate_beta (which uses the
// Woodbury identity via Lambda_D/E for repeated calls inside an EM
// loop), this builds and Cholesky-inverts V_i directly per subject,
// since this runs once at the very end of the algorithm rather than
// inside an iterative loop.
void recalc_beta(const Eigen::MatrixXd & X, const Eigen::VectorXd & y,
                 const Eigen::MatrixXd & Zt, const Eigen::MatrixXd & D_hat,
                 const Eigen::VectorXd & omega,
                 const std::vector<int> & off, const std::vector<int> & m,
                 const std::vector<Eigen::VectorXi> & map_idxs_kt,
                 Eigen::VectorXd & beta, Eigen::VectorXd & r,
                 int n, int k, int t, int p)
{
	Eigen::MatrixXd XtVX = Eigen::MatrixXd::Zero(p, p);
	Eigen::VectorXd XtVy = Eigen::VectorXd::Zero(p);

	Eigen::MatrixXd Zti(2*k, k*t);
	Eigen::VectorXd omega_i(k*t);

	for (int i = 0; i < n; ++i)
	{
		int kt = m[i];
		if (kt == 0) continue;

		auto Zti_view = Zti.leftCols(kt);
		auto omega_i_view = omega_i.head(kt);
		Z_assemble_IP_loc_A1(Zt, map_idxs_kt[i], Zti_view);
		Et_assemble_IP_loc_A1(omega, map_idxs_kt[i], omega_i_view, t);

		Eigen::MatrixXd Vi = Zti_view.transpose() * D_hat * Zti_view;   // kt x kt
		Vi.diagonal() += omega_i_view;

		auto Xi = X.block(off[i], 0, kt, p);
		auto yi = y.segment(off[i], kt);

		Eigen::LLT<Eigen::MatrixXd> llt(Vi);
		if (llt.info() != Eigen::Success) continue;   // skip subjects with a degenerate V_i

		Eigen::MatrixXd ViInvXi = llt.solve(Xi);
		Eigen::VectorXd ViInvyi = llt.solve(yi);

		XtVX.noalias() += Xi.transpose() * ViInvXi;
		XtVy.noalias() += Xi.transpose() * ViInvyi;
	}

	beta = XtVX.ldlt().solve(XtVy);
	r = y - X * beta;
}

//' @param dykstra_n_max Integer. Maximum number of alternating-projection iterations Dykstra's
//'   algorithm (man/algos.tex, "Dykstra") runs before giving up, per call. Default 10000. When
//'   \code{verbose=TRUE} and this cap is hit, a "DID NOT CONVERGE" line is printed along with how
//'   far the last step still moved -- the returned D/Sigma in that case come from a partially
//'   converged iterate, not Dykstra's actual fixed point.
//' @export
// [[Rcpp::export]]
Rcpp::List estimate_all(const Eigen::MatrixXd & X,
				const Eigen::VectorXd & y,
				const Eigen::MatrixXd & masterZ,
				const Eigen::MatrixXi & MAP,
				int n, int k, int t,
				bool verbose=false,
				double gamma=1e-4,
				bool use_individual_threshold=true,
				int dykstra_n_max=10000)
{
	// Without this, Eigen's own internal multi-threaded matrix products/
	// decompositions (calc_H_L, estimate_omega_core, whiten_D_Z, ... --
	// all called with matrices up to kt x kt) can pick a different thread
	// count/reduction order from one call to the next, and floating-point
	// summation isn't associative -- e.g. two back-to-back calls on
	// IDENTICAL inputs were observed producing different results (see
	// algo2v2.cpp's estimate_DEbeta, which pins this for the same reason).
	// In a regime already this numerically delicate (see block_threshold_D/
	// dykstra's comments), that non-determinism can be the difference
	// between the delta-grid search landing on a benign near-diagonal D or
	// one that leaves Sigma badly non-PSD -- i.e. it was previously
	// possible to get a "huge error" on one run and a fine one on the next
	// re-run of the exact same case.
	Eigen::setNbThreads(1);

	Eigen::MatrixXd Zt = masterZ.transpose();

	// Prepare mask
	std::vector<Eigen::VectorXi> map_idxs_kt(n);
	std::vector<std::vector<int>> map_idxs_2k(n);
    for(int i = 0; i < n; ++i) {
        // 1. Standard Residual Covariance Mapping (size kt)
        map_idxs_kt[i] = Eigen::VectorXi::Zero(k*t);
        for(int j = 0; j < k*t; ++j) {
            if(MAP(i, j) == 1) {
                map_idxs_kt[i](j) = 1;
            }
        }

        // 2. Random Effects Covariance Mapping (size 2k)
        for(int c = 0; c < 2*k; ++c) {
            int node = c / 2;
            bool has_data = false;
            for(int time_idx = 0; time_idx < t; ++time_idx) {
                if(MAP(i, node * t + time_idx) != 0) {
                    has_data = true; break;
                }
            }
            if(has_data) map_idxs_2k[i].push_back(c);
        }
    }

	if (verbose)
	{
		Rcpp::Rcout << "estimate_all: n=" << n << "  k=" << k << "  t=" << t
		            << "  p=" << X.cols() << "  q=2k=" << 2*k
		            << "  use_individual_threshold=" << use_individual_threshold
		            << "  gamma=" << gamma << "\n";
	}

	// Calculate preliminaries (man/algos.tex): H and L, computed once
	// from the global master design and reused below by estimate_omega
	// and block_threshold_D/whiten_D_Z, rather than each recomputing it.
	Eigen::MatrixXd H, L;
	calc_H_L(Zt, t, H, L);

	// initial beta estimate
	Eigen::VectorXd beta = (X.transpose() * X).llt().solve(X.transpose() * y);
	Eigen::VectorXd r0 = y - X * beta;

	int p = X.cols();

	std::vector<int> off(n), m(n);
	{
		int cnt = 0;
		for (int i = 0; i < n; ++i) { m[i] = map_idxs_kt[i].sum(); off[i] = cnt; cnt += m[i]; }
	}

	if (verbose)
	{
		Rcpp::Rcout << "  initial beta: ||beta||=" << beta.norm()
		            << "  ||r0||=" << r0.norm()
		            << "  r0 range=[" << r0.minCoeff() << ", " << r0.maxCoeff() << "]\n";
	}

	Eigen::VectorXd omega;
	Eigen::MatrixXd D0;
	estimate_omega(r0,Zt,off,m,map_idxs_kt,H,omega,D0,n,k,t,p);

	if (verbose)
	{
		// omega sitting at (or very near) its epsilon floor for many/most
		// nodes, or D0 being wildly larger/smaller than omega, both point
		// upstream -- at the data itself (a) or at estimate_omega_core's
		// closed-form estimator (b/c) -- before block_threshold_D/Dykstra
		// have touched anything.
		int n_at_floor = (omega.array() <= 1e-4 * 1.0001).count();
		Rcpp::Rcout << "  omega: min=" << omega.minCoeff() << "  max=" << omega.maxCoeff()
		            << "  mean=" << omega.mean() << "  #at epsilon floor=" << n_at_floor << "/" << k << "\n";
		report_matrix("D0", D0);
	}

	Eigen::MatrixXd G, Delta;
	whiten_D_Z(Zt,L,omega,D0,G,Delta,k,t);

	if (verbose)
	{
		report_matrix("G", G);
		report_matrix("Delta", Delta);
		// whiten_D_Z's comment claims Delta = diag(omega_1,omega_1,...,
		// omega_K,omega_K) algebraically -- check that directly rather than
		// trusting it. A large deviation here (beyond floating-point noise)
		// would point at the L-orientation/sandwich-order convention
		// breaking down at this K, i.e. an implementation bug (b), not (a)
		// or (c).
		Eigen::VectorXd Delta_expected(2*k);
		for (int j = 0; j < k; ++j) { Delta_expected(2*j) = omega(j); Delta_expected(2*j+1) = omega(j); }
		double delta_dev = (Delta - Eigen::MatrixXd(Delta_expected.asDiagonal())).norm();
		Rcpp::Rcout << "  Delta deviation from diag(omega broadcast)=" << delta_dev
		            << "  (relative to ||Delta||_F=" << Delta.norm() << ")\n";
	}

	Eigen::MatrixXd C = Eigen::MatrixXd::Zero(2*k, 2*k);
	block_threshold_D(r0,Zt,H,L,off,m,map_idxs_kt,
	                  G,      // full-data G, from whiten_D_Z
	                  Delta,  // full-data Delta, from whiten_D_Z (fixed throughout CV)
	                  C,      // output variable
	                  n,k,t,p,
	                  use_individual_threshold,
	                  5, 1234, false,
	                  verbose);

	// C only determines which entries/blocks survive (S); the actual
	// values come from re-fitting the un-thresholded G under that hard
	// support constraint via Dykstra, avoiding double shrinkage.
	Eigen::MatrixXi S = use_individual_threshold
	                   ? entry_support(C, k)
	                   : expand_block_support(block_support(C, k), k);

	if (verbose)
	{
		report_matrix("C (thresholded G)", C);
		int q = 2*k;
		int off_diag_total = q*q - q;
		int off_diag_survive = S.sum() - q;   // S's diagonal is always 1
		Rcpp::Rcout << "  support S: " << off_diag_survive << "/" << off_diag_total
		            << " off-diagonal entries survive ("
		            << (100.0 * off_diag_survive / std::max(1, off_diag_total)) << "%)\n";
	}

	Eigen::MatrixXd C_hat;
	bool converged = dykstra(G, S, C_hat, gamma, 1e-8, dykstra_n_max, verbose);
	// Dykstra's PSD-floor step is a global spectral operation, so alternating
	// it against the support projection leaves small (sometimes ~1e-15) noise
	// in cells S marked non-support even at convergence -- and never exactly
	// converges within a finite iteration cap. Re-zero those cells once more
	// so the returned D is genuinely sparse (Z^TZ, and hence L, is block-
	// diagonal per node, so this final support projection survives the
	// L^-T C_hat L^-1 sandwich below without smearing zeros elsewhere).
	C_hat = project_support(C_hat, S);
	Eigen::MatrixXd D = calc_D_from_C(C_hat, L);

	if (verbose)
	{
		report_matrix("C_hat (post-Dykstra)", C_hat);
		report_matrix("D (= L^-T C_hat L^-1)", D);
	}

	// Re-calculate Omega and beta, now that D_hat is known.
	Eigen::VectorXd omega_final = recalc_omega(D0, Zt, D, k, t, verbose);
	if(verbose)
	{
		Rcpp::Rcout << "C_hat" << C_hat.topLeftCorner(std::min<Eigen::Index>(4, C_hat.rows()), std::min<Eigen::Index>(4, C_hat.cols())) << std::endl;
		Rcpp::Rcout << "final omega: min=" << omega_final.minCoeff() << "  max=" << omega_final.maxCoeff()
		            << "  mean=" << omega_final.mean() << "\n" << omega_final << "\n";
	}
	Eigen::VectorXd beta_final, r_final;
	recalc_beta(X, y, Zt, D, omega_final, off, m, map_idxs_kt, beta_final, r_final, n, k, t, p);
	// Broadcast omega_final (length k) out to Et (length k*t, one entry per
	// node/timepoint slot). Et_assemble_IP_loc_A1 only writes Et_out(idx++)
	// for entries where map_idxs(s) is truthy, so the "mask" here needs to
	// be a length-k*t all-ones vector (every slot present) -- Constant's
	// arguments are (size, value); this was previously backwards
	// (Constant(1, k*t): a length-1 vector holding the value k*t), which
	// made map_idxs.size()==1 so the assembly loop ran exactly once and
	// left Et(1..k*t-1) uninitialized. Since that uninitialized tail then
	// went straight into Sigma's diagonal (V.diagonal() += Et below), this
	// silently corrupted almost the entire returned Sigma with garbage
	// stack/heap values -- differently on every call, since the contents
	// of freshly allocated, never-written memory aren't stable run to run.
	Eigen::VectorXd Et(k*t);
	Et_assemble_IP_loc_A1(omega_final, Eigen::VectorXi::Constant(k*t,1), Et, t);
	Eigen::MatrixXd V = Zt.transpose() * D * Zt;
	V.diagonal() += Et;

	Eigen::MatrixXd E_out = Eigen::MatrixXd::Zero(k,k);
	E_out.diagonal() = omega_final;
	if(verbose)
	{
		Rcpp::Rcout << "  final beta: ||beta_final||=" << beta_final.norm()
		            << "  ||beta_final - beta_init||=" << (beta_final - beta).norm()
		            << "  ||r_final||=" << r_final.norm() << "\n";
		Rcpp::Rcout << "final E_out: " << E_out.topLeftCorner(std::min<Eigen::Index>(4, E_out.rows()), std::min<Eigen::Index>(4, E_out.cols())) << "\n";
		report_matrix("Sigma (final V)", V);
	}

	return(Rcpp::List::create(Rcpp::Named("Sigma")=V,
		Rcpp::Named("E") = E_out,
		Rcpp::Named("D") = D,
		Rcpp::Named("beta") = beta_final,
		Rcpp::Named("MAP")= MAP,
		Rcpp::Named("converged")=converged));
}
