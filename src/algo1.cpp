#define STRICT_R_HEADERS
#define EIGEN_PERMANENTLY_DISABLE_STUPID_WARNINGS
#include "utils.h"
#include <numeric>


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
// symmetric to begin with. 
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

// Calculate preliminaries (man/algos.tex, "DCENt 1", "Calculate
// preliminaries"): standardize the time columns of the master design in
// place, so that every node's 2 x T block is [1; (t - tbar)/s] with
// s = sqrt((1/T) sum_t (t - tbar)^2) (the population SD of the timepoints).
// After this, Z^T Z = T * I_q exactly for the complete (all-timepoints)
// design, which is what lets the D-space transform below be a plain 1/T^2
// rescaling.
//
// Consequence for callers: anything estimated in random-effect space is on
// this standardized time scale. Returns s, and tbar through tbar_out, so
// callers can convert back (see unstandardize_D). Every node uses the
// identical timepoints, so s and tbar are the same for all nodes (node 0's
// are returned).
double standardize_time(Eigen::MatrixXd & Zt, int k, int t, double * tbar_out = nullptr)
{
	double s_out = 0.0;
	for (int j = 0; j < k; ++j)
	{
		auto times = Zt.block(2*j + 1, j*t, 1, t);
		double tbar = times.mean();
		double s = std::sqrt((times.array() - tbar).square().sum() / double(t));
		if (s <= 0.0) Rcpp::stop("standardize_time: timepoints have zero variance.");
		times = ((times.array() - tbar) / s).matrix();
		if (j == 0) { s_out = s; if (tbar_out) *tbar_out = tbar; }
	}
	return s_out;
}

// Converts a random-effect covariance from the standardized time scale back
// to the master design's own. Node j's standardized design row is
// [1, (t - tbar)/s] = [1, t] M^{-1} with M = [1 tbar; 0 s], so b_std = M b
// and D = A D_std A^T with A = blockdiag(M^{-1}), M^{-1} = [1 -tbar/s; 0 1/s].
// Z D Z^T is unchanged. With tbar = 0 (time already centered, as
// build_map_and_masterZ does) this only rescales slope entries, so the
// support is unchanged; with tbar != 0 a node's intercept entries pick up its
// slope entries, so zeros in D_std can become nonzero.
Eigen::MatrixXd unstandardize_D(const Eigen::MatrixXd & D_std, double s, double tbar, int k)
{
	Eigen::MatrixXd A = Eigen::MatrixXd::Zero(2*k, 2*k);
	for (int j = 0; j < k; ++j)
	{
		A(2*j, 2*j) = 1.0;
		A(2*j, 2*j+1) = -tbar / s;
		A(2*j+1, 2*j+1) = 1.0 / s;
	}
	return A * D_std * A.transpose();
}

// calc_H, pairwise_sums and omega_from_sums live in utils.cpp: algo2.cpp
// reuses them for its method-of-moments start (a2_initial_estimates).

// Full-data omega/D0: pairwise_sums over every subject, then
// omega_from_sums. SumRR/Ncount are handed back so adapt_threshold_D can
// reuse them for its CV folds instead of accumulating them again.
//
// divides V_jl by |N_jl| alone,
// so omega_from_sums is called with p = 0 (no p/KT correction; algo2.cpp
// keeps it).
void estimate_omega(const Eigen::VectorXd & r0,
					const std::vector<int> & off, const std::vector<int> & m,
					const std::vector<Eigen::VectorXi> & map_idxs_kt,
					const Eigen::MatrixXd & H,
					Eigen::VectorXd & omega,
					Eigen::MatrixXd & D0,
					Eigen::MatrixXd & SumRR,
					Eigen::MatrixXd & Ncount,
					int n, int k, int t,
					double epsilon=1e-4)
{
	std::vector<char> include(n, 1);
	pairwise_sums(r0,off,m,map_idxs_kt,include,SumRR,Ncount,n,k*t);
	omega_from_sums(SumRR,Ncount,H,omega,D0,k,t,0,epsilon);
}

// Transform V0 into D-space: a single closed-form transform of the already-computed
// D0/omega using the global (complete, all-timepoints, time-standardized)
// master Z. 
//
//   Omega_full = broadcast(omega) to length k*t (node j's value repeated
//                across its t slots)
//   D0~_jl = |N_jl|/(|N_jl|-1) * D0_jl        (0 where |N_jl| <= 1), i.e.
//            sum_i r_ij r_il / (|N_jl| - 1)
//   M     = D0~ - diag(Omega_full)            (kt x kt)
//   G     = (1/T^2) Z^T M Z                    (q x q; estimates D)
//   Delta = (1/T^2) Z^T diag(Omega_full) Z     (q x q; algebraically
//     = (1/T) diag(omega_1,omega_1,...,omega_K,omega_K) -- computed via the
//     literal sandwich here rather than that shortcut, to stay faithful to
//     the pseudocode)
//
// Both sandwiches are evaluated node block by node block rather than as
// dense q x kt products: Zt is block-diagonal per node (row pair 2j,2j+1 is
// nonzero only on node j's t columns), so Zt*D0*Zt^T only ever needs node
// j's 2 x t block Z_j against t-wide strips of D0 -- O(k^2 t^2) instead of
// O(k^3 t^2), with no kt x kt temporaries -- and Delta is block-diagonal,
// Delta_jj = omega_j * Z_j Z_j^T / T^2. G is formed as
// (1/T^2) Z^T D0~ Z - Delta, the same thing as the M sandwich above.
// Ncount is pairwise_sums's count matrix (lower triangle only) for the same
// subjects as D0.
void calc_G_Delta(const Eigen::MatrixXd & Zt,
				  const Eigen::VectorXd & omega,
				  const Eigen::MatrixXd & D0,
				  const Eigen::MatrixXd & Ncount,
				  Eigen::MatrixXd & G,
				  Eigen::MatrixXd & Delta,
				  int k, int t)
{
	const int q = 2*k;
	const int kt = k*t;
	const double T2 = double(t) * double(t);

	// D0~ = |N|/(|N|-1) * D0, elementwise
	Eigen::MatrixXd D0s = Eigen::MatrixXd::Zero(kt, kt);
	for (int c1 = 0; c1 < kt; ++c1)
		for (int c2 = 0; c2 <= c1; ++c2)
		{
			double nc = Ncount(c1, c2);
			if (nc > 1.0) D0s(c1, c2) = D0s(c2, c1) = D0(c1, c2) * nc / (nc - 1.0);
		}

	// W = Zt * D0~ (q x kt), two rows per node
	Eigen::MatrixXd W(q, kt);
	for (int j = 0; j < k; ++j)
		W.middleRows(2*j, 2).noalias() = Zt.block(2*j, j*t, 2, t) * D0s.middleRows(j*t, t);

	// G = W * Zt^T (q x q), two columns per node
	G.resize(q, q);
	for (int l = 0; l < k; ++l)
		G.middleCols(2*l, 2).noalias() = W.middleCols(l*t, t) * Zt.block(2*l, l*t, 2, t).transpose();
	G /= T2;

	Delta = Eigen::MatrixXd::Zero(q, q);
	for (int j = 0; j < k; ++j)
	{
		auto Zj = Zt.block(2*j, j*t, 2, t);
		Delta.block(2*j, 2*j, 2, 2) = omega(j) * (Zj * Zj.transpose()) / T2;
	}

	G -= Delta;
}

// Threshold scale (man/algos.tex, "Subroutine C: ThresholdScale"): the
// spread across subjects of each subject's contribution xi_i to G. Called
// Omega in the tex; unrelated to omega, the residual variance above (e in
// the tex, "Subroutine A: CalculateVEG").
//
//   N_st     = # subjects with visits at both s and t   (T x T)
//   W_st     = 1/(N_st - 2/T)
//   r_i^F    = subject i's residuals, length kt, 0 at missed visits
//   xi_i,jl  = (1/T^2) C^T (r_ij^F r_il^F^T o W_i) C    (2x2 block of the q x q xi_i)
//   Omega_rc = sum_i (xi_i,rc - xibar_rc)^2
//
// Only the subjects flagged in `include` enter the sums, and Ncount must be
// those same subjects' pairwise counts. W carries a 1/N_st, so each xi_i is
// about (1/N) times subject i's own contribution and Omega is on the scale
// of G's squared standard error for that set of subjects -- which is why
// adapt_threshold_D recomputes it on each CV train fold.
//
// Missingness is per visit (estimate_all checks this), so every node pair's
// T x T block of Ncount holds the same counts and node 0's block is N.
// W_i = 1{s,t in O_i} W, but r_i^F is already 0 at missed visits, so the
// indicator is implied and one W serves every subject. Writing
// P_i = [diag(r_i1^F) C_1, ..., diag(r_iK^F) C_K] (T x q), with C_j node j's
// standardized T x 2 design, gives xi_i = P_i^T W P_i / T^2 -- no kt x kt
// matrix per subject.
//
// Two passes over the subjects (mean, then squared deviations) rather than
// sum(xi^2) - n*xibar^2, to avoid cancellation. Each pass keeps per-thread
// sums added in thread order, as in recalc_beta, so the result is
// reproducible for a given thread count.
//
// off[i] is the index in r0 where subject i's residuals begin.
Eigen::MatrixXd calc_threshold_scale(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                                     const Eigen::MatrixXd & Ncount,
                                     const std::vector<int> & off,
                                     const std::vector<Eigen::VectorXi> & map_idxs_kt,
                                     const std::vector<char> & include,
                                     int n, int k, int t)
{
	const int q = 2*k;
	const double T2 = double(t) * double(t);
	int n_in = 0;
	for (int i = 0; i < n; ++i) if (include[i]) ++n_in;

	// Ncount fills only its lower triangle
	Eigen::MatrixXd W = Eigen::MatrixXd::Zero(t, t);
	for (int s = 0; s < t; ++s)
		for (int u = 0; u <= s; ++u)
		{
			double denom = Ncount(s, u) - 2.0 / double(t);
			if (Ncount(s, u) > 0.0 && denom > 0.0) W(s, u) = W(u, s) = 1.0 / denom;
		}

	auto calc_xi = [&](int i, Eigen::MatrixXd & P, Eigen::MatrixXd & xi) {
		P.setZero(t, q);
		const Eigen::VectorXi & mask = map_idxs_kt[i];
		int a = 0;
		for (int s = 0; s < k*t; ++s)
		{
			if (!mask(s)) continue;
			const int j = s / t;
			P.block(s % t, 2*j, 1, 2) = r0(off[i] + a) * Zt.block(2*j, s, 2, 1).transpose();
			++a;
		}
		xi.noalias() = P.transpose() * (W * P);
		xi /= T2;
	};

	const int n_thr = omp_threads();
	std::vector<Eigen::MatrixXd> acc(n_thr, Eigen::MatrixXd::Zero(q, q));

	#pragma omp parallel
	{
		Eigen::MatrixXd P, xi;
		Eigen::MatrixXd & S = acc[omp_thread()];
		#pragma omp for schedule(static)
		for (int i = 0; i < n; ++i) { if (!include[i]) continue; calc_xi(i, P, xi); S += xi; }
	}
	Eigen::MatrixXd xibar = Eigen::MatrixXd::Zero(q, q);
	for (int th = 0; th < n_thr; ++th) { xibar += acc[th]; acc[th].setZero(); }
	if (n_in > 0) xibar /= double(n_in);

	#pragma omp parallel
	{
		Eigen::MatrixXd P, xi;
		Eigen::MatrixXd & S = acc[omp_thread()];
		#pragma omp for schedule(static)
		for (int i = 0; i < n; ++i) { if (!include[i]) continue; calc_xi(i, P, xi); S += (xi - xibar).cwiseAbs2(); }
	}
	Eigen::MatrixXd Omega = Eigen::MatrixXd::Zero(q, q);
	for (int th = 0; th < n_thr; ++th) Omega += acc[th];
	return Omega;
}

// R entry point for calc_threshold_scale (called by the R function of the same
// name in R/estimate.R). Rcpp cannot convert an R vector to std::vector<char>,
// so include comes in as ints and is converted here.
// [[Rcpp::export]]
Eigen::MatrixXd calc_threshold_scale_cpp(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                                         const Eigen::MatrixXd & Ncount,
                                         const std::vector<int> & off,
                                         const std::vector<Eigen::VectorXi> & map_idxs_kt,
                                         const std::vector<int> & include,
                                         int n, int k, int t)
{
	std::vector<char> inc(include.begin(), include.end());
	return calc_threshold_scale(r0, Zt, Ncount, off, map_idxs_kt, inc, n, k, t);
}

// Soft-thresholding:
// entrywise soft-thresholding of G. Only the literal diagonal (the variance
// terms, Psi_jj = 0) passes through
//
//   Omega  = calc_threshold_scale (q x q, passed in)
//   Psi_rc = delta * sqrt(Omega_rc)                  for r != c
//   C_rc   = sign(G_rc) * max(|G_rc| - Psi_rc, 0)    for r != c
//   C_rr   = G_rr
//
// During cross-validation G and Omega are both the train fold's (see
// adapt_threshold_D).
void adapt_threshold(const Eigen::MatrixXd & G,
                     const Eigen::MatrixXd & Omega,
                     double delta,
                     Eigen::MatrixXd & C)
{
	C = G;
	const int q = G.rows();
	for (int r = 0; r < q; ++r)
	{
		for (int c = 0; c < q; ++c)
		{
			if (r == c) continue;   // literal diagonal only: pass through
			double psi_rc = delta * std::sqrt(Omega(r,c));
			double g = G(r,c);
			double shrink = std::max(std::abs(g) - psi_rc, 0.0);
			C(r,c) = (g >= 0.0 ? 1.0 : -1.0) * shrink;
		}
	}
}

// Threshold D with cross-validated delta
// Mirrors a2_threshold_D's CV structure: per fold, G is
// recomputed on the train and test subjects (via omega_from_sums +
// calc_G_Delta) and Omega (Psi's scale) on the train subjects, so each
// candidate is a function of the train fold alone and delta is calibrated
// against a scale matching the train fold's size, as in Cai & Liu (2011).
// The full-data Omega is used only for the grid bounds and the final fit.
//
// SumRR_full/Ncount_full are the full-data pairwise sums estimate_omega
// already accumulated. Per fold only the TEST subjects' sums are accumulated
// (one pass over all subjects in total, across the folds); the train sums
// are the full-data sums minus those. That is the same quantity as summing
// the train subjects directly, up to floating-point rounding.
//
// delta_fixed >= 0 skips the CV and thresholds at delta_fixed on the Cai &
// Liu scale, i.e. Psi_rc = delta_fixed * sqrt(log q) * sqrt(Omega_rc).
// Omega is already G's squared standard error (it carries the 1/N), so only
// the sqrt(log q) is added here; the CV's own grid absorbs it. delta_used,
// if given, receives the delta actually applied, on Psi's (internal) scale.
void adapt_threshold_D(const Eigen::VectorXd & r0, const Eigen::MatrixXd & Zt,
                       const Eigen::MatrixXd & H,
                       const std::vector<int> & off, const std::vector<int> & m,
                       const std::vector<Eigen::VectorXi> & map_idxs_kt,
                       const Eigen::MatrixXd & SumRR_full,   // full-data pairwise sums, from estimate_omega
                       const Eigen::MatrixXd & Ncount_full,  // full-data pairwise counts, from estimate_omega
                       const Eigen::MatrixXd & G,      // full-data G, from calc_G_Delta
                       Eigen::MatrixXd & C,
                       int n, int k, int t,
                       int nParam=100,
                       int n_fold=5, int seed=1234, bool timings=false,
                       bool verbose=false,
                       double delta_fixed=-1.0, double * delta_used=nullptr)
{
	auto rng = std::default_random_engine(seed);
	const int q = 2*k;

	// A sum of squares, so never negative: unlike the old Gamma-based scale,
	// Psi's square root can't go NaN.
	const std::vector<char> include_all(n, 1);
	const Eigen::MatrixXd Omega = calc_threshold_scale(r0, Zt, Ncount_full, off, map_idxs_kt, include_all, n, k, t);
	if (verbose) report_matrix("Omega (threshold scale)", Omega);

	if (delta_fixed >= 0.0) {
		const double delta = delta_fixed * std::sqrt(std::log(double(q)));
		if (verbose) Rcpp::Rcout << "  adapt_threshold_D: delta given (" << delta_fixed
		                         << " * sqrt(log q) = " << delta << ") -- skipping CV\n";
		adapt_threshold(G, Omega, delta, C);
		if (delta_used) *delta_used = delta;
		return;
	}

	// Grid bounds for delta, as in a2_thresholdRange for algo 2: the ratios
	// |G_rc| / sqrt(Omega_rc) over off-diagonal entries with G_rc != 0.
	// upper (the largest) zeroes every off-diagonal entry; lower (the
	// smallest) is the first delta that zeroes any
	double upper = 0.0;
	double lower = std::numeric_limits<double>::max();
	for (int r = 0; r < q; ++r) {
		for (int c = 0; c < r; ++c) {
			double scale = std::sqrt(Omega(r,c));
			if (scale <= 0.0 || G(r,c) == 0.0) continue;
			double ratio = std::abs(G(r,c)) / scale;
			upper = std::max(upper, ratio);
			lower = std::min(lower, ratio);
		}
	}
	if (lower == std::numeric_limits<double>::max()) lower = 0.0;
	if (upper <= 0.0) {
		if (verbose) Rcpp::Rcout << "  adapt_threshold_D: delta upper bound is 0 (G already all-zero off-diagonal) -- skipping thresholding, C = G\n";
		C = G; return;
	}

	int actual_folds = std::min(n_fold, n);
	if (actual_folds < 2) {
		if (verbose) Rcpp::Rcout << "  adapt_threshold_D: only " << n << " subject(s) -- too few for CV, applying delta=1 directly\n";
		adapt_threshold(G, Omega, 1.0, C);
		if (delta_used) *delta_used = 1.0;
		return;
	}

	std::vector<double> params(nParam);
	double jump = (upper - lower) / double(nParam);
	double ctr = lower;
	std::generate(params.begin(), params.end(), [&ctr,&jump]{ return ctr += jump; });

	std::vector<int> part(n);
	std::iota(part.begin(), part.end(), 0);
	std::shuffle(part.begin(), part.end(), rng);
	for (int i = 0; i < (int)part.size(); ++i) part[i] = part[i] % actual_folds;

	Eigen::MatrixXd error = Eigen::MatrixXd::Zero(actual_folds, nParam);

	// This fold's pairwise sums/counts: the test subjects' first, then
	// overwritten in place with the train subjects' (full - test).
	Eigen::MatrixXd SumRR_fold, Ncount_fold;

	for (int i = 0; i < actual_folds; ++i)
	{
		std::vector<char> include_train(n), include_test(n);
		for (int s = 0; s < n; ++s) {
			include_test[s]  = (part[s] == i);
			include_train[s] = !include_test[s];
		}

		Eigen::VectorXd omega_train, omega_test;
		Eigen::MatrixXd D0_train, D0_test;

		Eigen::MatrixXd G_train, Delta_train_unused, G_test, Delta_test_unused;

		// p = 0: see estimate_omega
		pairwise_sums(r0,off,m,map_idxs_kt,include_test,SumRR_fold,Ncount_fold,n,k*t);
		omega_from_sums(SumRR_fold,Ncount_fold,H,omega_test,D0_test,k,t,0);
		calc_G_Delta(Zt, omega_test, D0_test, Ncount_fold, G_test, Delta_test_unused, k, t);

		SumRR_fold  = SumRR_full  - SumRR_fold;
		Ncount_fold = Ncount_full - Ncount_fold;
		omega_from_sums(SumRR_fold,Ncount_fold,H,omega_train,D0_train,k,t,0);
		calc_G_Delta(Zt, omega_train, D0_train, Ncount_fold, G_train, Delta_train_unused, k, t);

		// Ncount_fold now holds the train subjects' counts
		const Eigen::MatrixXd Omega_train = calc_threshold_scale(r0, Zt, Ncount_fold, off, map_idxs_kt,
		                                                         include_train, n, k, t);

		#pragma omp parallel for
		for (int jp = 0; jp < nParam; ++jp)
		{
			Eigen::MatrixXd C_train;
			adapt_threshold(G_train, Omega_train, params[jp], C_train);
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

	// delta minimizing the mean CV error. 
	Eigen::Index minIndex;
	double min_cv_error = error.colwise().mean().minCoeff(&minIndex);
	adapt_threshold(G, Omega, params[minIndex], C);
	if (delta_used) *delta_used = params[minIndex];

	if (verbose)
	{
		// delta at either end of the grid is a red flag: delta~0 means CV
		// preferred essentially no thresholding at all (support S will be
		// ~fully dense), delta~upper means it preferred zeroing out nearly
		// every off-diagonal entry (S will be ~diagonal-only) -- either
		// extreme is worth knowing about before looking further downstream
		// at Dykstra/D.
		Rcpp::Rcout << "  adapt_threshold_D: delta grid=[" << lower << ", " << upper << "]  chosen delta=" << params[minIndex]
		            << " (index " << minIndex << "/" << nParam << ")"
		            << "  min mean CV error (over " << actual_folds << " folds)=" << min_cv_error << "\n";
	}
}

// Support pattern S from adapt_threshold_D's soft-thresholded C: S(r,c)=1 iff C_rc is
// nonzero, EXCEPT the literal diagonal (r==c), which is always 1.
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

// project_support / project_psd_floor / dykstra (man/algos.tex, "Dykstra")
// live in utils.cpp -- shared with algo2.cpp's estimate_DEbeta.

// Re-calculate Omega. Unlike the closed-form estimate (omega_from_sums),
// this uses the actual fitted random-effect covariance Z*D_hat*Z^T
// (D_hat now known, from Dykstra) rather than the H-projection residual
// -- so there's no rank-2-projection degrees-of-freedom correction,
// just a plain average of T diagonal entries per node.
//   omega_k = (1/T) * sum_{j in node k} (D0 - Z*D_hat*Z^T)_jj
//   omega = max(omega, epsilon)
// Only the diagonal of Z*D_hat*Z^T is needed, and for node j's slots that
// only involves D_hat's own 2x2 (j,j) block, so it is computed directly
// rather than by forming the kt x kt product.
Eigen::VectorXd recalc_omega(const Eigen::MatrixXd & D0, const Eigen::MatrixXd & Zt,
                             const Eigen::MatrixXd & D_hat, int k, int t,
							 bool verbose=false,
                             double epsilon=1e-4)
{
	Eigen::VectorXd diagResid = D0.diagonal();
	for (int j = 0; j < k; ++j)
	{
		auto Zjt = Zt.block(2*j, j*t, 2, t).transpose();   // t x 2
		diagResid.segment(j*t, t) -= (Zjt * D_hat.block(2*j, 2*j, 2, 2)).cwiseProduct(Zjt).rowwise().sum();
	}

	if(verbose)
	{
		Rcpp::Rcout << "diagResid(0): " << diagResid.segment(0,t) << std::endl;
	}

	Eigen::VectorXd omega(k);
	for (int j = 0; j < k; ++j)
		omega(j) = diagResid.segment(j*t, t).sum() / double(t);

	return omega.array().max(epsilon).matrix();
}

// Re-calculate beta: a direct per-subject GLS refit, V_i = Z_i D_hat Z_i^T +
// Omega_i. Unlike algo2.cpp's estimate_beta (which uses the
// Woodbury identity via Lambda_D/E for repeated calls inside an EM
// loop), this builds and Cholesky-inverts V_i directly per subject,
// since this runs once at the very end of the algorithm rather than
// inside an iterative loop.
//
// V is the full kt x kt master covariance Z D_hat Z^T + Omega (already
// needed as the returned Sigma), so V_i is just V restricted to subject i's
// observed slots -- gathered rather than rebuilt from Z_i. Subjects are
// grouped by missingness pattern so that each distinct V_i is gathered and
// factored once and shared by every subject with that pattern.
//
// The patterns are split across OpenMP threads. Each thread keeps its own
// partial sums and the partials are added in thread order, so the result is
// reproducible for a given thread count (it can differ in the last bits
// between thread counts).
void recalc_beta(const FixedDesign & Xd, const Eigen::VectorXd & y,
                 const Eigen::MatrixXd & V,
                 const std::vector<int> & off, const std::vector<int> & m,
                 const std::vector<Eigen::VectorXi> & map_idxs_kt,
                 Eigen::VectorXd & beta, Eigen::VectorXd & r,
                 int n, int p)
{
	const SubjectPatterns patterns = group_patterns(map_idxs_kt, m);
	const int n_pat = patterns.size();
	const int n_thr = omp_threads();
	std::vector<Eigen::MatrixXd> XtVX_thr(n_thr, Eigen::MatrixXd::Zero(p, p));
	std::vector<Eigen::VectorXd> XtVy_thr(n_thr, Eigen::VectorXd::Zero(p));

	#pragma omp parallel
	{
		Eigen::MatrixXd Vi, ViInv, Xi_dense, ViInvXi;
		Eigen::VectorXd ViInvyi;
		std::vector<int> active;
		Eigen::MatrixXd & XtVX = XtVX_thr[omp_thread()];
		Eigen::VectorXd & XtVy = XtVy_thr[omp_thread()];

		#pragma omp for schedule(static)
		for (int pt = 0; pt < n_pat; ++pt)
		{
			const Eigen::VectorXi & mask = map_idxs_kt[patterns.rep[pt]];
			active.clear();
			for (Eigen::Index s = 0; s < mask.size(); ++s) if (mask(s)) active.push_back(s);
			const int kt = active.size();
			const std::vector<int> & subjects = patterns.subjects[pt];

			Vi.resize(kt, kt);
			for (int b = 0; b < kt; ++b)
				for (int a = 0; a < kt; ++a)
					Vi(a, b) = V(active[a], active[b]);

			Eigen::LLT<Eigen::MatrixXd> llt(Vi);
			if (llt.info() != Eigen::Success) continue;   // skip subjects with a degenerate V_i

			// X_i is sparse. Either solve against a dense copy of each X_i
			// (kt^2 p per subject), or form V_i^{-1} once for the pattern
			// (kt^3) and multiply it into the sparse X_i (kt nnz(X_i) per
			// subject) -- whichever is cheaper, judged on the first subject.
			const double ns = double(subjects.size()), dkt = kt, dp = p;
			const double nnz = double(Xd.X.middleRows(off[subjects[0]], kt).nonZeros());
			const bool use_inverse = dkt*dkt*dkt + ns*dkt*nnz < ns*dkt*dkt*dp;
			if (use_inverse) ViInv = llt.solve(Eigen::MatrixXd::Identity(kt, kt));

			for (int i : subjects)
			{
				const auto Xi = Xd.X.middleRows(off[i], kt);
				auto yi = y.segment(off[i], kt);

				if (use_inverse)
				{
					ViInvXi.noalias() = ViInv * Xi;
					ViInvyi.noalias() = ViInv * yi;
				}
				else
				{
					Xi_dense = Xi;
					ViInvXi = llt.solve(Xi_dense);
					ViInvyi = llt.solve(yi);
				}

				XtVX.noalias() += Xi.transpose() * ViInvXi;
				XtVy.noalias() += Xi.transpose() * ViInvyi;
			}
		}
	}

	Eigen::MatrixXd XtVX = Eigen::MatrixXd::Zero(p, p);
	Eigen::VectorXd XtVy = Eigen::VectorXd::Zero(p);
	for (int th = 0; th < n_thr; ++th) { XtVX += XtVX_thr[th]; XtVy += XtVy_thr[th]; }

	beta = solve_normal(XtVX, XtVy);
	r = y - Xd.X * beta;
}

//' @param dykstra_n_max Integer. Maximum number of alternating-projection iterations Dykstra's
//'   algorithm  runs before giving up, per call. Default 10000. When
//'   \code{verbose=TRUE} and this cap is hit, a "DID NOT CONVERGE" line is printed along with how
//'   far the last step still moved -- the returned D/Sigma in that case come from a partially
//'   converged iterate, not Dykstra's actual fixed point.
//' @param gamma Double. Minimum eigenvalue. Default is 1e-8;
//' @param n_threads Integer. Number of OpenMP threads to use. Set to 1 if parallelizing at the R level. Default is 1.
//' @param n_params Integer. Number of delta values on the cross-validation grid used to choose the threshold. Default is 100.
//' @param delta Double. If non-negative, skips cross-validation and the threshold is \code{delta * sqrt(log(2k))} times each entry's standard
//'   error. Negative (the default) chooses delta by cross-validation.
//' @return A list. \code{D} is on the time scale of \code{masterZ}; internally the time columns are
//'   standardized to mean \code{tbar} and SD \code{s} (both returned), and D is converted back before returning.
//'   \code{delta} is the delta used, on the same Cai & Liu scale as the \code{delta} argument (NA if
//'   no thresholding was needed).
//' @export
// [[Rcpp::export]]
Rcpp::List estimate_all(SEXP X,
				const Eigen::VectorXd & y,
				const Eigen::MatrixXd & masterZ,
				const Eigen::MatrixXi & MAP,
				int n, int k, int t,
				bool verbose=false,
				double gamma=1e-4,
				int n_params=100,
				int dykstra_n_max=10000,
				int n_threads=1,
				double delta=-1.0)
{
	// Without this, Eigen's own internal multi-threaded matrix products/
	// decompositions (calc_H, omega_from_sums, calc_G_Delta, ... --
	// all called with matrices up to kt x kt) can pick a different thread
	// count/reduction order from one call to the next, and floating-point
	// summation isn't associative -- e.g. two back-to-back calls on
	// IDENTICAL inputs were observed producing different results (see
	// algo2.cpp's estimate_DEbeta, which pins this for the same reason).
	// In a regime already this numerically delicate, that non-determinism 
	// can be the difference between the delta-grid search landing on a 
	// benign near-diagonal D or one that leaves Sigma badly non-PSD 

	if (n_params < 1) Rcpp::stop("n_params must be at least 1.");

	// Without this the OpenMP loops below (adapt_threshold_D's delta grid,
	// recalc_beta) would run with whatever thread count happens to be in
	// effect -- every core by default, or whatever an earlier
	// estimate_DEbeta call left set.
	#ifdef _OPENMP
		omp_set_num_threads(n_threads);
	#endif

	Eigen::MatrixXd Zt = masterZ.transpose();

	// Prepare mask
	std::vector<Eigen::VectorXi> map_idxs_kt(n);
    for(int i = 0; i < n; ++i) {
        // Standard Residual Covariance Mapping (size kt)
        map_idxs_kt[i] = Eigen::VectorXi::Zero(k*t);
        for(int j = 0; j < k*t; ++j) {
            if(MAP(i, j) == 1) {
                map_idxs_kt[i](j) = 1;
            }
        }
    }

	// Missingness must be per visit: at each timepoint a subject has every node or none.
	// ThresholdScale's N_st and W_i count visits, not node/timepoint slots.
	for (int i = 0; i < n; ++i)
		for (int s = 0; s < t; ++s)
			for (int j = 1; j < k; ++j)
				if (map_idxs_kt[i](j*t + s) != map_idxs_kt[i](s))
					Rcpp::stop("DCENt algorithm 1 requires missingness per visit, but subject %d has node 1 %s "
					           "and node %d %s at timepoint %d. At each timepoint every node must be observed, or none.",
					           i + 1, map_idxs_kt[i](s) ? "observed" : "missing",
					           j + 1, map_idxs_kt[i](j*t + s) ? "observed" : "missing", s + 1);

	// X, sparse, with its per-node Gram matrices
	const FixedDesign Xd(X, map_idxs_kt, k, t);
	if (y.size() != Xd.X.rows())
		Rcpp::stop("y has length %d but X has %d rows.", (int)y.size(), (int)Xd.X.rows());
	const int p = Xd.X.cols();

	if (verbose)
	{
		Rcpp::Rcout << "estimate_all: n=" << n << "  k=" << k << "  t=" << t
		            << "  p=" << p << "  q=2k=" << 2*k
		            << "  gamma=" << gamma << "\n";
	}

	// Calculate preliminaries (man/algos.tex): standardize the time columns,
	// then H, computed once from the global master design and reused below
	// by estimate_omega and adapt_threshold_D, rather than each recomputing
	// it. Everything downstream (G, D, Sigma) uses this standardized Zt.
	double time_mean = 0.0;
	const double time_sd = standardize_time(Zt, k, t, &time_mean);
	Eigen::MatrixXd H;
	calc_H(Zt, t, H);

	// initial beta estimate (OLS; X^T X from the per-node Gram matrices)
	Eigen::MatrixXd XtX = Eigen::MatrixXd::Zero(p, p);
	const Eigen::VectorXd ones = Eigen::VectorXd::Ones(k);
	Xd.add_XtWX(ones, XtX);
	Eigen::VectorXd beta = solve_normal(XtX, Xd.XtWv(ones, y));
	Eigen::VectorXd r0 = y - Xd.X * beta;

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
	Eigen::MatrixXd D0, SumRR, Ncount;   // SumRR/Ncount: full-data pairwise sums, reused by the CV below
	estimate_omega(r0,off,m,map_idxs_kt,H,omega,D0,SumRR,Ncount,n,k,t);

	if (verbose)
	{
		// omega sitting at (or very near) its epsilon floor for many/most
		// nodes, or D0 being wildly larger/smaller than omega, both point
		// upstream -- at the data itself (a) or at omega_from_sums's
		// closed-form estimator (b/c) -- before adapt_threshold_D/Dykstra
		// have touched anything.
		int n_at_floor = (omega.array() <= 1e-4 * 1.0001).count();
		Rcpp::Rcout << "  omega: min=" << omega.minCoeff() << "  max=" << omega.maxCoeff()
		            << "  mean=" << omega.mean() << "  #at epsilon floor=" << n_at_floor << "/" << k << "\n";
		report_matrix("D0", D0);
	}

	Eigen::MatrixXd G, Delta;
	calc_G_Delta(Zt,omega,D0,Ncount,G,Delta,k,t);

	if (verbose)
	{
		report_matrix("G", G);
		report_matrix("Delta", Delta);
		// calc_G_Delta's comment claims Delta = (1/T) diag(omega_1,omega_1,
		// ...,omega_K,omega_K) algebraically -- check that directly rather
		// than trusting it. A large deviation here (beyond floating-point
		// noise) would mean Z^T Z != T*I, i.e. the time standardization
		// didn't take -- an implementation bug.
		Eigen::VectorXd Delta_expected(2*k);
		for (int j = 0; j < k; ++j) { Delta_expected(2*j) = omega(j) / double(t); Delta_expected(2*j+1) = omega(j) / double(t); }
		double delta_dev = (Delta - Eigen::MatrixXd(Delta_expected.asDiagonal())).norm();
		Rcpp::Rcout << "  Delta deviation from diag(omega broadcast)/T=" << delta_dev
		            << "  (relative to ||Delta||_F=" << Delta.norm() << ")\n";
	}

	Eigen::MatrixXd C = Eigen::MatrixXd::Zero(2*k, 2*k);
	double delta_used = NA_REAL;   // stays NA if adapt_threshold_D skips thresholding
	adapt_threshold_D(r0,Zt,H,off,m,map_idxs_kt,
	                  SumRR,Ncount,
	                  G,      // full-data G, from calc_G_Delta
	                  C,      // output variable
	                  n,k,t,
					  n_params,
	                  5, 1234, false,
	                  verbose,
	                  delta, &delta_used);
	// back to the Cai & Liu scale of the delta argument
	if (!ISNAN(delta_used)) delta_used /= std::sqrt(std::log(2.0 * k));

	// only the CV needed these
	SumRR.resize(0, 0);
	Ncount.resize(0, 0);

	// Support of the thresholded estimate; Dykstra below then finds the
	// nearest gamma-floored PSD matrix to C itself under that support.
	Eigen::MatrixXi S = entry_support(C, k);

	
	int q = 2*k;
	if (verbose)
	{
		report_matrix("C (thresholded G)", C);
		int off_diag_total = q*q - q;
		int off_diag_survive = S.sum() - q;   // S's diagonal is always 1
		Rcpp::Rcout << "  support S: " << off_diag_survive << "/" << off_diag_total
		            << " off-diagonal entries survive ("
		            << (100.0 * off_diag_survive / std::max(1, off_diag_total)) << "%)\n";
	}

	Eigen::MatrixXd D;
	bool converged = dykstra(C, S, D, gamma, 1e-8, dykstra_n_max, verbose);
	// Dykstra's PSD-floor step is a global spectral operation, so alternating
	// it against the support projection leaves small (sometimes ~1e-15) noise
	// in cells S marked non-support even at convergence -- and never exactly
	// converges within a finite iteration cap. Re-zero those cells once more
	// so the returned D is genuinely sparse.
	D = project_support(D, S);

	if (verbose)
	{
		report_matrix("D (post-Dykstra)", D);
	}

	// Re-calculate Omega and beta, now that D_hat is known.
	Eigen::VectorXd omega_final = recalc_omega(D0, Zt, D, k, t, verbose);
	if(verbose)
	{
		Rcpp::Rcout << "D" << D.topLeftCorner(std::min<Eigen::Index>(4, D.rows()), std::min<Eigen::Index>(4, D.cols())) << std::endl;
		Rcpp::Rcout << "final omega: min=" << omega_final.minCoeff() << "  max=" << omega_final.maxCoeff()
		            << "  mean=" << omega_final.mean() << "\n";// << omega_final << "\n";
	}

	// Small ridge if D is not PD, after omega is
	// re-estimated (so omega_final uses Dykstra's D as is) and before beta.
	// D_min_ev/D_PSD report D before the ridge.
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(D, Eigen::EigenvaluesOnly);
	if (solver.info() != Eigen::Success)
		Rcpp::stop("estimate_all: eigenvalue computation for D failed.");
	const double min_eigenvalue = solver.eigenvalues()[0];   // ascending
	const bool PSD_D = min_eigenvalue > 0.0;
	if (!PSD_D)
	{
		const double ridge = 1e-8 - min_eigenvalue;
		D.diagonal().array() += ridge;
		Rcpp::Rcout << "min eigenvalue of D is " << min_eigenvalue << " (gamma is " << gamma
		            << "); added a ridge of " << ridge << std::endl;
	}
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
	Eigen::MatrixXd V = calc_ZtDZ(Zt, D, k, t);
	V.diagonal() += Et;

	Eigen::VectorXd beta_final, r_final;
	recalc_beta(Xd, y, V, off, m, map_idxs_kt, beta_final, r_final, n, p);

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

	// D back on the master design's time scale (everything above, including
	// D_min_ev/D_PSD, is on the standardized one; Sigma is the same on both)
	D = unstandardize_D(D, time_sd, time_mean, k);

	return(Rcpp::List::create(Rcpp::Named("Sigma")=V,
		Rcpp::Named("E") = E_out,
		Rcpp::Named("D") = D,
		Rcpp::Named("beta") = beta_final,
		Rcpp::Named("MAP")= MAP,
		Rcpp::Named("converged")=converged,
		Rcpp::Named("s")=time_sd,
		Rcpp::Named("tbar")=time_mean,
	    Rcpp::Named("D_PSD")=PSD_D,
		Rcpp::Named("D_min_ev")=min_eigenvalue,
		Rcpp::Named("delta")=delta_used));
}
