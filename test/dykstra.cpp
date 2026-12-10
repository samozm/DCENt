// test_dykstra.cpp
//
// Covers the last three pieces of man/algos.tex "New DCENt 1":
//
//   block_support: S <- {(j,l) | C_hat_jl != 0}, derived from
//     block_threshold_D's output. Checked against a hand-built expected
//     pattern.
//
//   dykstra: C_hat = argmin_C ||G-C||_F^2 s.t. C >= gamma*I, C_kl=0 for
//     (k,l) not in S. Dykstra's alternating-projection algorithm has no
//     simple closed form for the general case, so this is checked via:
//     - feasibility of the output (support respected, min eigenvalue >=
//       gamma - tol) for a generic random G
//     - two special cases that DO have closed forms: full support (only
//       the PSD-floor constraint is active, so the answer must equal a
//       single eigenvalue-clip projection) and a G/S pair where the
//       support constraint alone already satisfies the PSD floor (so
//       the answer must equal a single support projection, i.e. G
//       unchanged apart from zeroing the excluded blocks)
//
//   calc_D_from_C: D = L^{-T} C L^{-1} (note: swapped from the tex's
//     literal L^{-1} C L^{-T}, same L-orientation issue as whiten_D_Z --
//     see that function's comment). Checked by round-tripping a
//     synthetic D through the forward whiten_D_Z transform and back.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         dykstra.cpp -o test_dykstra && ./test_dykstra

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>

// ---------------------------------------------------------------- under test
void calc_H_L(const Eigen::MatrixXd & Zt, int t, Eigen::MatrixXd & H, Eigen::MatrixXd & L)
{
	Eigen::MatrixXd Z0 = Zt.block(0, 0, 2, t).transpose();
	Eigen::MatrixXd Gram0 = Z0.transpose() * Z0;
	H = Z0 * Gram0.ldlt().solve(Z0.transpose());

	Eigen::MatrixXd Gram = Zt * Zt.transpose();
	L = Gram.llt().matrixL();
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

	Eigen::MatrixXd LZ = L.triangularView<Eigen::Lower>().solve(Zt);

	G     = LZ * (D0 - Eigen::MatrixXd(Omega_full.asDiagonal())) * LZ.transpose();
	Delta = LZ * Omega_full.asDiagonal() * LZ.transpose();
}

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

static Eigen::MatrixXd project_support(const Eigen::MatrixXd & X, const Eigen::MatrixXi & S)
{
	Eigen::MatrixXd out = X;
	for (int r = 0; r < X.rows(); ++r)
		for (int c = 0; c < X.cols(); ++c)
			if (!S(r, c)) out(r, c) = 0.0;
	return out;
}

static Eigen::MatrixXd project_psd_floor(const Eigen::MatrixXd & X, double gamma)
{
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (X + X.transpose()));
	Eigen::VectorXd evals = es.eigenvalues().cwiseMax(gamma);
	return es.eigenvectors() * evals.asDiagonal() * es.eigenvectors().transpose();
}

Eigen::MatrixXd dykstra(const Eigen::MatrixXd & G, const Eigen::MatrixXi & S,
                        double gamma,
                        double tau=1e-8, int n_max=1000)
{
	Eigen::MatrixXd C = G;
	Eigen::MatrixXd P = Eigen::MatrixXd::Zero(G.rows(), G.cols());
	Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(G.rows(), G.cols());

	for (int iter = 0; iter < n_max; ++iter)
	{
		Eigen::MatrixXd C_old = C;

		Eigen::MatrixXd C_S = project_support(C + P, S);
		P = C + P - C_S;

		C = project_psd_floor(C_S + Q, gamma);
		Q = C_S + Q - C;

		if ((C - C_old).norm() < tau) break;
	}
	return C;
}

Eigen::MatrixXd calc_D_from_C(const Eigen::MatrixXd & C, const Eigen::MatrixXd & L)
{
	Eigen::MatrixXd X = L.transpose().triangularView<Eigen::Upper>().solve(C);
	Eigen::MatrixXd D = L.transpose().triangularView<Eigen::Upper>().solve(X.transpose()).transpose();
	return D;
}

// ------------------------------------------------------------------- driver
int main()
{
    const double tol = 1e-8;
    int failures = 0;

    // ================= block_support =================
    printf("-- block_support --\n");
    {
        int k = 4, q = 2*k;
        Eigen::MatrixXd C = Eigen::MatrixXd::Random(q, q);
        C = 0.5*(C + C.transpose());
        // Force specific blocks to exactly zero: (0,2) and (1,3); leave
        // (0,1), (0,3), (1,2), (2,3) nonzero.
        C.block(0,4,2,2).setZero(); C.block(4,0,2,2).setZero();   // node0-node2
        C.block(2,6,2,2).setZero(); C.block(6,2,2,2).setZero();   // node1-node3

        Eigen::MatrixXi S = block_support(C, k);
        Eigen::MatrixXi expected(k,k);
        expected << 1,1,0,1,
                    1,1,1,0,
                    0,1,1,1,
                    1,0,1,1;
        bool ok = (S - expected).cwiseAbs().sum() == 0;
        if (!ok) ++failures;
        printf("  matches hand-built pattern                 %s\n", ok?"PASS":"FAIL");

        bool sym_ok = (S - S.transpose()).cwiseAbs().sum() == 0;
        bool diag_ok = (S.diagonal().array() == 1).all();
        if (!sym_ok) ++failures;
        if (!diag_ok) ++failures;
        printf("  symmetric                                  %s\n", sym_ok?"PASS":"FAIL");
        printf("  diagonal always 1                          %s\n", diag_ok?"PASS":"FAIL");

        // expand_block_support: broadcast that same k x k pattern out to
        // q x q and confirm every entry of an in-support block is 1 and
        // every entry of an out-of-support block is 0.
        Eigen::MatrixXi S_full = expand_block_support(S, k);
        bool expand_ok = true;
        for (int j = 0; j < k; ++j)
            for (int l = 0; l < k; ++l) {
                int want = expected(j,l);
                if ((S_full.block(2*j,2*l,2,2).array() != want).any()) expand_ok = false;
            }
        if (!expand_ok) ++failures;
        printf("  expand_block_support broadcasts correctly  %s\n", expand_ok?"PASS":"FAIL");
    }

    // ================= entry_support =================
    printf("\n-- entry_support --\n");
    {
        int k = 2, q = 2*k;
        Eigen::MatrixXd C = Eigen::MatrixXd::Zero(q,q);
        // node0-node1 off-diagonal block: only entry (0,3) nonzero, the
        // other three entries of that 2x2 block exactly zero -- a pattern
        // block_support could never represent (it's all-or-nothing per
        // block), which is exactly the point of thresholding entrywise.
        C(0,3) = 0.7; C(3,0) = 0.7;
        // node0's own intercept/slope covariance: nonzero -- should be IN
        // support because of its value, not because it's protected.
        C(0,1) = 0.5; C(1,0) = 0.5;
        // node1's own intercept/slope covariance: left at zero on purpose
        // -- unlike the old whole-block protection, this should now be
        // OUT of support; only the literal diagonal (2,2) is forced.
        Eigen::MatrixXi S = entry_support(C, k);

        Eigen::MatrixXi expected(q,q);
        expected << 1,1,0,1,
                    1,1,0,0,
                    0,0,1,0,
                    1,0,0,1;
        bool ok = (S - expected).cwiseAbs().sum() == 0;
        if (!ok) ++failures;
        printf("  only literal diagonal forced, others entrywise   %s\n", ok?"PASS":"FAIL");

        bool sym_ok = (S - S.transpose()).cwiseAbs().sum() == 0;
        if (!sym_ok) ++failures;
        printf("  symmetric                                        %s\n", sym_ok?"PASS":"FAIL");
    }

    // ================= dykstra =================
    printf("\n-- dykstra --\n");
    std::mt19937 gen(7);
    std::normal_distribution<double> nrm(0.0, 1.0);
    const double gamma = 0.1;

    // Case 1: full support, G already satisfies the PSD floor -> no-op.
    {
        int k = 4, q = 2*k;
        Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(q,q,[&](){return nrm(gen);});
        Eigen::MatrixXd G = A*A.transpose() + 2.0*Eigen::MatrixXd::Identity(q,q);  // min eig comfortably > gamma
        Eigen::MatrixXi S = expand_block_support(Eigen::MatrixXi::Ones(k,k), k);

        Eigen::MatrixXd C = dykstra(G, S, gamma);
        double rel = (C - G).norm() / G.norm();
        bool ok = rel < tol;
        if (!ok) ++failures;
        printf("  full support + already-PSD is a no-op      rel=%.2e  %s\n", rel, ok?"PASS":"FAIL");
    }

    // Case 2: full support, G needs PSD projection -> exact single
    // eigenvalue-clip projection (support constraint never binds).
    {
        int k = 4, q = 2*k;
        Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(q,q,[&](){return nrm(gen);});
        Eigen::MatrixXd G = 0.5*(A + A.transpose());  // generic symmetric, likely has negative eigenvalues
        Eigen::MatrixXi S = expand_block_support(Eigen::MatrixXi::Ones(k,k), k);

        Eigen::MatrixXd C = dykstra(G, S, gamma);
        Eigen::MatrixXd ref = project_psd_floor(G, gamma);
        double rel = (C - ref).norm() / std::max(1.0, ref.norm());
        bool ok = rel < 1e-6;
        if (!ok) ++failures;
        printf("  full support reduces to eigenvalue clip     rel=%.2e  %s\n", rel, ok?"PASS":"FAIL");
    }

    // Case 3: restricted support, G already matches that support pattern
    // and is already PSD-floor-satisfying -> no-op (support projection
    // is idempotent on already-conforming input, PSD floor never binds).
    {
        int k = 4, q = 2*k;
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(q,q);
        for (int j = 0; j < k; ++j) {
            Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(2,2,[&](){return nrm(gen);});
            G.block(2*j,2*j,2,2) = A*A.transpose() + 2.0*Eigen::MatrixXd::Identity(2,2);
        }
        Eigen::MatrixXi S = expand_block_support(Eigen::MatrixXi::Identity(k,k), k);  // diagonal-only support

        Eigen::MatrixXd C = dykstra(G, S, gamma);
        double rel = (C - G).norm() / G.norm();
        bool ok = rel < tol;
        if (!ok) ++failures;
        printf("  matching support + already-PSD is a no-op   rel=%.2e  %s\n", rel, ok?"PASS":"FAIL");
    }

    // Case 4: general case -- feasibility only (support respected, min
    // eigenvalue >= gamma - tol).
    for (unsigned seed : {1u, 2u, 3u}) {
        std::mt19937 g2(seed);
        std::normal_distribution<double> n2(0.0, 1.0);
        int k = 5, q = 2*k;
        Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(q,q,[&](){return n2(g2);});
        Eigen::MatrixXd G = 0.5*(A + A.transpose());
        Eigen::MatrixXi S_block = Eigen::MatrixXi::Zero(k,k);
        std::uniform_real_distribution<double> unif(0.0,1.0);
        for (int j = 0; j < k; ++j) {
            S_block(j,j) = 1;
            for (int l = 0; l < j; ++l) { int v = unif(g2) < 0.5 ? 1 : 0; S_block(j,l)=S_block(l,j)=v; }
        }
        Eigen::MatrixXi S = expand_block_support(S_block, k);

        Eigen::MatrixXd C = dykstra(G, S, gamma, 1e-10, 5000);

        bool support_ok = true;
        for (int j = 0; j < k; ++j)
            for (int l = 0; l < j; ++l)
                if (!S_block(j,l) && C.block(2*j,2*l,2,2).norm() > 1e-6) support_ok = false;

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5*(C+C.transpose()));
        bool psd_ok = es.eigenvalues().minCoeff() > gamma - 1e-6;

        bool ok = support_ok && psd_ok;
        if (!ok) ++failures;
        printf("  seed=%u general feasibility: support=%d psd=%d (min_eig=%.4f)  %s\n",
               seed, support_ok, psd_ok, es.eigenvalues().minCoeff(), ok?"PASS":"FAIL");
    }

    // Case 5: genuinely entrywise (partial-block) support -- some entries
    // WITHIN an off-diagonal node-pair block are in S and some aren't, a
    // pattern block-level support (Case 4) can never produce. Confirms
    // dykstra's single q x q-masked code path actually honors per-entry
    // support, not just per-block support.
    for (unsigned seed : {11u, 12u, 13u}) {
        std::mt19937 g4(seed);
        std::normal_distribution<double> n4(0.0, 1.0);
        int k = 5, q = 2*k;
        Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(q,q,[&](){return n4(g4);});
        Eigen::MatrixXd G = 0.5*(A + A.transpose());

        Eigen::MatrixXi S = Eigen::MatrixXi::Zero(q,q);
        std::uniform_real_distribution<double> unif(0.0,1.0);
        bool has_partial_block = false;
        // Only the literal diagonal is forced -- a node's own
        // intercept/slope covariance (r,c same node, r!=c) is randomly
        // in/out just like any cross-node entry, matching entry_support's
        // current semantics.
        for (int r = 0; r < q; ++r)
            for (int c = 0; c < r; ++c) {
                int v = unif(g4) < 0.5 ? 1 : 0;
                S(r,c) = S(c,r) = v;
            }
        for (int r = 0; r < q; ++r) S(r,r) = 1;
        // Confirm at least one off-diagonal node-pair block has a genuine
        // mix of in/out-of-support entries (not all 4 the same way).
        for (int j = 0; j < k && !has_partial_block; ++j)
            for (int l = 0; l < j; ++l) {
                Eigen::MatrixXi blk = S.block(2*j,2*l,2,2);
                if (blk.sum() > 0 && blk.sum() < 4) has_partial_block = true;
            }

        Eigen::MatrixXd C = dykstra(G, S, gamma, 1e-10, 5000);

        bool support_ok = true;
        for (int r = 0; r < q; ++r)
            for (int c = 0; c < q; ++c)
                if (!S(r,c) && std::abs(C(r,c)) > 1e-6) support_ok = false;

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5*(C+C.transpose()));
        bool psd_ok = es.eigenvalues().minCoeff() > gamma - 1e-6;

        bool ok = support_ok && psd_ok && has_partial_block;
        if (!ok) ++failures;
        printf("  seed=%u entrywise feasibility: support=%d psd=%d partial_block=%d  %s\n",
               seed, support_ok, psd_ok, has_partial_block, ok?"PASS":"FAIL");
    }

    // ================= calc_D_from_C =================
    printf("\n-- calc_D_from_C (round-trip through whiten_D_Z) --\n");
    for (int k : {2, 3, 4}) {
        for (unsigned seed : {1u, 2u, 3u}) {
            std::mt19937 g3(seed*100 + k);
            std::normal_distribution<double> n3(0.0, 1.0);
            int t = 6, kt = k*t, q = 2*k;

            Eigen::VectorXd times(t);
            for (int j = 0; j < t; ++j) times(j) = 1.0 + 0.7*j;
            Eigen::MatrixXd masterZ = Eigen::MatrixXd::Zero(kt, q);
            for (int l = 0; l < k; ++l)
                for (int j = 0; j < t; ++j) {
                    masterZ(l*t+j, 2*l) = 1.0;
                    masterZ(l*t+j, 2*l+1) = times(j);
                }
            Eigen::MatrixXd Zt = masterZ.transpose();
            Eigen::MatrixXd H, L;
            calc_H_L(Zt, t, H, L);

            Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(q,q,[&](){return n3(g3);});
            Eigen::MatrixXd D_true = A*A.transpose() + 0.5*Eigen::MatrixXd::Identity(q,q);

            // M = Z D Z^T exactly (no noise, so the whiten_D_Z approximation
            // M ~= Z D Z^T used elsewhere is an exact equality here,
            // letting the round trip be checked to machine precision).
            Eigen::MatrixXd M = masterZ * D_true * masterZ.transpose();
            Eigen::VectorXd zero_omega = Eigen::VectorXd::Zero(k);
            Eigen::MatrixXd G, Delta_unused;
            whiten_D_Z(Zt, L, zero_omega, M, G, Delta_unused, k, t);

            Eigen::MatrixXd D_recovered = calc_D_from_C(G, L);
            double rel = (D_recovered - D_true).norm() / D_true.norm();
            bool ok = rel < 1e-8;
            if (!ok) ++failures;
            printf("  k=%d seed=%u  rel=%.2e  %s\n", k, seed, rel, ok?"PASS":"FAIL");
        }
    }

    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
