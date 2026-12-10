// test_whiten_D_Z.cpp
//
// Compares whiten_D_Z's G/Delta (man/algos.tex, "New DCENt 1", "Transform
// D and Z into whitened space", current revision) against a brute-force
// dense computation of the same quantities:
//
//     Omega_full = broadcast(omega) to length k*t
//     M     = D0 - diag(Omega_full)
//     G     = L^{-1} Z^T M Z L^{-T}
//     Delta = L^{-1} Z^T diag(Omega_full) Z L^{-T}
//
// where L is Eigen's *lower*-triangular Cholesky factor of Z^T Z
// (Z^TZ = L L^T) and Z is the global (complete, all-timepoints) master
// design. Note this sandwich order (L^{-1}(.)L^{-T}) is swapped from the
// paper's literal L^{-T}(.)L^{-1}: the paper's "chol()" is R's, which is
// upper-triangular (Z^TZ = L^T L); with Eigen's lower-triangular L the
// equivalent sandwich needs the opposite order. Only this order
// reproduces the paper's claimed Delta = diag(omega_1,omega_1,...)
// simplification -- checked below. This step is now a single closed-form
// transform -- no per-subject loop -- driven entirely by D0/omega
// (estimate_omega's output) and the global L.
//
// Also checks the paper's claimed algebraic simplification
//     Delta == diag(omega_1,omega_1,...,omega_K,omega_K)
// which holds because Z, Z^TZ, and L are all block-diagonal per node.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         whiten_D_Z.cpp -o test_whiten_D_Z && ./test_whiten_D_Z

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>

// ---------------------------------------------------------------- under test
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

// ------------------------------------------------------------------ fixture
struct Fixture {
    int k, t, kt, q;
    Eigen::MatrixXd Zt;         // 2k x kt (global master Z, transposed)
    Eigen::MatrixXd L;          // q x q, chol(Z^T Z)
    Eigen::VectorXd omega;      // length k
    Eigen::MatrixXd D0;         // kt x kt, symmetric
};

static Fixture build(int k, int t, unsigned seed)
{
    Fixture f;
    f.k = k; f.t = t; f.kt = k*t; f.q = 2*k;

    std::mt19937 gen(seed);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.3, 1.5);

    Eigen::VectorXd times(t);
    for (int j = 0; j < t; ++j) times(j) = 1.0 + 0.7*j;

    Eigen::MatrixXd masterZ = Eigen::MatrixXd::Zero(f.kt, f.q);
    for (int l = 0; l < k; ++l) {
        for (int j = 0; j < t; ++j) {
            masterZ(l*t + j, 2*l)     = 1.0;
            masterZ(l*t + j, 2*l + 1) = times(j);
        }
    }
    f.Zt = masterZ.transpose();

    Eigen::MatrixXd Gram = masterZ.transpose() * masterZ;
    f.L = Eigen::LLT<Eigen::MatrixXd>(Gram).matrixL();

    f.omega.resize(k);
    for (int j = 0; j < k; ++j) f.omega(j) = unif(gen);

    // Random symmetric D0 (kt x kt), not required to be PSD for this
    // step -- whiten_D_Z is a pure linear transform.
    Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(f.kt, f.kt, [&](){ return nrm(gen); });
    f.D0 = 0.5 * (A + A.transpose());

    return f;
}

// ------------------------------------------------------------- dense reference
static void GDelta_dense(const Fixture& f, Eigen::MatrixXd & G_ref, Eigen::MatrixXd & Delta_ref)
{
    Eigen::VectorXd Omega_full(f.kt);
    for (int j = 0; j < f.k; ++j)
        for (int l = 0; l < f.t; ++l)
            Omega_full(j*f.t + l) = f.omega(j);

    Eigen::MatrixXd masterZ = f.Zt.transpose();               // kt x q
    Eigen::MatrixXd Linv = f.L.inverse();
    Eigen::MatrixXd LZ = Linv * masterZ.transpose(); // L^{-1} Z^T, q x kt  (recomputed independently, not via triangular solve)

    Eigen::MatrixXd OmegaDiag = Omega_full.asDiagonal();
    Eigen::MatrixXd M = f.D0 - OmegaDiag;

    G_ref     = LZ * M * LZ.transpose();
    Delta_ref = LZ * OmegaDiag * LZ.transpose();
}

// ------------------------------------------------------------------- driver
int main()
{
    const double tol = 1e-8;
    int failures = 0;

    for (int k : {2, 3, 4}) {
        for (int t : {5, 6, 8}) {
            for (unsigned seed : {1u, 2u, 3u}) {
                Fixture f = build(k, t, seed);

                Eigen::MatrixXd G_ref, Delta_ref;
                GDelta_dense(f, G_ref, Delta_ref);

                Eigen::MatrixXd G_got, Delta_got;
                whiten_D_Z(f.Zt, f.L, f.omega, f.D0, G_got, Delta_got, f.k, f.t);

                const double g_rel = (G_got - G_ref).norm() / std::max(1.0, G_ref.norm());
                const double d_rel = (Delta_got - Delta_ref).norm() / std::max(1.0, Delta_ref.norm());
                const double g_asym = (G_got - G_got.transpose()).norm() / std::max(1.0, G_ref.norm());

                // Paper's claimed simplification: Delta == diag(omega_1,omega_1,...)
                Eigen::VectorXd expected_diag(f.q);
                for (int j = 0; j < f.k; ++j) { expected_diag(2*j) = f.omega(j); expected_diag(2*j+1) = f.omega(j); }
                Eigen::MatrixXd Delta_shortcut = expected_diag.asDiagonal();
                const double shortcut_rel = (Delta_got - Delta_shortcut).norm() / std::max(1.0, Delta_shortcut.norm());

                const bool ok = g_rel < tol && d_rel < tol && g_asym < 1e-10 && shortcut_rel < tol;
                if (!ok) ++failures;

                std::printf("k=%d t=%d seed=%u  |G|=%9.4f  g_rel=%.2e  d_rel=%.2e  shortcut_rel=%.2e  %s\n",
                            k, t, seed, G_ref.norm(), g_rel, d_rel, shortcut_rel, ok ? "PASS" : "FAIL");
            }
        }
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
