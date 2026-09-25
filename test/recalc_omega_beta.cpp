// test_recalc_omega_beta.cpp
//
// Compares recalc_omega and recalc_beta (man/algos.tex, "New DCENt 1",
// "Re-calculate Omega and beta" -- the final step, run once D_hat is
// known from Dykstra) against brute-force dense computations:
//
//     recalc_omega:
//       omega_k = (1/T) sum_{j in node k} (D0 - Z*D_hat*Z^T)_jj
//       omega   = max(omega, epsilon)
//     recalc_beta (per-subject GLS refit):
//       V_i   = Z_i D_hat Z_i^T + Omega_i   (Omega_i = broadcast(omega))
//       beta  = (sum_i X_i^T V_i^-1 X_i)^-1 sum_i X_i^T V_i^-1 y_i
//       r_i   = y_i - X_i beta
//
// under a few missingness patterns, mirroring the rest of this project's
// dense-reference test style.
//
// Build (adjust the Eigen path):
//     g++ -O2 -std=c++17 -I/usr/include/eigen3 -DTEST_NO_RCPP \
//         recalc_omega_beta.cpp -o test_recalc_omega_beta && ./test_recalc_omega_beta

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>

// ---------------------------------------------------------------- under test
void Z_assemble_IP_loc(const Eigen::Ref<const Eigen::MatrixXd>& masterZt,
                       const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                       Eigen::Ref<Eigen::MatrixXd> Zt_out)
{
    int col = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Zt_out.col(col++) = masterZt.col(s);
}

void Et_assemble_IP_loc(const Eigen::Ref<const Eigen::VectorXd>& E,
                        const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                        Eigen::Ref<Eigen::VectorXd> Et_out,
                        int t)
{
    int idx = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Et_out(idx++) = E(s / t);
}

Eigen::VectorXd recalc_omega(const Eigen::MatrixXd & D0, const Eigen::MatrixXd & Zt,
                             const Eigen::MatrixXd & D_hat, int k, int t,
                             double epsilon=1e-4)
{
	Eigen::MatrixXd ZDZ = Zt.transpose() * D_hat * Zt;
	Eigen::VectorXd diagResid = D0.diagonal() - ZDZ.diagonal();

	Eigen::VectorXd omega(k);
	for (int j = 0; j < k; ++j)
		omega(j) = diagResid.segment(j*t, t).sum() / double(t);

	return omega.array().max(epsilon).matrix();
}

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
		Z_assemble_IP_loc(Zt, map_idxs_kt[i], Zti_view);
		Et_assemble_IP_loc(omega, map_idxs_kt[i], omega_i_view, t);

		Eigen::MatrixXd Vi = Zti_view.transpose() * D_hat * Zti_view;
		Vi.diagonal() += omega_i_view;

		auto Xi = X.block(off[i], 0, kt, p);
		auto yi = y.segment(off[i], kt);

		Eigen::LLT<Eigen::MatrixXd> llt(Vi);
		if (llt.info() != Eigen::Success) continue;

		Eigen::MatrixXd ViInvXi = llt.solve(Xi);
		Eigen::VectorXd ViInvyi = llt.solve(yi);

		XtVX.noalias() += Xi.transpose() * ViInvXi;
		XtVy.noalias() += Xi.transpose() * ViInvyi;
	}

	beta = XtVX.ldlt().solve(XtVy);
	r = y - X * beta;
}

// ------------------------------------------------------------------ fixture
struct Fixture {
    int n, k, t, kt, q, p;
    Eigen::MatrixXd Zt;
    std::vector<Eigen::VectorXi> mask;
    std::vector<int> off, m;
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Eigen::MatrixXd D0;
    Eigen::MatrixXd D_hat;
    Eigen::VectorXd beta_true;
};

// pattern 0: complete, pattern 1: node-missing, pattern 2: slot-missing
static Fixture build(int n, int k, int t, int p, int pattern, unsigned seed)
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

    // Synthetic PD D_hat
    Eigen::MatrixXd A = Eigen::MatrixXd::NullaryExpr(f.q,f.q,[&](){return nrm(gen);});
    f.D_hat = A*A.transpose() + 0.5*Eigen::MatrixXd::Identity(f.q,f.q);

    // Synthetic D0: Z D_hat Z^T plus an extra positive diagonal "omega"
    // contribution, so recalc_omega has something nontrivial to recover.
    Eigen::VectorXd true_extra_omega(k);
    for (int j = 0; j < k; ++j) true_extra_omega(j) = 0.3 + unif(gen);
    Eigen::MatrixXd ZDZ = masterZ * f.D_hat * masterZ.transpose();
    f.D0 = ZDZ;
    for (int j = 0; j < k; ++j)
        for (int l = 0; l < t; ++l)
            f.D0(j*t+l, j*t+l) += true_extra_omega(j);

    f.mask.resize(n); f.off.resize(n); f.m.resize(n);
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXi mk = Eigen::VectorXi::Ones(f.kt);
        if (pattern == 1) {
            for (int l = 0; l < k; ++l)
                if (unif(gen) < 0.25) for (int j = 0; j < t; ++j) mk(l*t+j) = 0;
        } else if (pattern == 2) {
            for (int s = 0; s < f.kt; ++s) if (unif(gen) < 0.2) mk(s) = 0;
        }
        if (mk.sum() == 0) for (int j = 0; j < t; ++j) mk(j) = 1;
        f.mask[i] = mk;
        f.off[i] = cnt;
        f.m[i] = (int)mk.sum();
        cnt += f.m[i];
    }

    f.beta_true.resize(p);
    for (int j = 0; j < p; ++j) f.beta_true(j) = nrm(gen);

    f.X.resize(cnt, p);
    f.y.resize(cnt);
    for (int i = 0; i < n; ++i) {
        int kt = f.m[i];
        if (kt == 0) continue;
        std::vector<int> idx;
        for (int s = 0; s < f.kt; ++s) if (f.mask[i](s)) idx.push_back(s);

        Eigen::MatrixXd Xi = Eigen::MatrixXd::NullaryExpr(kt, p, [&](){return nrm(gen);});
        Eigen::MatrixXd Vi(kt, kt);
        for (int a = 0; a < kt; ++a)
            for (int b = 0; b < kt; ++b)
                Vi(a,b) = f.D0(idx[a], idx[b]);   // D0 already = Z D_hat Z^T + omega, exactly the model's true V

        Eigen::LLT<Eigen::MatrixXd> llt(Vi);
        Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(kt, [&](){return nrm(gen);});
        Eigen::VectorXd yi = Xi * f.beta_true + llt.matrixL() * noise;

        f.X.block(f.off[i], 0, kt, p) = Xi;
        f.y.segment(f.off[i], kt) = yi;
    }

    return f;
}

// ------------------------------------------------------------- dense reference
static Eigen::VectorXd recalc_omega_dense(const Fixture& f, double epsilon)
{
    Eigen::MatrixXd masterZ = f.Zt.transpose();
    Eigen::MatrixXd ZDZ = masterZ * f.D_hat * masterZ.transpose();
    Eigen::VectorXd omega(f.k);
    for (int j = 0; j < f.k; ++j) {
        double s = 0;
        for (int l = 0; l < f.t; ++l) s += f.D0(j*f.t+l, j*f.t+l) - ZDZ(j*f.t+l, j*f.t+l);
        omega(j) = std::max(s / double(f.t), epsilon);
    }
    return omega;
}

static void recalc_beta_dense(const Fixture& f, const Eigen::VectorXd& omega,
                              Eigen::VectorXd& beta_ref, Eigen::VectorXd& r_ref)
{
    Eigen::MatrixXd masterZ = f.Zt.transpose();
    Eigen::MatrixXd XtVX = Eigen::MatrixXd::Zero(f.p, f.p);
    Eigen::VectorXd XtVy = Eigen::VectorXd::Zero(f.p);

    for (int i = 0; i < f.n; ++i) {
        int kt = f.m[i];
        if (kt == 0) continue;
        std::vector<int> idx;
        for (int s = 0; s < f.kt; ++s) if (f.mask[i](s)) idx.push_back(s);

        Eigen::MatrixXd Zi(kt, f.q);
        for (int a = 0; a < kt; ++a) Zi.row(a) = masterZ.row(idx[a]);

        Eigen::MatrixXd Vi = Zi * f.D_hat * Zi.transpose();
        for (int a = 0; a < kt; ++a) Vi(a,a) += omega(idx[a] / f.t);

        Eigen::MatrixXd Xi = f.X.block(f.off[i], 0, kt, f.p);
        Eigen::VectorXd yi = f.y.segment(f.off[i], kt);

        Eigen::MatrixXd Vinv = Vi.inverse();   // independent inversion method (not Cholesky-solve)
        XtVX += Xi.transpose() * Vinv * Xi;
        XtVy += Xi.transpose() * Vinv * yi;
    }
    beta_ref = XtVX.inverse() * XtVy;   // independent solve method (not ldlt)
    r_ref = f.y - f.X * beta_ref;
}

// ------------------------------------------------------------------- driver
int main()
{
    const char* names[3] = {"complete", "node-missing", "slot-missing"};
    const double tol = 1e-6;
    int failures = 0;

    printf("-- recalc_omega + recalc_beta --\n");
    for (int pattern = 0; pattern < 3; ++pattern) {
        for (unsigned seed : {1u, 2u, 3u}) {
            Fixture f = build(/*n=*/60, /*k=*/3, /*t=*/6, /*p=*/3, pattern, seed);

            Eigen::VectorXd omega_ref = recalc_omega_dense(f, 1e-4);
            Eigen::VectorXd omega_got = recalc_omega(f.D0, f.Zt, f.D_hat, f.k, f.t);
            double omega_rel = (omega_got - omega_ref).norm() / std::max(1.0, omega_ref.norm());

            Eigen::VectorXd beta_ref, r_ref;
            recalc_beta_dense(f, omega_ref, beta_ref, r_ref);

            Eigen::VectorXd beta_got, r_got;
            recalc_beta(f.X, f.y, f.Zt, f.D_hat, omega_got, f.off, f.m, f.mask,
                       beta_got, r_got, f.n, f.k, f.t, f.p);

            double beta_rel = (beta_got - beta_ref).norm() / std::max(1.0, beta_ref.norm());
            double r_rel = (r_got - r_ref).norm() / std::max(1.0, r_ref.norm());

            bool ok = omega_rel < tol && beta_rel < tol && r_rel < tol;
            if (!ok) ++failures;
            printf("  %-14s seed=%u  omega_rel=%.2e  beta_rel=%.2e  r_rel=%.2e  %s\n",
                   names[pattern], seed, omega_rel, beta_rel, r_rel, ok?"PASS":"FAIL");
        }
    }

    // epsilon floor engages for recalc_omega when D0 exactly equals Z*D_hat*Z^T
    {
        Fixture f = build(30, 2, 5, 2, 0, 99);
        f.D0 = f.Zt.transpose() * f.D_hat * f.Zt;   // zero residual
        Eigen::VectorXd omega_got = recalc_omega(f.D0, f.Zt, f.D_hat, f.k, f.t, 1e-4);
        bool ok = (omega_got.array() == 1e-4).all();
        if (!ok) ++failures;
        printf("  floor-engages                              %s\n", ok?"PASS":"FAIL");
    }

    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
