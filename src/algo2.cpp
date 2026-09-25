#define STRICT_R_HEADERS
#include "utils.h"
#include <chrono>
#include <sstream>
#include <numeric>

/*  
******************************************************************************
******************************************************************************
************ EVERY SUBJECT MUST HAVE ALL NODES AT AT LEAST 1 TIME ************
************                 OR AT LEAST A COLUMN                 ************
************         (ALL MATRICES NEED TO HAVE WIDTH 2K)         ************
******************************************************************************
******************************************************************************
*/

void Z_assemble_IP_loc(const Eigen::Ref<const Eigen::MatrixXd>& masterZt,
                       const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                       Eigen::Ref<Eigen::MatrixXd> Zt_out)
{
    int col = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Zt_out.col(col++) = masterZt.col(s);
}

void Et_assemble_IP_loc(const Eigen::Ref<const Eigen::VectorXd>& E,  // length k
                        const Eigen::Ref<const Eigen::VectorXi>& map_idxs,
                        Eigen::Ref<Eigen::VectorXd> Et_out,
                        int t)
{
    int idx = 0;
    for (Eigen::Index s = 0; s < map_idxs.size(); ++s)
        if (map_idxs(s)) Et_out(idx++) = E(s / t);   // s / t is the protein index
}

// Largest-two-|loadings| indices in D's smallest-eigenvalue eigenvector --
// factored out of describe_min_eig_direction so describe_pair_contributions
// (below) can be pointed at the same pair without re-parsing a string.
static std::pair<int,int> min_eig_top2_indices(const Eigen::MatrixXd & D)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (D + D.transpose()));
    Eigen::VectorXd v = es.eigenvectors().col(0);   // eigenvectors sorted ascending by eigenvalue

    int i1 = -1, i2 = -1;
    double a1 = -1.0, a2 = -1.0;
    for (int c = 0; c < v.size(); ++c) {
        double a = std::abs(v(c));
        if (a > a1) { i2 = i1; a2 = a1; i1 = c; a1 = a; }
        else if (a > a2) { i2 = c; a2 = a; }
    }
    return {i1, i2};
}

static std::string node_slope_label(int c)
{
    std::ostringstream oss;
    oss << "node" << (c / 2) << "." << ((c % 2 == 0) ? "intercept" : "slope");
    return oss.str();
}

// Diagnostic only (verbose-mode burn-in/convergence-loop prints): describes
// which two entries of D dominate the eigenvector for its SMALLEST
// eigenvalue -- i.e. when min_eig(D) is small, which specific pair of
// random effects (node + intercept/slope) is actually driving that
// near-singular direction, rather than just knowing the eigenvalue is
// small. D is 2k x 2k; column c of D corresponds to node c/2's intercept
// (c even) or slope (c odd).
static std::string describe_min_eig_direction(const Eigen::MatrixXd & D, int k)
{
    auto [i1, i2] = min_eig_top2_indices(D);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (D + D.transpose()));
    Eigen::VectorXd v = es.eigenvectors().col(0);

    std::ostringstream oss;
    oss.precision(3);
    oss << node_slope_label(i1) << "(" << v(i1) << ")+" << node_slope_label(i2) << "(" << v(i2) << ")";
    return oss.str();
}

// Diagnostic only: for the (i1,i2) pair flagged by min_eig_top2_indices,
// reports how concentrated Sum_i b_hat(i,i1)*b_hat(i,i2) is across
// subjects. If a small number of subjects account for most of the
// (absolute) sum, that pair's apparent near-singularity in D is likely
// being driven by a few influential/outlier subjects (e.g. heavy-tailed,
// non-Gaussian data) rather than a genuine structural near-collinearity
// shared broadly across the sample.
static std::string describe_pair_contributions(const Eigen::MatrixXd & b_hat, int i1, int i2)
{
    int n = (int)b_hat.rows();
    Eigen::VectorXd contrib(n);
    for (int i = 0; i < n; ++i) contrib(i) = b_hat(i, i1) * b_hat(i, i2);

    double total = contrib.sum();
    double total_abs = contrib.cwiseAbs().sum();

    int top_n = std::min(3, n);
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + top_n, idx.end(),
                      [&](int a, int b) { return std::abs(contrib(a)) > std::abs(contrib(b)); });

    double top_abs = 0.0;
    for (int j = 0; j < top_n; ++j) top_abs += std::abs(contrib(idx[j]));
    double top_share = (total_abs > 0.0) ? 100.0 * top_abs / total_abs : 0.0;

    std::ostringstream oss;
    oss.precision(3);
    oss << node_slope_label(i1) << "x" << node_slope_label(i2)
        << ": sum=" << total << "  top" << top_n << "_share=" << top_share << "%";
    for (int j = 0; j < top_n; ++j)
        oss << "  subj" << idx[j] << "=" << contrib(idx[j]);
    return oss.str();
}


// (E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,n,k,t);
double calc_likelihood(const Eigen::VectorXd & E, const Eigen::MatrixXd & Lambda_D,
                       const Eigen::MatrixXd & Zt, const Eigen::VectorXd & u,
                       const std::vector<int> & off, const std::vector<int> & m,
                       const Eigen::MatrixXd & D, const Eigen::MatrixXd & threshold,
                       const std::vector<Eigen::VectorXi>& map_idxs_kt,
                       int n, int k, int t)
{
    const int q = 2*k;
    double ell = 0.0;
    Eigen::VectorXd EInv = E.array().inverse();

    Eigen::MatrixXd Zti(q,k*t), ZE(q,k*t), Wi(q,q);
    Eigen::VectorXd EtInv(k*t), s(q), Eu(k*t);

    for(int i = 0; i < n; ++i)
    {
        int kt = m[i];
        if(kt == 0) continue;

        auto Zti_view = Zti.leftCols(kt);
        auto EtInv_view = EtInv.head(kt);
        auto ui_view = u.segment(off[i],kt);
        auto ZE_view = ZE.leftCols(kt);
        auto Eu_view = Eu.head(kt);

        Et_assemble_IP_loc(EInv,map_idxs_kt[i],EtInv_view,t);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);

        ZE_view.noalias() = Zti_view * EtInv_view.cwiseSqrt().asDiagonal();
        Wi = Eigen::MatrixXd::Identity(q,q);
        Wi.noalias() += Lambda_D.transpose() * (ZE_view * ZE_view.transpose()) * Lambda_D;

        Eigen::LLT<Eigen::MatrixXd> llt(Wi);
        if (llt.info() != Eigen::Success) return -std::numeric_limits<double>::infinity();

        const double logdetE = -EtInv_view.array().log().sum();
        const Eigen::MatrixXd L = llt.matrixL();
        const double logdetW = 2.0* L.diagonal().array().log().sum();

        Eu_view.noalias() = EtInv_view.cwiseProduct(ui_view);                    // E_i^{-1} u_i
        s.noalias()  = Lambda_D.transpose() * (Zti_view * Eu_view);
        const double quad  = ui_view.dot(Eu_view) - s.dot(llt.solve(s));

        ell -= 0.5 * (logdetE + logdetW + quad);
    }

    ell -= D.cwiseAbs().cwiseProduct(threshold).sum();   // sum_{k!=l} Psi_kl |D_kl|
    return ell;
}

void eigen_clip_IP(Eigen::MatrixXd & D, double cutoff=0.00000001)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5*(D + D.transpose()));
    Eigen::VectorXd w = es.eigenvalues().cwiseMax(cutoff);
    D = es.eigenvectors() * w.asDiagonal() * es.eigenvectors().transpose();
}

// alpha_max: caps the overshoot phase below (see comment there). Both
// alpha_min and alpha_max only control how thoroughly this ONE fixed-Psi
// penalized likelihood gets searched around D_tmp -- neither ever touches
// threshold/Psi itself, so the monotonicity guarantee (the accepted D
// always has likelihood >= likelihood_old, under the SAME objective) holds
// regardless of how the search space is widened.
double EnsureLikelihoodIncrease(const Eigen::MatrixXd & X, const Eigen::VectorXd & y,
                                const Eigen::MatrixXd & Zt,
                                const Eigen::VectorXd & beta,
                                const Eigen::VectorXd & E,
                                const std::vector<Eigen::VectorXi> & map_idxs_kt,
                                const std::vector<int> & off,
                                const std::vector<int> & m,
                                Eigen::MatrixXd & D, // already eigen-clipped
                                const Eigen::MatrixXd & D_old,
                                Eigen::MatrixXd & threshold,
                                const double likelihood_old,
                                double & likelihood,
                                int n, int k, int t,
                                double alpha_min = 1.0/32.0,
                                double alpha_max = 8.0)
{
    Eigen::LLT<Eigen::MatrixXd> lltD(D);
    if (!threshold.diagonal().isZero(1e-12))
        Rcpp::stop("Psi must have a zero diagonal");

    if (lltD.info() != Eigen::Success)
        Rcpp::stop("Cholesky of D failed");
    Eigen::MatrixXd Lambda_D = lltD.matrixL();
    Eigen::VectorXd u = y - X * beta;

    likelihood = calc_likelihood(E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,n,k,t);

    Eigen::MatrixXd D_tmp = D;   // the M-step's full-strength (alpha=1) candidate

    // Phase 1 (shrink): alpha in (alpha_min, 1], blending BACK toward D_old.
    // Unchanged from before.
    double alpha = 1.0/2.0;
    while(likelihood_old > likelihood && alpha > alpha_min)
    {
        D = (1-alpha) * D_old + alpha * D_tmp;
        Eigen::LLT<Eigen::MatrixXd> lltA(D);
        if (lltA.info() != Eigen::Success) { alpha = alpha/2.0; continue; }
        Lambda_D = lltA.matrixL();
        likelihood = calc_likelihood(E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,n,k,t);
        alpha = alpha/2.0;
    }
    if (likelihood_old <= likelihood) return(2*alpha);

    // Phase 2 (overshoot): alpha in (1, alpha_max], extrapolating PAST
    // D_tmp, further in the same direction the M-step already committed to
    // (D = D_tmp + (alpha-1)*(D_tmp - D_old) for alpha>1). Soft-thresholding
    // is itself a damped/partial move -- if the M-step's direction is right
    // but one application of it isn't enough to actually clear the
    // likelihood bar, shrinking back toward D_old (phase 1) can never find
    // that; only pushing further along the SAME direction can. theta/Psi
    // never changes here, so this is purely a more thorough search of the
    // one fixed objective phase 1 already failed to improve on.
    double alpha_over = 2.0;
    while (likelihood_old > likelihood && alpha_over <= alpha_max)
    {
        D = (1-alpha_over) * D_old + alpha_over * D_tmp;
        Eigen::LLT<Eigen::MatrixXd> lltA(D);
        if (lltA.info() != Eigen::Success) { alpha_over *= 2.0; continue; }
        Lambda_D = lltA.matrixL();
        likelihood = calc_likelihood(E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,n,k,t);
        alpha_over *= 2.0;
    }
    if (likelihood_old <= likelihood) return(alpha_over/2.0);

    // Neither shrinking toward D_old nor overshooting past D_tmp found an
    // improving point under the fixed Psi -- fully revert.
    D = D_old;
    Lambda_D = D.llt().matrixL();
    likelihood = calc_likelihood(E, Lambda_D, Zt, u, off, m, D, threshold, map_idxs_kt, n, k, t);
    return(0);
}

Eigen::VectorXd Zbcalc(const Eigen::MatrixXd & Zt,
                       const Eigen::VectorXd & b,
                       const std::vector<Eigen::VectorXi> & map_idxs_kt,
                       int n, int k, int t, int nkt)
{
    Eigen::VectorXd Zb = Eigen::VectorXd::Zero(nkt);
    Eigen::MatrixXd Zti(2*k,k*t);
    int cnt = 0;
    for(int i = 0; i < n; ++i)
    {
        int kt = map_idxs_kt[i].sum();
        if(kt == 0) continue;
        auto Zti_view = Zti.leftCols(kt);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);
        Zb.segment(cnt,kt) = Zti_view.transpose() * b;
        cnt += kt;
    }
    return(Zb);
}



void calc_b(const Eigen::MatrixXd & X,
            const Eigen::VectorXd & r0,
            const Eigen::MatrixXd & Zt,
            const Eigen::MatrixXd & Lambda_D,
            const Eigen::VectorXd & E,
            Eigen::VectorXd & b,
            const std::vector<Eigen::VectorXi> & map_idxs_kt,
            int n, int k, int t, int nkt)
{
    int q = 2*k;
    Eigen::MatrixXd ZEEZ = Eigen::MatrixXd::Zero(q,q);
    //Eigen::MatrixXd DZETE = Eigen::MatrixXd::Zero(q,nkt);
    Eigen::VectorXd DZETEr0 = Eigen::VectorXd::Zero(q);
    Eigen::VectorXd EInv = E.array().inverse(); //E.inverse();
    Eigen::MatrixXd Zti(q,k*t), EZt(q,k*t);
    Eigen::VectorXd EtInvr0(k*t), ZiEtInvr0(q),EtInv(k*t);
    int cnt = 0;
    for(int i=0;i<n;++i)
    {
        int kt = map_idxs_kt[i].sum();
        if(kt == 0) continue;
        auto Zti_view = Zti.leftCols(kt);
        auto EtInv_view = EtInv.head(kt);

        Et_assemble_IP_loc(EInv,map_idxs_kt[i],EtInv_view,t);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);

        Eigen::RowVectorXd EInvRow = EtInv_view.transpose();
        EZt = Zti_view* EInvRow.asDiagonal();
        ZEEZ.noalias() += EZt * EZt.transpose();

        // 4. Vectorized square and multiply (No dense matrix math)
        EtInvr0 = EInvRow.array().square().transpose() * r0.segment(cnt, kt).array(); // kt x 1 vector

        ZiEtInvr0.noalias() = Zti_view * EtInvr0; // 2k x 1 vector
        DZETEr0.noalias() += Lambda_D.transpose() * ZiEtInvr0; // 2k x 1 vector
        cnt += kt;
    }

    Eigen::MatrixXd DtZEEZD = Eigen::MatrixXd::Identity(q,q);
    DtZEEZD.noalias() += Lambda_D.transpose() * ZEEZ * Lambda_D; // 2k x 2k matrix
    Eigen::MatrixXd DtZEEZDDZETEr0 = DtZEEZD.llt().solve(DZETEr0); // 2k x 1 vector
    b = Lambda_D.transpose() * DtZEEZDDZETEr0; // 2k x 1 vector
}

void estimate_beta(const Eigen::MatrixXd & X,
                    const Eigen::VectorXd & y,
                    const Eigen::MatrixXd & Zt,
                    const Eigen::MatrixXd & Lambda_D,
                    const Eigen::VectorXd & E,
                    const std::vector<Eigen::VectorXi> & map_idxs_kt,
                    Eigen::VectorXd & beta,
                    int n, int k, int t)
{
    const int q = 2*k;
    const int p = X.cols();
    Eigen::VectorXd EInv = E.array().inverse();

    Eigen::MatrixXd XVX = Eigen::MatrixXd::Zero(p,p);
    Eigen::VectorXd XVy = Eigen::VectorXd::Zero(p);

    Eigen::MatrixXd Zti(q,k*t);
    Eigen::VectorXd EtInv(k*t);
    int cnt = 0;

    for(int i = 0; i < n; ++i)
    {
        int kt = map_idxs_kt[i].sum();
        if(kt == 0) continue;

        auto Zti_view = Zti.leftCols(kt);
        auto EtInv_view = EtInv.head(kt);
        auto Xi = X.block(cnt, 0, kt, p);
        auto yi = y.segment(cnt, kt);

        Et_assemble_IP_loc(EInv,map_idxs_kt[i],EtInv_view,t);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);

        // U = Z_i * Lambda_D  (kt x q); U_tilde = E_i^{-1} * U
        Eigen::MatrixXd U = Zti_view.transpose() * Lambda_D;
        Eigen::MatrixXd U_tilde = EtInv_view.asDiagonal() * U;

        // Accumulate the base E^-1 terms
        Eigen::MatrixXd Xi_tilde = EtInv_view.asDiagonal() * Xi;
        Eigen::VectorXd yi_tilde = EtInv_view.cwiseProduct(yi);
        XVX.noalias() += Xi.transpose() * Xi_tilde;
        XVy.noalias() += Xi.transpose() * yi_tilde;

        // Inner matrix Wi = I + Lambda_D' * Z' * E^-1 * Z * Lambda_D  (q x q)
        Eigen::MatrixXd Wi = Eigen::MatrixXd::Identity(q,q);
        Wi.noalias() += U.transpose() * U_tilde;

        // Inner Woodbury components
        Eigen::MatrixXd UiX = U_tilde.transpose() * Xi;
        Eigen::VectorXd Uiy = U_tilde.transpose() * yi;

        // Fast q x q decomposition
        Eigen::LLT<Eigen::MatrixXd> llt_Wi(Wi);
        if(llt_Wi.info() == Eigen::Success)
        {
            XVX.noalias() -= UiX.transpose() * llt_Wi.solve(UiX);
            XVy.noalias() -= UiX.transpose() * llt_Wi.solve(Uiy);
        }
        else
        {
            Eigen::MatrixXd Wi_inv = Wi.completeOrthogonalDecomposition().pseudoInverse();
            XVX.noalias() -= UiX.transpose() * Wi_inv * UiX;
            XVy.noalias() -= UiX.transpose() * Wi_inv * Uiy;
        }

        cnt += kt;
    }
    // Ensure XVX is symmetric
    XVX = 0.5 * (XVX + XVX.transpose()).eval();
    // Final beta solve outside the loop
    Eigen::LDLT<Eigen::MatrixXd> ldlt_XVX(XVX);
    if(ldlt_XVX.info() == Eigen::Success)
    {
        beta = ldlt_XVX.solve(XVy);
    }
    else
    {
        beta = XVX.completeOrthogonalDecomposition().pseudoInverse() * XVy;
    }
}

// Core E-step Woodbury computation, restricted to whichever subjects are
// flagged in `include` (length n). B_hat is averaged over only the included
// subjects; b_hat holds each included subject's E[b_i|data] in row i (rows
// for excluded subjects are left zero). r_out/post_var_out are filled only
// for included subjects' segments.
//
// Shared by e_step (include = everyone) and a2_threshold_D's per-fold
// train/test recomputation of B and b, so both use identical math.
void e_step_core(const Eigen::MatrixXd & Zt,
                 const Eigen::MatrixXd & Lambda_D,
                 const Eigen::VectorXd & E,
                 const Eigen::VectorXd & r0,
                 const std::vector<int> & off,
                 const std::vector<int> & m,
                 const std::vector<Eigen::VectorXi> & map_idxs_kt,
                 const std::vector<char> & include,
                 Eigen::MatrixXd & B_hat,
                 Eigen::MatrixXd & b_hat,
                 Eigen::VectorXd & r_out,
                 Eigen::VectorXd & post_var_out,
                 int n, int k, int t, int nkt)
{
    int q = 2*k;
    Eigen::VectorXd EInv = E.array().inverse();
    B_hat = Eigen::MatrixXd::Zero(q,q);
    b_hat = Eigen::MatrixXd::Zero(n,q);
    r_out = Eigen::VectorXd::Zero(nkt);
    post_var_out = Eigen::VectorXd::Zero(nkt);
    Eigen::MatrixXd Zti(q,k*t), ZE(q,k*t), Wi(q,q), Ui(q,q), UiZti(q,k*t);
    Eigen::VectorXd EtInv(k*t);

    int n_included = 0;
    for(int i = 0; i < n; ++i)
    {
        if (!include[i]) continue;
        ++n_included;

        int kt = m[i];
        if(kt == 0) continue;

        auto Zti_view = Zti.leftCols(kt);
        auto EtInv_view = EtInv.head(kt);
        auto ui_view = r0.segment(off[i],kt);
        auto ZE_view = ZE.leftCols(kt);

        Et_assemble_IP_loc(EInv,map_idxs_kt[i],EtInv_view,t);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);

        ZE_view.noalias() = Zti_view * EtInv_view.cwiseSqrt().asDiagonal();
        Wi = Eigen::MatrixXd::Identity(q,q);
        Wi.noalias() += Lambda_D.transpose() * (ZE_view * ZE_view.transpose()) * Lambda_D;

        Eigen::LLT<Eigen::MatrixXd> llt(Wi);
        if (llt.info() != Eigen::Success) continue; // skip this subject on failure

        Ui = Lambda_D * llt.solve(Lambda_D.transpose());

        // g = Z_i^T E_i^{-1} r_i  (q-length); bi = E[b_i | data] = Ui * g
        Eigen::VectorXd g = Zti_view * EtInv_view.cwiseProduct(ui_view);
        Eigen::VectorXd bi = Ui * g;

        B_hat += Ui + bi * bi.transpose();
        b_hat.row(i) = bi.transpose();
        r_out.segment(off[i],kt) = ui_view - Zti_view.transpose() * bi;

        // (Z_i U_i Z_i^T)_{jj} for each observed slot j of subject i --
        // the posterior variance of the random-effect prediction, needed by
        // the M-step for E on top of the squared residual.
        auto UiZti_view = UiZti.leftCols(kt);
        UiZti_view.noalias() = Ui * Zti_view;
        post_var_out.segment(off[i],kt) = Zti_view.cwiseProduct(UiZti_view).colwise().sum().transpose();
    }
    if (n_included > 0) B_hat = B_hat / n_included;
}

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
            int n, int k, int t, int nkt)
{
    std::vector<char> include(n, 1);
    e_step_core(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,include,
                B_hat,b_hat,r_out,post_var_out,n,k,t,nkt);
}

void estimate_E(const Eigen::MatrixXd & X,
                const Eigen::VectorXd & r,
                const Eigen::VectorXd & post_var,
                const std::vector<Eigen::VectorXi> & map_idxs_kt,
                Eigen::VectorXd & Lambda_E,
                int n, int k, int t,
                bool b1_b2=true)
{
    // r is the residual already net of the predicted random-effect
    // contribution (r0 - Z*b_hat), and post_var is (Z_i U_i Z_i^T)_{jj},
    // both as computed by e_step (r_out / post_var_out).
    //
    // M-step for E (man/algos.tex, "M-step for E"):
    //   s_j = (1/N) sum_i [ r_{E,ij}^2 + (Z_i U_i Z_i^T)_{jj} ],  j = 1..KT
    //   Ehat = diag( A(A^T A)^{-1} A^T s )   (pool within protein)
    // No mean-centering: the model already implies E[r_{E,i}] = 0, so the
    // per-slot second moment (not the sample variance) is the right target.
    Eigen::VectorXd sum_sq = Eigen::VectorXd::Zero(k);
    Eigen::VectorXi counts = Eigen::VectorXi::Zero(k);
    int current = 0;
    for(int i=0; i<n; ++i)
    {
        const Eigen::VectorXi & map_idxs = map_idxs_kt[i];
        for(int j=0; j<k; ++j)
        {
            for(int l=0; l<t; ++l)
            {
                if(map_idxs(j*t+l))
                {
                    double val = r(current);
                    sum_sq(j) += val*val + post_var(current);
                    counts(j)++;
                    ++current;
                }
            }
        }
    }
    Eigen::ArrayXd s = sum_sq.array() / counts.array().cast<double>();

    // Update Lambda_E (standard deviation)
    Lambda_E = s.max(1e-4).sqrt();
}


// Grid bounds for the delta (lambda) cross-validation search in a2_threshold_D.
//
// theta_kl calibrates the threshold to Var(B_hat_kl), the SAMPLING variance
// of the statistic actually being thresholded -- not to Var(b_k*b_l), the
// population variance of the true (latent) cross-products. Those are
// different targets: B_hat_kl = (1/N) sum_i [b_hat_ik*b_hat_il + U_i(k,l)],
// and since U_i doesn't depend on y_i (it's a function of the model/design
// only, e-step's Woodbury update), it contributes no sampling variance:
//   Var(B_hat_kl) = Var((1/N_kl) sum_i [b_hat_ik*b_hat_il + U_i(k,l)])
//                 = (1/N_kl) * Var_i(b_hat_ik*b_hat_il)
// (N_kl = the number of subjects with data for both k and l -- same count
// already used below for the mean/variance itself). theta_kl is built as
// this quantity DIRECTLY, i.e. theta_kl = sqrt(Var(B_hat_kl)), an actual
// standard error for B_hat_kl -- not just sqrt(Var_i(b_hat_ik*b_hat_il))
// (which is N_kl times too large: that's the per-SUBJECT spread, not the
// spread of the per-entry AVERAGE B_hat_kl actually being thresholded).
// Getting this factor right matters for consistency as N grows: without it,
// theta_kl doesn't shrink with N at all, so delta (chosen via CV from a
// grid built around |B_kl|/theta_kl) has to silently absorb the missing
// 1/sqrt(N_kl) scaling on its own -- fine when CV's grid happens to bracket
// the right range, but a source of exactly the mis-scaling problems seen at
// large N, q (e.g. the earlier need for an ad hoc floor on delta's grid).
// No +U_i(k,l) correction to each term, and no posterior-variance ("within")
// term added on top, either: both would instead target Var(b_k*b_l) (the
// complete-data variance, as if b_i itself were observed), which is a FIXED
// population quantity that does not shrink with N even as D_kl -> 0 --
// systematically overstating the noise B_hat_kl actually carries, and in
// a way that gets relatively worse (not better) as N grows.
//
// delta_kl = |B_kl| / theta_kl                  (ratio that bounds the search; an
//                                                approximate z-score now that theta_kl is an SE)
//
// `include`: must match whatever subset of subjects actually populated `b`
// (e.g. a fold's include_train). b's rows for excluded subjects are exactly
// zero (e_step_core zero-initializes b_hat and only writes included rows),
// not missing -- without this, those zero rows get counted as real
// zero-valued observations, diluting sum1/sum2 and (now that theta_kl
// divides by its own subject count to become an SE) inflating that count
// too, systematically understating theta_kl for any non-full-data caller.
void a2_thresholdRange(const Eigen::MatrixXd & b, const Eigen::MatrixXd & B,
                       Eigen::ArrayXXd& theta,
                       const std::vector<std::vector<int>> & map_idxs_2k,
                       const std::vector<char> & include,
                       double & lower, double & upper)
{
    int n = b.rows();
    int p = b.cols();

    Eigen::MatrixXd sum1 = Eigen::MatrixXd::Zero(p,p);
    Eigen::MatrixXd sum2 = Eigen::MatrixXd::Zero(p,p);
    Eigen::MatrixXd counts = Eigen::MatrixXd::Zero(p,p);
    for(int i = 0; i < n; ++i)
    {
        if (!include[i]) continue;
        const std::vector<int>& active = map_idxs_2k[i];
        for(size_t idx1 = 0; idx1 < active.size(); ++idx1)
        {
            int c1 = active[idx1];
            for(size_t idx2 = 0; idx2 <= idx1; ++idx2)
            {
                int c2 = active[idx2];
                double prod = b(i,c1) * b(i,c2);

                sum1(c1,c2) += prod;
                sum2(c1,c2) += prod*prod;
                counts(c1,c2) += 1.0;
            }
        }
    }

    theta = Eigen::ArrayXXd::Zero(p,p);
    for(int i = 0; i < p; ++i) {
        for(int j = 0; j <= i; ++j) {
            if (counts(i,j) > 0.0) {
                double mean = sum1(i,j) / counts(i,j);
                double var_i = std::max(0.0, sum2(i,j) / counts(i,j) - mean*mean);   // Var_i(b_hat_ik*b_hat_il)
                // Prevent NaN from sqrt(negative floating point noise); the
                // extra /counts(i,j) converts that per-subject variance into
                // Var(B_hat_kl) itself -- theta_kl is that variance's SD, an
                // actual standard error for B_hat_kl (see comment above).
                double val = std::sqrt(var_i / counts(i,j));
                theta(i,j) = val;
                if (i != j) theta(j,i) = val;
            }
        }
    }

    Eigen::ArrayXXd safe_theta = (theta == 0.0).select(1e-8, theta);
    Eigen::MatrixXd delta = (B.array() / safe_theta).cwiseAbs().matrix();
    delta.diagonal() = Eigen::VectorXd::Zero(delta.rows());

    upper = delta.maxCoeff();
    lower = (delta.array() <= 0.0).select(std::numeric_limits<double>::max(), delta).minCoeff();
    if (lower == std::numeric_limits<double>::max()) lower = 0.0;
}

void a2_threshold(const Eigen::MatrixXd& abscov, const Eigen::MatrixXd& signcov, double lambda,
               const Eigen::ArrayXXd& theta, Eigen::MatrixXd& sigma_out)
{
    int p = abscov.rows();
    
    // Loop through the matrix without allocating any temporary arrays
    for(int i = 0; i < p; ++i) 
    {
        double diag_diff_i = abscov(i,i) - (theta(i,i) * lambda);
        for(int j = 0; j < p; ++j) 
        {
            double diag_diff_j = abscov(j,j) - (theta(j,j) * lambda);
            // Apply the diagonal mask and threshold in one step
            if (diag_diff_i > 0.0 && diag_diff_j > 0.0) 
            {
                double val = abscov(i, j) - theta(i, j) * lambda;
                sigma_out(i, j) = std::max(0.0, val) * signcov(i, j);
            } 
            else 
            {
                sigma_out(i, j) = 0.0;
            }
        }
        // Psi_kk = 0 (man/algos.tex, AdaptThresh): no shrinkage on the diagonal.
        sigma_out(i, i) = abscov(i, i);
    }
}


// Cross-validated adaptive thresholding of B (man/algos.tex SelectTheta:
// choose delta -- called lambda here -- through cross-validation, scored by
// the Frobenius distance ||D_delta - B_test||_F between the candidate
// (fit on the train folds) and the held-out fold's B_hat, then picked by the
// one-standard-error rule). For each fold, B and b are recomputed from
// scratch on just the train/test subjects via e_step_core, so the same
// Woodbury math backs both the full-data B and every fold's B -- no covCalc
// anywhere in this function.
void a2_threshold_D(const Eigen::MatrixXd & Zt,
                    const Eigen::MatrixXd & Lambda_D,
                    const Eigen::VectorXd & E,
                    const Eigen::VectorXd & r0,
                    const std::vector<int> & off,
                    const std::vector<int> & m,
                    const std::vector<Eigen::VectorXi> & map_idxs_kt,
                    const std::vector<std::vector<int>> & map_idxs_2k,
                    const Eigen::MatrixXd & B,   // full-data B_hat, from e_step
                    const Eigen::MatrixXd & b,   // full-data per-subject b_hat, from e_step
                    Eigen::MatrixXd& sigma,
                    Eigen::ArrayXXd & theta,
                    int n, int k, int t, int nkt,
                    int n_fold=5, int seed=1234, bool timings=false)
{
    auto rng = std::default_random_engine(seed);

    int p = 2*k;

    // Full-data theta + CV grid bounds, both around the given B/b (already
    // computed by the caller's e_step over every subject -- no need to
    // recompute anything).
    std::vector<char> include_all(n, 1);
    double lower = 0.0;
    double upper = 0.0;
    a2_thresholdRange(b, B, theta, map_idxs_2k, include_all, lower, upper);

    // Dynamic Fold Adjustment for Subsets
    int actual_folds = std::min(n_fold, n);

    // Bailing out safely if the subset is extremely small (1 subject)
    if (actual_folds < 2) {
        sigma.resize(p,p);
        a2_threshold(B.cwiseAbs(), B.cwiseSign(), 1.0, theta, sigma);
        return;
    }

    int nParam = 100;
    sigma.setZero(p,p);

    std::vector<double> params(nParam);
    double jump = (upper - lower)/double(nParam);
    double ctr = lower;
    std::generate(params.begin(), params.end(), [&ctr,&jump]{ return ctr+=jump;});

    std::vector<int> part(n);
    std::iota(part.begin(), part.end(), 0);
    std::shuffle(part.begin(),part.end(), rng);
    for (int i=0;i<part.size();++i)
    {
        part[i] = part[i] % actual_folds;
    }

    Eigen::MatrixXd error = Eigen::MatrixXd::Zero(actual_folds,nParam);

    for (int i=0;i<actual_folds; ++i)
    {
        // A. Split subjects into this fold's train/test sets
        std::vector<char> include_train(n), include_test(n);
        for (int s=0;s<n;++s) {
            bool is_test = (part[s] == i);
            include_train[s] = !is_test;
            include_test[s]  = is_test;
        }

        // B. Recompute B on each side of the split, ala e_step, and ALSO
        // refit theta on just the train fold (matching old algo2.cpp's
        // thetaTrain -- see build_cov_and_theta/a2_threshold_D there): theta
        // scales like a standard deviation, so refitting it on the smaller
        // train subset generally makes it larger than the full-data theta,
        // meaning validating candidates against a full-data theta (as this
        // function did before) implicitly under-weights how strong a
        // threshold the fold's own sample size actually supports. Confirmed
        // empirically to close a substantial part of the algo2 vs algo2v2
        // false-positive-rate gap that theta refresh cadence alone didn't.
        Eigen::MatrixXd B_train, b_train, B_test, b_test;
        Eigen::VectorXd r_dummy, pv_dummy;
        e_step_core(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,include_train,
                    B_train,b_train,r_dummy,pv_dummy,n,k,t,nkt);
        e_step_core(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,include_test,
                    B_test,b_test,r_dummy,pv_dummy,n,k,t,nkt);

        Eigen::ArrayXXd theta_train;
        double lower_train_unused = 0.0, upper_train_unused = 0.0;
        a2_thresholdRange(b_train, B_train, theta_train, map_idxs_2k, include_train, lower_train_unused, upper_train_unused);

        // C. OpenMP Loop
        std::vector<Eigen::MatrixXd> local_sigmas(nParam, Eigen::MatrixXd::Zero(p, p));
        Eigen::MatrixXd B_train_abs = B_train.cwiseAbs();
        Eigen::MatrixXd B_train_sign = B_train.cwiseSign();

        #pragma omp parallel for
        for(int j=0;j<nParam;++j)
        {
            a2_threshold(B_train_abs,B_train_sign,params[j],theta_train,local_sigmas[j]);

            // Frobenius distance between this candidate thresholded
            // covariance (fit on the train folds) and the held-out fold's
            // B_hat. Needs no positive-definiteness of the candidate; a
            // non-finite result is penalized heavily (but kept finite so it
            // doesn't break the column mean) instead of ever being selected.
            double frob = (local_sigmas[j] - B_test).norm();
            error(i,j) = std::isfinite(frob) ? frob
                                             : std::numeric_limits<double>::max() / 10000.0;
        }
    }
    Eigen::Index minIndex;
    Eigen::VectorXd col_mean = error.colwise().mean();
    col_mean.minCoeff(&minIndex);

    // One-standard-error rule (Hastie/Tibshirani/Friedman): rather than the
    // raw argmin, pick the LARGEST (most-regularizing) lambda whose mean CV
    // error is still within one standard error of the minimum. Diagnosed
    // empirically: with only n_fold folds to average over, the CV error
    // curve here is often very flat near its minimum (case in point: mean
    // error changed <1% across a >2x range of lambda), so the raw argmin is
    // frequently just noise-driven within that flat region rather than a
    // real signal -- confirmed by checking what lambda a 1-SE selection
    // would have picked instead, consistently 2-3x larger. Preferring the
    // most-regularized point that's statistically indistinguishable from
    // the minimum is the standard remedy for exactly this situation.
    double min_mean = col_mean(minIndex);
    double sd_at_min = std::sqrt((error.col(minIndex).array() - error.col(minIndex).mean()).square().sum()
                                  / std::max(1, actual_folds - 1));
    double se_at_min = sd_at_min / std::sqrt(double(actual_folds));
    Eigen::Index selIndex = minIndex;
    for (Eigen::Index j = nParam - 1; j >= 0; --j)
    {
        if (col_mean(j) <= min_mean + se_at_min) { selIndex = j; break; }
    }

    a2_threshold(B.cwiseAbs(),B.cwiseSign(),params[selIndex],theta,sigma);
    theta = params[selIndex] * theta;
}

// AdaptThresh's soft-threshold step (man/algos.tex, Algorithm AdaptThresh,
// everything after the "if s == n0" adaptive-weight block -- that block is
// a2_threshold_D above, which only (re)selects theta; this is the part that
// actually turns (B_hat, theta) into the new D, and runs on EVERY call,
// burn-in or not).
//
// Apply theta at its full CV-calibrated strength, unconditionally:
// D = Pi_{>=gamma I}(SoftThreshold(theta, B_hat)). man/algos.tex's
// AdaptThresh frames this as one ISTA/proximal-gradient step at a step size
// L, kept only if it satisfies a majorization bound (with an escalating-L
// search/fallback otherwise) -- that L and its bound check are dropped
// here: theta is already CV-calibrated to be the right strength (that's
// what SelectTheta's cross-validation is for), so there is nothing left for
// a separate per-pass acceptance check to usefully decide.
static Eigen::MatrixXd adapt_thresh_apply(const Eigen::MatrixXd & B_hat,
                                          const Eigen::ArrayXXd & theta,
                                          int q)
{
    double gamma = 1e-8 * B_hat.trace() / q;   // scale-adaptive PSD floor, as elsewhere in this file

    Eigen::MatrixXd D = B_hat;
    eigen_clip_IP(D, gamma);   // starting point: the (PSD-projected) unconstrained MLE

    // theta all-zero (burn-in's "no threshold" passes, and any other Apply
    // call before CV has ever selected a threshold): a2_threshold's
    // SoftThreshold(theta, B_hat) equals B_hat exactly in this case, so
    // skip straight to the already-computed answer.
    if (theta.maxCoeff() <= 0.0) return D;

    Eigen::MatrixXd abscov = B_hat.cwiseAbs();
    Eigen::MatrixXd signcov = B_hat.cwiseSign();

    a2_threshold(abscov, signcov, 1.0, theta, D);

    // eigen_clip_IP is a global spectral operation, so it scatters ~1e-15
    // (and smaller) noise into cells a2_threshold set to exactly 0 -- the
    // returned D would then never be exactly sparse, which any strict
    // zero/sign comparison reads as a dense estimate. Re-zero those cells
    // right after the clip (the perturbation is far below gamma, so
    // PSD-ness is unaffected).
    Eigen::Array<bool, Eigen::Dynamic, Eigen::Dynamic> was_zero = (D.array() == 0.0);
    eigen_clip_IP(D, gamma);
    D = was_zero.select(0.0, D);

    return D;
}

// D-update modes for estimate_D:
//   Apply       -- run adapt_thresh_apply with theta as it currently stands.
//                 Used for every EM pass except the one below -- during
//                 burn-in (theta still all-zero) this is the "no
//                 thresholding" pass; after burn-in (theta frozen by
//                 CvThenApply) it's the regular M-step for D.
//   CvThenApply -- (re)select theta via cross-validation (man/algos.tex
//                 AdaptThresh's "if s == n0" block) first, then also run
//                 adapt_thresh_apply with the freshly selected theta. Used
//                 exactly once, on the final burn-in pass.
enum class DUpdateMode { Apply, CvThenApply };

void estimate_D(const Eigen::VectorXd & r0,
                const Eigen::MatrixXd & Zt,
                const Eigen::VectorXd & E,
                Eigen::MatrixXd & Lambda_D,
                const std::vector<Eigen::VectorXi> & map_idxs_kt,
                const std::vector<std::vector<int>> & map_idxs_2k,
                const std::vector<int> & off,
                const std::vector<int> & m,
                const Eigen::MatrixXd & B_hat, // full-data B_hat, from e_step
                const Eigen::MatrixXd & b_hat, // full-data per-subject b_hat, from e_step
                Eigen::MatrixXd & D,
                Eigen::ArrayXXd & theta,
                int n, int k, int t, int nkt,
                int n_fold=5,
                DUpdateMode mode=DUpdateMode::Apply,
                bool timings=false,
                int seed=1111,
                bool soft=1)
{
    int p = 2*k;
    auto t2 = std::chrono::high_resolution_clock::now();

    if (mode == DUpdateMode::CvThenApply)
    {
        // Only theta is needed out of this -- a2_threshold_D's own `sigma`
        // (the CV-optimal delta applied once at face value) is no longer
        // how D itself gets set; that now always goes through
        // adapt_thresh_apply below (man/algos.tex AdaptThresh: the
        // "if s == n0" block only ever assigns theta, never D).
        Eigen::MatrixXd sigma_unused;
        a2_threshold_D(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,map_idxs_2k,
                       B_hat,b_hat,sigma_unused,theta,n,k,t,nkt,n_fold,seed,timings);
    }

    D = adapt_thresh_apply(B_hat, theta, p);
    auto t3 = std::chrono::high_resolution_clock::now();

    // 2. Attempt Cholesky Decomposition (LLT) directly
    Eigen::LLT<Eigen::MatrixXd> llt(D);
    
    // 3. If it fails (matrix is not Positive Definite), apply an iterative ridge
    if(llt.info() == Eigen::NumericalIssue)
    {
        //Project to Positive Definite Space (Eigenvalue Clipping)
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(D);
        Eigen::VectorXd evals = es.eigenvalues();
        Eigen::MatrixXd evecs = es.eigenvectors();

        bool needs_projection = false;
        // Scale-adaptive floor (man/algos.tex AdaptThresh: Pi_{>=gamma I}(D)),
        // tied to B_hat's average diagonal magnitude rather than a fixed constant.
        double min_variance = 1e-8 * B_hat.trace() / p;

        for(int j = 0; j < evals.size(); ++j) 
        {
            // If the variance is negative or zero, clip it to the minimum
            if(evals(j) < min_variance) 
            {
                evals(j) = min_variance; 
                needs_projection = true;
            }
        }

        // Reconstruct the matrix only if we had to fix it
        if(needs_projection) 
        {
            D = evecs * evals.asDiagonal() * evecs.transpose();
        }
        llt.compute(D);
    }
    
    // 4. We are now guaranteed a valid Lower Triangular matrix
    Lambda_D = llt.matrixL();
    auto t4 = std::chrono::high_resolution_clock::now();
    if(timings)
    {
        double time_threshold    = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double time_bailout    = std::chrono::duration<double, std::milli>(t4 - t3).count();

        Rcpp::Rcout << "threshold:              " << time_threshold << " ms\n";
        Rcpp::Rcout << "bailout & lambda_D:     " << time_bailout << " ms\n";
    }
}

double calc_sigma2(const Eigen::MatrixXd & Zt,
                   const Eigen::MatrixXd & D,
                   const Eigen::VectorXd & E,
                   const std::vector<Eigen::VectorXi> & map_idxs_kt,
                   const Eigen::VectorXd & r0,
                   int n, int k, int t, int p,
                   bool REML=false)
{
    double sigma2 = 0.0;
    Eigen::MatrixXd Lambda_V;
    int nkt = 0;
    Eigen::MatrixXd Zti(2*k,k*t), ZDZit(k*t,k*t), ZiD(k*t,2*k);
    Eigen::VectorXd Et(k*t);
    for(int i=0; i<n;++i)
    {
        int kt = map_idxs_kt[i].sum();
        if (kt == 0) continue;
        auto Zti_view = Zti.leftCols(kt);
        auto Et_view = Et.head(kt);
        Et_assemble_IP_loc(E,map_idxs_kt[i],Et_view,t);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);

        ZiD.resize(kt,2*k);
        ZDZit.resize(kt,kt);
        // broken up for stupid compiler reasons
        ZiD.noalias() = Zti_view.transpose() * D;
        ZDZit.noalias() = ZiD * Zti_view;
        ZDZit.diagonal().array() += Et_view.array();

        Eigen::LDLT<Eigen::MatrixXd> ldlt_V(ZDZit);
        auto r_sub = r0.segment(nkt, kt);
        
        if (ldlt_V.info() == Eigen::Success) {
            sigma2 += r_sub.dot(ldlt_V.solve(r_sub));
        } else {
            // Safe fallback if the matrix collapses
            sigma2 += r_sub.dot(ZDZit.completeOrthogonalDecomposition().pseudoInverse() * r_sub);
        }
        nkt += kt;
    }
    if(REML)
    {
        sigma2 = sigma2 / (nkt- p);
    } else {
        sigma2 = sigma2 / (nkt);
    }
    return(sigma2);
}

int a2_initial_estimates(const Eigen::MatrixXd & X, const Eigen::VectorXd & y,
                       const Eigen::MatrixXd & Zt,
                       const std::vector<Eigen::VectorXi> & map_idxs_kt,
                       Eigen::MatrixXd & Lambda_D, Eigen::MatrixXd & D,
                       Eigen::VectorXd & Lambda_E, Eigen::VectorXd & beta,
                       Eigen::VectorXd & r,
                       int n, int k, int t)
{
    int p = X.cols();
    int q = 2*k;

    // covCalc still wants index lists rather than 0/1 masks
    std::vector<std::vector<int>> map_idxs_kt_list(n);
    for (int i = 0; i < n; ++i)
        for (int s = 0; s < map_idxs_kt[i].size(); ++s)
            if (map_idxs_kt[i](s)) map_idxs_kt_list[i].push_back(s);

    // Manual XtX and Xty to bypass Apple Accelerate crashes
    Eigen::MatrixXd XtX = Eigen::MatrixXd::Zero(p, p);
    Eigen::VectorXd Xty = Eigen::VectorXd::Zero(p);
    
    for(int i=0; i < X.rows(); ++i) {
        for(int c1=0; c1 < p; ++c1) {
            Xty(c1) += X(i, c1) * y(i);
            for(int c2=0; c2 <= c1; ++c2) {
                XtX(c1, c2) += X(i, c1) * X(i, c2);
            }
        }
    }
    
    // Mirror the lower triangle to upper
    for(int c1=0; c1 < p; ++c1) {
        for(int c2=c1+1; c2 < p; ++c2) {
            XtX(c1, c2) = XtX(c2, c1);
        }
    }
    // SAFE SOLVER
    Eigen::LDLT<Eigen::MatrixXd> ldlt_XtX(XtX);
    if(ldlt_XtX.info() == Eigen::Success) {
        beta = ldlt_XtX.solve(Xty);
    } else {
        beta = XtX.completeOrthogonalDecomposition().pseudoInverse() * Xty;
    }
    r = y - X * beta;
    Eigen::MatrixXd R(n,k*t);
    int nkt = 0;
    for(int i = 0; i<n; ++i)
    {
        int kt0 = 0; // Tracks how many valid nodes this specific subject has
        for(int idx : map_idxs_kt_list[i])
        {
            R(i, idx) = r(nkt + kt0);
            kt0++;
        }
        nkt += kt0;
    }
    Eigen::MatrixXd cov_int = Eigen::MatrixXd::Zero(k*t, k*t);
    covCalc(R, map_idxs_kt_list, cov_int, k*t);
    for(int i=0;i<k;++i)
    {
        Lambda_E(i) = (cov_int.diagonal().array()).segment(i*t,t).sqrt().mean() /2;
    }

    cov_int.diagonal() = cov_int.diagonal()/2;

    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(q,q);
    Eigen::MatrixXd ZCZ = Eigen::MatrixXd::Zero(q,q);
    Eigen::MatrixXd Zti(2*k,k*t), cov_sub(k*t,k*t);
    for(int i=0; i<n;++i)
    {
        int kt = map_idxs_kt[i].sum();
        if(kt == 0) continue;
        auto Zti_view = Zti.leftCols(kt);
        Z_assemble_IP_loc(Zt,map_idxs_kt[i],Zti_view);
        B += Zti_view * Zti_view.transpose();
        cov_sub.resize(kt, kt);
        int r_idx = 0;
        for(int ri : map_idxs_kt_list[i]) {
            int c_idx = 0;
            for(int ci : map_idxs_kt_list[i]) {
                cov_sub(r_idx, c_idx) = cov_int(ri, ci);
                c_idx++;
            }
            r_idx++;
        }
        ZCZ += Zti_view * cov_sub * Zti_view.transpose();
    }
    // 1. Solve the first half: M = B^-1 * ZCZ
    Eigen::MatrixXd M = B.ldlt().solve(ZCZ);
    
    // 2. Solve the second half: B * D^T = M^T
    Eigen::MatrixXd D_transpose = B.ldlt().solve(M.transpose());
    
    // 3. Transpose back to get D
    D = D_transpose.transpose();
    Lambda_D = (D + Eigen::MatrixXd::Identity(q,q)).llt().matrixL();
    return nkt;
}


//' Estimate Covariance Matrices and Fixed Effects (C++ Backend)
//'
//' @description A high-performance, OpenMP-enabled C++ backend for iteratively estimating 
//' fixed effects (\code{beta}), random effect covariance (\code{D}), and residual variance (\code{E}) 
//' using block-coordinate descent and cross-validated thresholding.
//'
//' @param X Numeric matrix of fixed effect covariates.
//' @param y Numeric vector of the continuous response variable.
//' @param masterZ Master random effect matrix containing all timepoints used by any subject
//' @param MAP Integer matrix, n x kt describing which node/timepoint combinations each subject has
//' @param n Integer. Number of subjects.
//' @param k Integer. Number of nodes or spatial features.
//' @param t Integer. Number of time points per subject.
//' @param theta Numeric matrix. Initial thresholding parameters for cross-validation.
//' @param max_itr Integer. Maximum number of block-coordinate descent iterations. Default is 250.
//' @param n_burn Integer. Number of burn-in passes to run before the likelihood-checked convergence
//'   loop. No thresholding is applied to D during burn-in -- D is simply the E-step's B_hat -- except
//'   on the LAST burn-in pass, where the adaptive threshold (theta) is selected via cross-validation
//'   once and then frozen for the rest of the algorithm. Because theta is only ever computed on that
//'   final pass, there is nothing to compare pass-to-pass, so \code{n_burn} must be fixed ahead of
//'   time (no early stopping) -- pick it large enough for D to have stabilized under the raw,
//'   unthresholded B_hat updates by the time that last pass runs. Default is 10.
//' @param convergence_cutoff Numeric. Change in error required to declare convergence. Default is 0.0001.
//' @param REML Logical. If TRUE, uses Restricted Maximum Likelihood for variance estimation. Default is FALSE.
//' @param verbose Logical. If TRUE, prints iteration-level errors and matrix updates to the console. Default is FALSE.
//' @param timings Logical. If TRUE, prints millisecond timings for internal C++ functions. Default is FALSE.
//' @param n_fold Integer. Number of folds for the internal cross-validation step. Default is 5.
//' @param custom_theta Logical. If TRUE, bypasses cross-validation and uses the user-provided \code{theta}. Default is FALSE.
//' @param n_threads Integer. Number of OpenMP threads to use. Set to 1 if parallelizing at the R level. Default is 1.
//' @param seed Integer. Random seed for ensuring reproducible cross-validation splits. Default is 1234.
//' @param theta_refresh_period Integer. If > 0 AND \code{max_theta_refreshes} is 0, theta is
//'   re-selected via cross-validation again every \code{theta_refresh_period} passes of the
//'   convergence loop, on a fixed cadence, regardless of whether the loop has actually settled
//'   under the current theta. Default is 0 (disabled). Ignored whenever \code{max_theta_refreshes}
//'   > 0. Each refresh pass re-derives Psi mid-run, so its likelihood isn't comparable to the
//'   previous pass's and is excluded from the \code{convergence_cutoff} check for that one pass
//'   (though it still counts toward \code{max_itr}).
//' @param max_theta_refreshes Integer. If > 0, use phase-based theta refreshing instead of a fixed
//'   cadence: run the EM loop under the current (fixed) theta to its own convergence_cutoff, then
//'   re-select theta once via cross-validation from that phase's converged B_hat, then start a new
//'   phase under the new theta -- repeated up to \code{max_theta_refreshes} times, stopping early
//'   once theta itself stabilizes (see \code{theta_refresh_tol}). This mirrors the Local Linear
//'   Approximation algorithm for folded-concave penalties (Zou & Li 2008; oracle-property results
//'   in Fan, Xue & Zou 2014): re-fitting theta mid-run changes the penalized-likelihood objective,
//'   so there is no single fixed objective being monotonically ascended across the whole run --
//'   monotonicity only holds WITHIN each fixed-theta phase (via EnsureLikelihoodIncrease). What
//'   should stabilize across phases is theta itself, not the likelihood. Default is 0 (disabled,
//'   falls back to \code{theta_refresh_period}'s fixed-cadence behavior if that is set).
//' @param theta_refresh_tol Numeric. Only used when \code{max_theta_refreshes} > 0: a phase-based
//'   refresh round stops early (before using up all \code{max_theta_refreshes} rounds) once theta's
//'   relative change (Frobenius norm of the change over the previous theta's Frobenius norm) from
//'   that refresh falls at or below this tolerance. Default is 0.01.
//'
//' @return A named list containing:
//' \itemize{
//'   \item \code{Sigma}: The final composite covariance matrix.
//'   \item \code{E}: The diagonal residual variance matrix.
//'   \item \code{D}: The thresholded random effects covariance matrix.
//'   \item \code{Lambda_E}: The standard deviation vector of the residuals.
//'   \item \code{beta}: The final fixed-effects coefficient vector.
//'   \item \code{n_iter}: The total number of iterations run.
//'   \item \code{all_err}: Vector of convergence errors across all iterations.
//'   \item \code{converged}: Logical indicating if the algorithm reached \code{convergence_cutoff} before \code{max_itr}.
//'   \item \code{sigma}: The estimated scaling variance parameter.
//'   \item \code{threshold}: The final threshold matrix selected by cross-validation.
//'   \item \code{n_burn_actual}: The number of burn-in passes actually run. Equal to \code{n_burn}
//'     whenever burn-in runs at all (0 if \code{custom_theta} bypassed it) -- burn-in no longer
//'     stops early, since theta is only ever computed once, on the final pass.
//' }
//'
//' @export
// [[Rcpp::export]]
Rcpp::List estimate_DEbeta(const Eigen::Map<Eigen::MatrixXd> X,
                           const Eigen::Map<Eigen::VectorXd> y,
                           const Eigen::Map<Eigen::MatrixXd> masterZ,
                           const Eigen::Map<Eigen::MatrixXi> MAP,
                           int n, int k, int t,
                           Eigen::ArrayXXd theta,
                           int max_itr=250,
                           int n_burn=10,
                           double convergence_cutoff=0.0001,
                           bool REML=false,
                           bool verbose=false,
                           bool timings=false,
                           int n_fold=5,
                           bool custom_theta = false,
                           int n_threads = 1,
                           int seed=1234,
                           int theta_refresh_period=0,
                           int max_theta_refreshes=0,
                           double theta_refresh_tol=0.01
                        )
{
    // Protect C++ from R's NAs
    // TODO: better NA handling?
    if (X.hasNaN() || y.hasNaN() || masterZ.hasNaN()) {
        Rcpp::stop("Input matrix X or vector y contains NA/NaN values. Please remove them before running DCENt.");
    }

    // Lock Eigen to 1 thread permanently 
    Eigen::setNbThreads(1); 
    
    // Control OpenMP dynamically from R!
    #ifdef _OPENMP
        omp_set_num_threads(n_threads);
    #endif

    int p = X.cols();
    Eigen::MatrixXd Lambda_D(2*k,2*k);
    Eigen::MatrixXd D(2*k,2*k);
    Eigen::VectorXd Lambda_E(k);
    Eigen::VectorXd beta(p);
    Eigen::VectorXd r0;

    Eigen::MatrixXd masterZt = masterZ.transpose();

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
    
    int nkt = a2_initial_estimates(X,y,masterZt,map_idxs_kt,Lambda_D,D,Lambda_E,beta,r0,n,k,t);

    // off/m depend only on MAP, not on the current parameter estimates --
    // compute once, reused by every e_step/estimate_D/estimate_beta call below.
    std::vector<int> off(n), m(n);
    {
        int cnt = 0;
        for (int i = 0; i < n; ++i) { m[i] = map_idxs_kt[i].sum(); off[i] = cnt; cnt += m[i]; }
    }

    Eigen::MatrixXd D_prev;
    double sigma2 = 0.0;

    // One CM+E+M pass (estimate_beta, e_step, estimate_D, estimate_E), shared
    // by the burn-in and convergence loops below -- they differ only in
    // which DUpdateMode estimate_D runs under (see its definition above).
    Eigen::MatrixXd B_hat, b_hat;
    Eigen::VectorXd r_out(nkt), post_var(nkt);
    auto cm_e_m_step = [&](DUpdateMode d_mode)
    {
        estimate_beta(X,y,masterZt,Lambda_D,Lambda_E.array().square(),map_idxs_kt,beta,n,k,t);
        r0 = y - X * beta;

        e_step(X,r0,masterZt,Lambda_D,Lambda_E.array().square(),off,m,map_idxs_kt,
               B_hat,b_hat,r_out,post_var,n,k,t,nkt);

        estimate_D(r0,masterZt,Lambda_E.array().square(),Lambda_D,
                   map_idxs_kt,map_idxs_2k,off,m,B_hat,b_hat,D,theta,n,k,t,nkt,
                   n_fold,d_mode,timings,seed,/*soft=*/1);

        estimate_E(X,r_out,post_var,map_idxs_kt,Lambda_E,n,k,t,/*b1_b2=*/true);
    };

    // Burn-in: run n_burn CM+E+M passes with theta left at all-zero (its
    // initial value), so adapt_thresh_apply's SoftThreshold(L*theta, B_hat)
    // reduces to PSD-projected B_hat for every one of them (DUpdateMode::
    // Apply) -- i.e. no thresholding at all -- letting D settle under an
    // unconstrained M-step before any shrinkage is applied. Only on the
    // LAST pass is the adaptive threshold actually selected, via
    // cross-validation (DUpdateMode::CvThenApply, man/algos.tex AdaptThresh's
    // "if s == n0" block) -- that's the theta the rest of the algorithm (the
    // convergence loop below, also DUpdateMode::Apply, now with theta
    // frozen and nonzero) uses from then on. The likelihood is never
    // checked here either way (man/algos.tex: "if s <= n_0 then break" --
    // no monotonicity check during burn-in), and nothing guards against D
    // collapsing toward the zero-variance boundary -- e_step_core's Ui =
    // Lambda_D * Wi^{-1} * Lambda_D^T means once Lambda_D shrinks, the
    // E-step's own evidence for a larger D shrinks with it (a
    // self-reinforcing spiral toward D=0), so it's worth being able to see,
    // per burn-in pass, whether that's happening.
    //
    // Because theta is now computed exactly once (on the last pass), there
    // is nothing to compare pass-to-pass anymore, so n_burn can no longer
    // be stopped early once things "look stable" -- it must be fixed ahead
    // of time and run to completion.
    int n_burn_actual = 0;   // stays 0 when custom_theta bypasses burn-in entirely
    if (!custom_theta)
    {
        for (int i = 0; i < n_burn; ++i)
        {
            Rcpp::checkUserInterrupt();
            bool is_last_pass = (i == n_burn - 1);
            cm_e_m_step(is_last_pass ? DUpdateMode::CvThenApply : DUpdateMode::Apply);
            n_burn_actual = i + 1;

            if (verbose)
            {
                double d_norm = D.norm();
                double d_offdiag_norm = (D - Eigen::MatrixXd(D.diagonal().asDiagonal())).norm();
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (D + D.transpose()));
                double d_min_eig = es.eigenvalues().minCoeff();
                // Psi (theta with a zeroed diagonal) isn't assembled into
                // its own variable until after burn-in ends -- build it
                // fresh here each pass. theta is still all-zero on every
                // pass but the last, so this is the unpenalized likelihood
                // until then.
                Eigen::MatrixXd Psi_burn = theta.matrix();
                Psi_burn.diagonal().setZero();
                double likelihood = calc_likelihood(Lambda_E.array().square(),Lambda_D,masterZt,r0,
                                                    off,m,D,Psi_burn,map_idxs_kt,n,k,t);
                auto [mi1, mi2] = min_eig_top2_indices(D);
                Rcpp::Rcout << "burn-in " << (i + 1) << "/" << n_burn
                            << (is_last_pass ? " [threshold selected]" : " [raw, no threshold]")
                            << ": likelihood=" << likelihood
                            << "  ||D||_F=" << d_norm
                            << "  ||D_offdiag||_F=" << d_offdiag_norm
                            << "  min_eig(D)=" << d_min_eig
                            << "  [" << describe_min_eig_direction(D, k) << "]"
                            << "  ||B_hat||_F=" << B_hat.norm()
                            << "  trace(B_hat)=" << B_hat.trace()
                            << "\n    " << describe_pair_contributions(b_hat, mi1, mi2)
                            << "\n";
            }
        }
    }

    // Psi: the adaptive-thresholding penalty used by calc_likelihood /
    // EnsureLikelihoodIncrease. Derived from theta (frozen at whatever the
    // burn-in loop's final pass selected) with a zeroed diagonal, per
    // AdaptThresh's Psi_kk = 0. estimate_D's Apply mode leaves theta
    // untouched, so Psi is fixed for the whole convergence loop below.
    Eigen::MatrixXd Psi = theta.matrix();
    Psi.diagonal().setZero();

    double likelihood = -std::numeric_limits<double>::infinity();
    double prev_likelihood;
    int n_itr = 0;
    std::vector<double> all_err;
    all_err.reserve(max_itr);

    // Convergence loop. Two refresh strategies share this structure (see
    // max_theta_refreshes's roxygen doc above for the theory): a fixed-cadence
    // refresh (theta_refresh_period, legacy/experimental) is checked pass by
    // pass inside the inner loop below; phase-based refreshing
    // (max_theta_refreshes > 0) instead runs the inner loop to ITS OWN
    // convergence, then does one refresh, then repeats -- outer convergence
    // is judged by whether theta itself has stabilized (theta_refresh_tol),
    // not by likelihood, since a refresh changes the objective itself and
    // makes likelihood non-comparable across it either way.
    int outer_refreshes_done = 0;
    for (;;)
    {
        // ---- Inner loop: run under the CURRENT (fixed) theta/Psi until it
        // converges on its own, or a fixed-cadence refresh pass fires. ----
        for (;;)
        {
            // Give control back to R to check for Esc/Ctrl+C
            Rcpp::checkUserInterrupt();
            prev_likelihood = likelihood;
            D_prev = D;

            // Experimental (theta_refresh_period, ignored if
            // max_theta_refreshes > 0): periodically re-select theta via CV
            // on a fixed cadence instead of leaving it frozen, mirroring
            // algo2.cpp's old "recompute every 5th iteration" behavior. On a
            // refresh pass, Psi itself changes -- prev_likelihood was
            // computed under the OLD Psi, so it isn't a meaningful baseline,
            // and there's nothing to backtrack against (EnsureLikelihoodIncrease's
            // guarantee is relative to one FIXED Psi): accept this pass's D
            // directly, same as burn-in does, and reprice likelihood under
            // the new Psi so the NEXT pass's comparison is apples to apples.
            bool refreshing_theta = max_theta_refreshes <= 0 && theta_refresh_period > 0 &&
                                    (n_itr + 1) % theta_refresh_period == 0;

            cm_e_m_step(refreshing_theta ? DUpdateMode::CvThenApply : DUpdateMode::Apply);

            double alpha = 1.0;
            if (refreshing_theta)
            {
                Psi = theta.matrix();
                Psi.diagonal().setZero();
                Lambda_D = D.llt().matrixL();
                likelihood = calc_likelihood(Lambda_E.array().square(),Lambda_D,masterZt,r0,
                                             off,m,D,Psi,map_idxs_kt,n,k,t);
            }
            else
            {
                // Monotonicity check: backtrack D toward D_prev if needed so the
                // penalised observed-data log-likelihood doesn't decrease.
                double new_likelihood;
                alpha = EnsureLikelihoodIncrease(X,y,masterZt,beta,Lambda_E.array().square(),
                                                 map_idxs_kt,off,m,D,D_prev,Psi,
                                                 prev_likelihood,new_likelihood,n,k,t);
                likelihood = new_likelihood;
                Lambda_D = D.llt().matrixL();
            }

            double err = likelihood - prev_likelihood;
            all_err.push_back(err);
            n_itr++;

            if(verbose)
            {
                double d_norm = D.norm();
                double d_offdiag_norm = (D - Eigen::MatrixXd(D.diagonal().asDiagonal())).norm();
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (D + D.transpose()));
                double d_min_eig = es.eigenvalues().minCoeff();
                auto [mi1, mi2] = min_eig_top2_indices(D);
                Rcpp::Rcout << "iteration " << n_itr << (refreshing_theta ? " [theta refreshed]" : "")
                            << ": likelihood=" << likelihood
                            << "  gain=" << err << "  alpha=" << alpha
                            << "  ||D||_F=" << d_norm
                            << "  ||D_offdiag||_F=" << d_offdiag_norm
                            << "  min_eig(D)=" << d_min_eig
                            << "  [" << describe_min_eig_direction(D, k) << "]"
                            << "  ||B_hat||_F=" << B_hat.norm()
                            << "  trace(B_hat)=" << B_hat.trace()
                            << "\n    " << describe_pair_contributions(b_hat, mi1, mi2)
                            << "\n";
            }

            // A refresh pass's err isn't comparable to a normal pass's (the
            // objective itself just changed), so it can't be allowed to
            // trigger the convergence_cutoff stop -- only max_itr can end the
            // loop on that pass.
            if (n_itr >= max_itr) break;
            if (!refreshing_theta && !(err > convergence_cutoff)) break;
        }

        if (n_itr >= max_itr) break;
        if (max_theta_refreshes <= 0) break;   // phase-based refreshing disabled
        if (outer_refreshes_done >= max_theta_refreshes) break;

        // ---- Refresh: one CV re-selection of theta from this phase's
        // converged B_hat, then reprice likelihood under the new Psi so the
        // next phase's inner loop has a valid baseline. ----
        Eigen::ArrayXXd theta_before_refresh = theta;
        Rcpp::checkUserInterrupt();
        D_prev = D;
        cm_e_m_step(DUpdateMode::CvThenApply);
        Psi = theta.matrix();
        Psi.diagonal().setZero();
        Lambda_D = D.llt().matrixL();
        likelihood = calc_likelihood(Lambda_E.array().square(),Lambda_D,masterZt,r0,
                                     off,m,D,Psi,map_idxs_kt,n,k,t);
        all_err.push_back(likelihood - prev_likelihood);
        n_itr++;
        outer_refreshes_done++;

        double theta_before_norm = theta_before_refresh.matrix().norm();
        double theta_rel_change = (theta.matrix() - theta_before_refresh.matrix()).norm() /
                                   std::max(1e-12, theta_before_norm);

        if (verbose)
            Rcpp::Rcout << "  [theta refresh " << outer_refreshes_done << "/" << max_theta_refreshes
                        << "] theta_rel_change=" << theta_rel_change
                        << (theta_rel_change <= theta_refresh_tol ? " [stabilized]" : "") << "\n";

        if (n_itr >= max_itr) break;
        if (theta_rel_change <= theta_refresh_tol) break;   // theta itself has converged
    }

    Eigen::VectorXd E0 = Lambda_E.array().square();
    sigma2 = calc_sigma2(masterZt,D,E0,map_idxs_kt,r0,n,k,t,p,REML);
    D = D * sigma2;
    Lambda_D = Lambda_D * std::sqrt(sigma2); // keep Lambda_D consistent with D
    Eigen::VectorXd E = E0 * sigma2;

    bool converged = false;
    if(n_itr < max_itr) converged = true;

    Eigen::VectorXd Et(k*t);
    for(int j = 0; j < k; ++j) {
        for(int l = 0; l < t; ++l) {
            Et(j * t + l) = E(j);
        }
    }

    Eigen::MatrixXd Sigma = masterZ * D * masterZt;
    Sigma.diagonal().array() += Et.array();
    //Eigen::MatrixXd Sigma(nkt,nkt);
    //calc_ZDZ_plus_E(masterZt,D,E,Sigma,MAP,n,k,t,nkt);
    // TODO: calc_b2/Zbcalc2 were removed; this used to fill b (the per-subject
    // 2k x n BLUP matrix) via calc_b2. Placeholder zero matrix until the
    // replacement (e.g. collecting bi from e_step) is decided.
    Eigen::MatrixXd b = Eigen::MatrixXd::Zero(2*k, n);

    return(Rcpp::List::create(Rcpp::Named("Sigma")=Sigma,
           Rcpp::Named("E") = E,Rcpp::Named("D") = D, 
           Rcpp::Named("Lambda_E") = Lambda_E, 
           Rcpp::Named("Lambda_D") = Lambda_D, 
           Rcpp::Named("beta") = beta, 
           Rcpp::Named("n_iter") = n_itr,
           Rcpp::Named("all_err") = all_err,
           Rcpp::Named("converged") = converged, 
           Rcpp::Named("sigma") = sigma2,
           Rcpp::Named("threshold")=theta,
           Rcpp::Named("MAP")=MAP,
           Rcpp::Named("b") = b,
           Rcpp::Named("n_burn_actual") = n_burn_actual));
}
