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

// The three helpers below evaluate the per-subject Woodbury pieces straight
// off the master design instead of assembling a dense Z_i first. They rely on
// Zt being block-diagonal per node (row pair 2j,2j+1 is nonzero only on node
// j's t columns, as build_map_and_masterZ produces): each observed slot s
// then touches only its own node's two rows, so anything of the form
// Z_i^T E_i^{-1} (.) costs O(observed slots) rather than a dense q x kt
// product.

// A_i = Z_i^T E_i^{-1} Z_i. Block-diagonal with one 2x2 block per node; A
// (q x 2) holds node j's block in rows 2j,2j+1. EInv is length k.
static void ZEZ_blocks(const Eigen::MatrixXd & Zt,
                       const Eigen::VectorXi & mask,
                       const Eigen::VectorXd & EInv,
                       int t,
                       Eigen::MatrixXd & A)
{
    A.setZero();
    for (Eigen::Index s = 0; s < mask.size(); ++s)
    {
        if (!mask(s)) continue;
        const int j = s / t;
        const double z0 = Zt(2*j, s), z1 = Zt(2*j+1, s), w = EInv(j);
        A(2*j,   0) += w * z0 * z0;
        A(2*j,   1) += w * z0 * z1;
        A(2*j+1, 1) += w * z1 * z1;
    }
    for (Eigen::Index r = 0; r < A.rows(); r += 2) A(r+1, 0) = A(r, 1);
}

// Wi = I + Lambda_D^T Z_i^T E_i^{-1} Z_i Lambda_D  (q x q), the inner
// Woodbury matrix shared by calc_likelihood, estimate_beta and e_step_core.
// A (q x 2) and AL (q x q) are caller-provided workspace.
static void calc_Wi(const Eigen::MatrixXd & Zt,
                    const Eigen::VectorXi & mask,
                    const Eigen::VectorXd & EInv,
                    const Eigen::MatrixXd & Lambda_D,
                    int t,
                    Eigen::MatrixXd & A,
                    Eigen::MatrixXd & AL,
                    Eigen::MatrixXd & Wi)
{
    ZEZ_blocks(Zt, mask, EInv, t, A);
    for (Eigen::Index r = 0; r < A.rows(); r += 2)
    {
        AL.row(r)   = A(r,   0) * Lambda_D.row(r) + A(r,   1) * Lambda_D.row(r+1);
        AL.row(r+1) = A(r+1, 0) * Lambda_D.row(r) + A(r+1, 1) * Lambda_D.row(r+1);
    }
    Wi.noalias() = Lambda_D.transpose() * AL;
    Wi.diagonal().array() += 1.0;
}

// G = Z_i^T E_i^{-1} R  (q x c), for R (m_i x c) holding one row per observed
// slot of subject i, in slot order.
static void ZtEinv_times(const Eigen::MatrixXd & Zt,
                         const Eigen::VectorXi & mask,
                         const Eigen::VectorXd & EInv,
                         const Eigen::Ref<const Eigen::MatrixXd> & R,
                         int t,
                         Eigen::Ref<Eigen::MatrixXd> G)
{
    G.setZero();
    Eigen::Index a = 0;
    for (Eigen::Index s = 0; s < mask.size(); ++s)
    {
        if (!mask(s)) continue;
        const int j = s / t;
        const double w = EInv(j);
        G.row(2*j)   += (w * Zt(2*j,   s)) * R.row(a);
        G.row(2*j+1) += (w * Zt(2*j+1, s)) * R.row(a);
        ++a;
    }
}

// Sparse counterpart of ZtEinv_times for the fixed-effect design:
// G = Z_i^T E_i^{-1} X_i (q x p) from subject i's rows of X (off, off+1, ...,
// one per observed slot in slot order). Node j's rows only reach row pair
// 2j,2j+1, so with a design like otu*covariates G has about 2 x (nonzeros
// per row) entries per node instead of being dense. G must already be q x p;
// trip is caller-provided scratch.
static void ZtEinv_times_X(const Eigen::MatrixXd & Zt,
                           const Eigen::VectorXi & mask,
                           const Eigen::VectorXd & EInv,
                           const SpMatRM & X,
                           int off, int t,
                           std::vector<Eigen::Triplet<double>> & trip,
                           SpMat & G)
{
    trip.clear();
    int r = off;
    for (Eigen::Index s = 0; s < mask.size(); ++s)
    {
        if (!mask(s)) continue;
        const int j = s / t;
        const double w = EInv(j);
        const double z0 = w * Zt(2*j, s), z1 = w * Zt(2*j+1, s);
        for (SpMatRM::InnerIterator it(X, r); it; ++it)
        {
            if (z0 != 0.0) trip.emplace_back(2*j,   it.col(), z0 * it.value());
            if (z1 != 0.0) trip.emplace_back(2*j+1, it.col(), z1 * it.value());
        }
        ++r;
    }
    G.setFromTriplets(trip.begin(), trip.end());
}

// Per-thread space for building/factoring one Wi.
struct WoodburyWork
{
    Eigen::MatrixXd A, AL, Wi;
    Eigen::LLT<Eigen::MatrixXd> llt;
    explicit WoodburyWork(int q) : A(q,2), AL(q,q), Wi(q,q) {}
};

// The Cholesky factors of Wi = I + Lambda_D^T Z_i^T E_i^{-1} Z_i Lambda_D,
// one per missingness pattern rather than one per subject: Wi depends on a
// subject only through which slots it has, so subjects sharing a pattern
// share the factor.
//
// The factors are also kept between calls. calc_likelihood, estimate_beta and
// e_step_core each call update() with the (Lambda_D, E) they were handed, and
// update() only refactors when those differ from what it last factored for --
// so the back-to-back estimate_beta/e_step of one CM+E+M pass, the CV folds'
// e_step_core calls, and the previous pass's last likelihood evaluation (same
// accepted D, same E) all share one factorization.
//
// Keeping them costs (#patterns * q^2) doubles, which with all-distinct
// patterns is n * q^2. Above kMaxStoredBytes nothing is kept and factor()
// refactors on demand into the caller's scratch space instead: still once per
// pattern per call, just not shared between calls.
class WoodburyFactors
{
public:
    const SubjectPatterns patterns;

    WoodburyFactors(const Eigen::MatrixXd & Zt,
                    const std::vector<Eigen::VectorXi> & map_idxs_kt,
                    const std::vector<int> & m, int t)
        : patterns(group_patterns(map_idxs_kt, m)),
          Zt_(Zt), masks_(map_idxs_kt), t_(t), q_((int)Zt.rows())
    {
        stored_ = double(patterns.size()) * double(q_) * double(q_) * sizeof(double) <= kMaxStoredBytes;
    }

    const Eigen::VectorXi & mask(int pat) const { return masks_[patterns.rep[pat]]; }

    // Make the factors current for (Lambda_D, EInv).
    void update(const Eigen::MatrixXd & Lambda_D, const Eigen::VectorXd & EInv)
    {
        if (valid_ && Lambda_D_ == Lambda_D && EInv_ == EInv) return;
        Lambda_D_ = Lambda_D;
        EInv_ = EInv;
        valid_ = true;
        if (!stored_) return;

        const int n_pat = patterns.size();
        llt_.resize(n_pat);
        #pragma omp parallel
        {
            WoodburyWork w(q_);
            #pragma omp for schedule(static)
            for (int pt = 0; pt < n_pat; ++pt)
            {
                build_Wi(pt, w);
                llt_[pt].compute(w.Wi);
            }
        }
    }

    // Wi for this pattern, into w.Wi.
    void build_Wi(int pat, WoodburyWork & w) const
    {
        calc_Wi(Zt_, mask(pat), EInv_, Lambda_D_, t_, w.A, w.AL, w.Wi);
    }

    // Cholesky of Wi for this pattern -- check .info() before using it.
    const Eigen::LLT<Eigen::MatrixXd> & factor(int pat, WoodburyWork & w) const
    {
        if (stored_) return llt_[pat];
        build_Wi(pat, w);
        w.llt.compute(w.Wi);
        return w.llt;
    }

private:
    static constexpr double kMaxStoredBytes = 1024.0 * 1024.0 * 1024.0;

    const Eigen::MatrixXd & Zt_;
    const std::vector<Eigen::VectorXi> & masks_;
    int t_, q_;
    bool stored_ = false, valid_ = false;
    Eigen::MatrixXd Lambda_D_;
    Eigen::VectorXd EInv_;
    std::vector<Eigen::LLT<Eigen::MatrixXd>> llt_;
};


static std::string node_slope_label(int c)
{
    std::ostringstream oss;
    oss << "node" << (c / 2) << "." << ((c % 2 == 0) ? "intercept" : "slope");
    return oss.str();
}


// Subjects are processed pattern by pattern (see WoodburyFactors), with the
// patterns split across OpenMP threads. Each thread keeps its own partial sum
// and the partials are added in thread order, so the result is reproducible
// for a given thread count (it can differ in the last bits between thread
// counts).
double calc_likelihood(const Eigen::VectorXd & E, const Eigen::MatrixXd & Lambda_D,
                       const Eigen::MatrixXd & Zt, const Eigen::VectorXd & u,
                       const std::vector<int> & off, const std::vector<int> & m,
                       const Eigen::MatrixXd & D, const Eigen::MatrixXd & threshold,
                       const std::vector<Eigen::VectorXi>& map_idxs_kt,
                       WoodburyFactors & F,
                       int n, int k, int t)
{
    const int q = 2*k;
    Eigen::VectorXd EInv = E.array().inverse();
    F.update(Lambda_D, EInv);

    const int n_pat = F.patterns.size();
    std::vector<double> ell_thr(omp_threads(), 0.0);
    bool failed = false;

    #pragma omp parallel
    {
        WoodburyWork w(q);
        Eigen::VectorXd g(q), s(q);
        double ell_loc = 0.0;
        bool failed_loc = false;

        #pragma omp for schedule(static)
        for(int pt = 0; pt < n_pat; ++pt)
        {
            if (failed_loc) continue;

            const Eigen::LLT<Eigen::MatrixXd> & llt = F.factor(pt, w);
            if (llt.info() != Eigen::Success) { failed_loc = true; continue; }

            const Eigen::VectorXi & mask = F.mask(pt);

            // log|E_i| and log|W_i| are the same for every subject with this pattern
            double logdetE = 0.0;
            for (Eigen::Index sl = 0; sl < mask.size(); ++sl)
                if (mask(sl)) logdetE -= std::log(EInv(sl / t));
            const double logdetW = 2.0 * llt.matrixLLT().diagonal().array().log().sum();

            for (int i : F.patterns.subjects[pt])
            {
                auto ui_view = u.segment(off[i],m[i]);

                // u_i^T E_i^{-1} u_i over subject i's observed slots
                double uEu = 0.0;
                int a = 0;
                for (Eigen::Index sl = 0; sl < mask.size(); ++sl)
                {
                    if (!mask(sl)) continue;
                    uEu += EInv(sl / t) * ui_view(a) * ui_view(a);
                    ++a;
                }

                ZtEinv_times(Zt,mask,EInv,ui_view,t,g);                 // Z_i^T E_i^{-1} u_i
                s.noalias()  = Lambda_D.transpose() * g;
                const double quad  = uEu - s.dot(llt.solve(s));

                ell_loc -= 0.5 * (logdetE + logdetW + quad);
            }
        }

        ell_thr[omp_thread()] = ell_loc;
        if (failed_loc)
        {
            #pragma omp critical
            failed = true;
        }
    }
    if (failed) return -std::numeric_limits<double>::infinity();

    double ell = 0.0;
    for (double v : ell_thr) ell += v;

    // Penalty n * sum_{k!=l} Psi_kl |D_kl|. 
    ell -= n * D.cwiseAbs().cwiseProduct(threshold).sum();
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
//
// u is the current residual y - X*beta, which the caller has just computed.
double EnsureLikelihoodIncrease(const Eigen::VectorXd & u,
                                const Eigen::MatrixXd & Zt,
                                const Eigen::VectorXd & E,
                                const std::vector<Eigen::VectorXi> & map_idxs_kt,
                                const std::vector<int> & off,
                                const std::vector<int> & m,
                                Eigen::MatrixXd & D, // already eigen-clipped
                                const Eigen::MatrixXd & D_old,
                                Eigen::MatrixXd & threshold,
                                const double likelihood_old,
                                double & likelihood,
                                WoodburyFactors & F,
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

    likelihood = calc_likelihood(E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,F,n,k,t);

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
        likelihood = calc_likelihood(E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,F,n,k,t);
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
        likelihood = calc_likelihood(E,Lambda_D,Zt,u,off,m,D,threshold,map_idxs_kt,F,n,k,t);
        alpha_over *= 2.0;
    }
    if (likelihood_old <= likelihood) return(alpha_over/2.0);

    // Neither shrinking toward D_old nor overshooting past D_tmp found an
    // improving point under the fixed Psi -- fully revert.
    D = D_old;
    Lambda_D = D.llt().matrixL();
    likelihood = calc_likelihood(E, Lambda_D, Zt, u, off, m, D, threshold, map_idxs_kt, F, n, k, t);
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

        // Vectorized square and multiply (No dense matrix math)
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

// GLS beta from the Woodbury form of V_i^{-1}:
//   X^T V^{-1} X = sum_i X_i^T E_i^{-1} X_i - sum_i G_i^T M_i G_i
//   X^T V^{-1} y = sum_i X_i^T E_i^{-1} y_i - sum_i G_i^T M_i g_i
// with G_i = Z_i^T E_i^{-1} X_i, g_i = Z_i^T E_i^{-1} y_i and
// M_i = Lambda_D W_i^{-1} Lambda_D^T.
//
// The first sums never touch a subject: E is constant within a node, so
// they are sum_j E_j^{-1} K_j and X^T E^{-1} y from Xd. G_i is built sparse
// from subject i's rows (ZtEinv_times_X). The second sum is done one of two
// ways per pattern, whichever is estimated cheaper for that pattern's size:
//   per subject:  U = Lambda_D^T G_i, then U^T W_i^{-1} U
//                 -- about q^2 p + q p^2 flops per subject (the old route)
//   per pattern:  M = T^T T with T = L_W^{-1} Lambda_D^T, once per pattern
//                 (about 2 q^3), then G_i^T (M G_i)
//                 -- about nnz(G_i) p per subject
// The first wins when p is small next to q; the second when X is wide
// (p of order k times the number of covariates), as with otu*covariate
// designs. Both are the same algebra.
//
// Pattern by pattern, threaded, with per-thread partial sums added in thread
// order -- see calc_likelihood.
void estimate_beta(const FixedDesign & Xd,
                    const Eigen::Ref<const Eigen::VectorXd> & y,
                    const Eigen::MatrixXd & Zt,
                    const Eigen::MatrixXd & Lambda_D,
                    const Eigen::VectorXd & E,
                    const std::vector<int> & off,
                    const std::vector<int> & m,
                    const std::vector<Eigen::VectorXi> & map_idxs_kt,
                    WoodburyFactors & F,
                    Eigen::VectorXd & beta,
                    int n, int k, int t)
{
    const int q = 2*k;
    const int p = Xd.X.cols();
    Eigen::VectorXd EInv = E.array().inverse();
    F.update(Lambda_D, EInv);

    const int n_pat = F.patterns.size();
    const int n_thr = omp_threads();
    std::vector<Eigen::MatrixXd> XVX_thr(n_thr, Eigen::MatrixXd::Zero(p,p));
    std::vector<Eigen::VectorXd> XVy_thr(n_thr, Eigen::VectorXd::Zero(p));

    #pragma omp parallel
    {
        WoodburyWork w(q);
        SpMat G(q,p);
        std::vector<Eigen::Triplet<double>> trip;
        // Sized on first use and reused after that; only the route a
        // pattern takes allocates its q x p buffers.
        Eigen::MatrixXd UiX, WX, MG, T, M, Wi_inv;
        Eigen::VectorXd Gy(q), Uiy(q), Wy(q), My(q);
        Eigen::MatrixXd & XVX = XVX_thr[omp_thread()];
        Eigen::VectorXd & XVy = XVy_thr[omp_thread()];

        #pragma omp for schedule(static)
        for(int pt = 0; pt < n_pat; ++pt)
        {
            const Eigen::VectorXi & mask = F.mask(pt);
            const std::vector<int> & subjects = F.patterns.subjects[pt];

            // Inner matrix Wi = I + Lambda_D' * Z' * E^-1 * Z * Lambda_D  (q x q),
            // factored once for every subject with this pattern
            const Eigen::LLT<Eigen::MatrixXd> & llt_Wi = F.factor(pt, w);
            const bool llt_ok = (llt_Wi.info() == Eigen::Success);
            if (!llt_ok)
            {
                F.build_Wi(pt, w);
                Wi_inv = w.Wi.completeOrthogonalDecomposition().pseudoInverse();
            }

            bool per_pattern = false;
            for (std::size_t s = 0; s < subjects.size(); ++s)
            {
                const int i = subjects[s];
                ZtEinv_times_X(Zt,mask,EInv,Xd.X,off[i],t,trip,G);
                ZtEinv_times(Zt,mask,EInv,y.segment(off[i],m[i]),t,Gy);

                // Route for this pattern, judged on its first subject's G
                // (subjects in a pattern share their slots, so their G have
                // the same layout up to X's own zeros).
                if (s == 0 && llt_ok)
                {
                    const double ns = double(subjects.size()), dq = q, dp = p;
                    const double cost_subject = ns * (dq*dq*dp + dq*dp*dp);
                    const double cost_pattern = 2.0*dq*dq*dq + ns * double(G.nonZeros()) * dp;
                    per_pattern = cost_pattern < cost_subject;
                    if (per_pattern)
                    {
                        T = llt_Wi.matrixL().solve(Lambda_D.transpose());
                        M.noalias() = T.transpose() * T;
                    }
                }

                if (per_pattern)
                {
                    MG.noalias() = M * G;
                    My.noalias() = M * Gy;
                    XVX.noalias() -= G.transpose() * MG;
                    XVy.noalias() -= G.transpose() * My;
                }
                else
                {
                    UiX.noalias() = Lambda_D.transpose() * G;
                    Uiy.noalias() = Lambda_D.transpose() * Gy;

                    // WX = Wi^-1 * UiX, Wy = Wi^-1 * Uiy
                    if(llt_ok)
                    {
                        WX = UiX;
                        Wy = Uiy;
                        llt_Wi.solveInPlace(WX);
                        llt_Wi.solveInPlace(Wy);
                    }
                    else
                    {
                        WX.noalias() = Wi_inv * UiX;
                        Wy.noalias() = Wi_inv * Uiy;
                    }
                    XVX.noalias() -= UiX.transpose() * WX;
                    XVy.noalias() -= UiX.transpose() * Wy;
                }
            }
        }
    }

    // The E^-1 terms, then the per-thread Woodbury corrections
    Eigen::MatrixXd XVX = Eigen::MatrixXd::Zero(p,p);
    Xd.add_XtWX(EInv, XVX);
    Eigen::VectorXd XVy = Xd.XtWv(EInv, y);
    for (int th = 0; th < n_thr; ++th) { XVX += XVX_thr[th]; XVy += XVy_thr[th]; }

    // Ensure XVX is symmetric
    XVX = 0.5 * (XVX + XVX.transpose()).eval();
    beta = solve_normal(XVX, XVy);
}

// Core E-step Woodbury computation, restricted to whichever subjects are
// flagged in `include` (length n). B_hat is averaged over only the included
// subjects; b_hat holds each included subject's E[b_i|data] in row i (rows
// for excluded subjects are left zero). r_out/post_var_out are filled only
// for included subjects' segments.
//
// Shared by e_step (include = everyone) and a2_threshold_D's per-fold
// train/test recomputation of B and b, so both use identical math.
//
// Pattern by pattern, threaded, with per-thread partial sums added in thread
// order -- see calc_likelihood. U_i depends on a subject only through its
// missingness pattern, so it is formed once per pattern (and not at all for
// a pattern with no included subject).
void e_step_core(const Eigen::MatrixXd & Zt,
                 const Eigen::MatrixXd & Lambda_D,
                 const Eigen::VectorXd & E,
                 const Eigen::VectorXd & r0,
                 const std::vector<int> & off,
                 const std::vector<int> & m,
                 const std::vector<Eigen::VectorXi> & map_idxs_kt,
                 const std::vector<char> & include,
                 WoodburyFactors & F,
                 Eigen::MatrixXd & B_hat,
                 Eigen::MatrixXd & b_hat,
                 Eigen::VectorXd & r_out,
                 Eigen::VectorXd & post_var_out,
                 int n, int k, int t, int nkt)
{
    int q = 2*k;
    Eigen::VectorXd EInv = E.array().inverse();
    F.update(Lambda_D, EInv);

    b_hat = Eigen::MatrixXd::Zero(n,q);
    r_out = Eigen::VectorXd::Zero(nkt);
    post_var_out = Eigen::VectorXd::Zero(nkt);

    int n_included = 0;
    for(int i = 0; i < n; ++i) if (include[i]) ++n_included;

    const int n_pat = F.patterns.size();
    const int n_thr = omp_threads();
    std::vector<Eigen::MatrixXd> B_thr(n_thr, Eigen::MatrixXd::Zero(q,q));

    #pragma omp parallel
    {
        WoodburyWork w(q);
        Eigen::MatrixXd Ui(q,q);
        Eigen::VectorXd g(q), bi(q);
        Eigen::MatrixXd & B_loc = B_thr[omp_thread()];

        #pragma omp for schedule(static)
        for(int pt = 0; pt < n_pat; ++pt)
        {
            const std::vector<int> & subjects = F.patterns.subjects[pt];
            int n_in = 0;
            for (int i : subjects) if (include[i]) ++n_in;
            if (n_in == 0) continue;

            const Eigen::LLT<Eigen::MatrixXd> & llt = F.factor(pt, w);
            if (llt.info() != Eigen::Success) continue; // skip these subjects on failure

            Ui = Lambda_D * llt.solve(Lambda_D.transpose());
            B_loc += double(n_in) * Ui;

            const Eigen::VectorXi & mask = F.mask(pt);
            for (int i : subjects)
            {
                if (!include[i]) continue;
                auto ui_view = r0.segment(off[i],m[i]);

                // g = Z_i^T E_i^{-1} r_i  (q-length); bi = E[b_i | data] = Ui * g
                ZtEinv_times(Zt,mask,EInv,ui_view,t,g);
                bi.noalias() = Ui * g;

                B_loc.noalias() += bi * bi.transpose();
                b_hat.row(i) = bi.transpose();

                // Per observed slot s of subject i (node j, design column z_s):
                //   r_out    = r_s - z_s^T b_i[j]
                //   post_var = (Z_i U_i Z_i^T)_{ss} = z_s^T U_i[j,j] z_s -- the
                //     posterior variance of the random-effect prediction, needed by
                //     the M-step for E on top of the squared residual.
                // Both only involve node j's own two entries of b_i / 2x2 block of U_i.
                int a = 0;
                for (Eigen::Index s = 0; s < mask.size(); ++s)
                {
                    if (!mask(s)) continue;
                    const int j = s / t;
                    const double z0 = Zt(2*j, s), z1 = Zt(2*j+1, s);
                    r_out(off[i] + a) = ui_view(a) - (z0 * bi(2*j) + z1 * bi(2*j+1));
                    post_var_out(off[i] + a) = z0 * z0 * Ui(2*j, 2*j)
                                             + z0 * z1 * (Ui(2*j, 2*j+1) + Ui(2*j+1, 2*j))
                                             + z1 * z1 * Ui(2*j+1, 2*j+1);
                    ++a;
                }
            }
        }
    }

    B_hat = Eigen::MatrixXd::Zero(q,q);
    for (int th = 0; th < n_thr; ++th) B_hat += B_thr[th];
    if (n_included > 0) B_hat = B_hat / n_included;
}

void e_step(const Eigen::VectorXd & r0,
            const Eigen::MatrixXd & Zt,
            const Eigen::MatrixXd & Lambda_D,
            const Eigen::VectorXd & E,
            const std::vector<int> & off,
            const std::vector<int> & m,
            const std::vector<Eigen::VectorXi> & map_idxs_kt,
            WoodburyFactors & F,
            Eigen::MatrixXd & B_hat,
            Eigen::MatrixXd & b_hat,
            Eigen::VectorXd & r_out,
            Eigen::VectorXd & post_var_out,
            int n, int k, int t, int nkt)
{
    std::vector<char> include(n, 1);
    e_step_core(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,include,F,
                B_hat,b_hat,r_out,post_var_out,n,k,t,nkt);
}

void estimate_E(const Eigen::VectorXd & r,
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
    // M-step for E:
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
// of the statistic actually being thresholded. 
// B_hat_kl = (1/N) sum_i [b_hat_ik*b_hat_il + U_i(k,l)],
// and since U_i doesn't depend on y_i, it contributes no sampling variance:
//   Var(B_hat_kl) = Var((1/N_kl) sum_i [b_hat_ik*b_hat_il + U_i(k,l)])
//                 = (1/N_kl) * Var_i(b_hat_ik*b_hat_il)
// (N_kl = the number of subjects with data for both k and l). 
// theta_kl is built as this quantity DIRECTLY, i.e. theta_kl = sqrt(Var(B_hat_kl)), 
// an actual standard error for B_hat_kl -- not just sqrt(Var_i(b_hat_ik*b_hat_il))
// (which is N_kl times too large).
// Getting this factor right matters for consistency as N grows: without it,
// theta_kl doesn't shrink with N at all.
//
// delta_kl = |B_kl| / theta_kl                  (ratio that bounds the search; an
//                                                approximate z-score)
//
// `include`: must match whatever subset of subjects actually populated `b`
// (e.g. a fold's include_train). b's rows for excluded subjects are exactly
// zero (e_step_core zero-initializes b_hat and only writes included rows),
// not missing -- without this, those zero rows get counted as real
// zero-valued observations, diluting sum1/sum2 and inflating that count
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

    // Entrywise soft-thresholding (Cai & Liu 2011)
    for(int i = 0; i < p; ++i)
    {
        for(int j = 0; j < p; ++j)
        {
            double val = abscov(i, j) - theta(i, j) * lambda;
            sigma_out(i, j) = std::max(0.0, val) * signcov(i, j);
        }
        // Psi_kk = 0 (man/algos.tex, AdaptThresh): no shrinkage on the diagonal.
        sigma_out(i, i) = abscov(i, i);
    }
}


// Cross-validated adaptive thresholding of B
// choose delta -- called lambda here -- through cross-validation, scored by
// the Frobenius distance ||D_delta - B_test||_F between the candidate
// (fit on the train folds) and the held-out fold's B_hat. 
// For each fold, B and b are recomputed from
// scratch on just the train/test subjects via e_step_core, so the same
// Woodbury math backs both the full-data B and every fold's B
//
// delta_fixed >= 0 skips the CV and thresholds at lambda = delta_fixed * sqrt(log p). 
// theta is already B_hat's standard error (it carries the 1/N_kl, see a2_thresholdRange), 
// so only the sqrt(log p) is added here; the CV's own grid absorbs it. 
// delta_used, if given, receives the lambda actually applied.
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
                    WoodburyFactors & F,
                    Eigen::MatrixXd& sigma,
                    Eigen::ArrayXXd & theta,
                    int n, int k, int t, int nkt,
                    int nParam=100,
                    int n_fold=5, int seed=1234, bool timings=false,
                    bool one_se=false,
                    double delta_fixed=-1.0, double * delta_used=nullptr,
                    bool verbose=false)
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

    if (delta_fixed >= 0.0) {
        const double lambda = delta_fixed * std::sqrt(std::log(double(p)));
        sigma.resize(p,p);
        a2_threshold(B.cwiseAbs(), B.cwiseSign(), lambda, theta, sigma);
        theta = lambda * theta;
        if (delta_used) *delta_used = lambda;
        return;
    }

    // Dynamic Fold Adjustment for Subsets
    int actual_folds = std::min(n_fold, n);

    // Bailing out safely if the subset is extremely small (1 subject)
    if (actual_folds < 2) {
        sigma.resize(p,p);
        a2_threshold(B.cwiseAbs(), B.cwiseSign(), 1.0, theta, sigma);
        if (delta_used) *delta_used = 1.0;
        return;
    }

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
        // Split subjects into this fold's train/test sets
        std::vector<char> include_train(n), include_test(n);
        for (int s=0;s<n;++s) {
            bool is_test = (part[s] == i);
            include_train[s] = !is_test;
            include_test[s]  = is_test;
        }

        // Recompute B on each side of the split, ala e_step, and ALSO
        // refit theta on just the train fold: theta scales
        // like a standard deviation, so refitting it on the smaller
        // train subset generally makes it larger than the full-data theta,
        // meaning validating candidates against a full-data theta  
        // implicitly under-weights how strong a
        // threshold the fold's own sample size actually supports.
        Eigen::MatrixXd B_train, b_train, B_test, b_test;
        Eigen::VectorXd r_dummy, pv_dummy;
        e_step_core(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,include_train,F,
                    B_train,b_train,r_dummy,pv_dummy,n,k,t,nkt);
        e_step_core(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,include_test,F,
                    B_test,b_test,r_dummy,pv_dummy,n,k,t,nkt);

        Eigen::ArrayXXd theta_train;
        double lower_train_unused = 0.0, upper_train_unused = 0.0;
        a2_thresholdRange(b_train, B_train, theta_train, map_idxs_2k, include_train, lower_train_unused, upper_train_unused);

        // OpenMP Loop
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
            // non-finite result is penalized heavily
            double frob = (local_sigmas[j] - B_test).norm();
            error(i,j) = std::isfinite(frob) ? frob
                                             : std::numeric_limits<double>::max() / 10000.0;
        }
    }
    Eigen::Index minIndex;
    Eigen::VectorXd col_mean = error.colwise().mean();
    col_mean.minCoeff(&minIndex);

    // With one_se = false, the raw argmin. Otherwise the
    // one-standard-error rule (Hastie/Tibshirani/Friedman): rather than the
    // raw argmin, pick the LARGEST (most-regularizing) lambda whose mean CV
    // error is still within one standard error of the minimum. Diagnosed
    // empirically: with only n_fold folds to average over, the CV error
    // curve here is often very flat near its minimum, so the raw argmin is
    // frequently just noise-driven within that flat region rather than a
    // real signal -- confirmed by checking what lambda a 1-SE selection
    // would have picked instead, consistently 2-3x larger. Preferring the
    // most-regularized point that's statistically indistinguishable from
    // the minimum is the standard remedy for this situation.
    double min_mean = col_mean(minIndex);
    double sd_at_min = std::sqrt((error.col(minIndex).array() - error.col(minIndex).mean()).square().sum()
                                  / std::max(1, actual_folds - 1));
    double se_at_min = sd_at_min / std::sqrt(double(actual_folds));

    Eigen::Index selIndex = minIndex;
    for (Eigen::Index j = nParam - 1; one_se && j >= 0; --j)
    {
        if (col_mean(j) <= min_mean + se_at_min) { selIndex = j; break; }
    }

    if (verbose)
    {
        // Selected index at the top of the grid means CV zeroed every
        // off-diagonal entry; one_se moving it far from the argmin means the
        // CV curve is flat (see the one-SE comment above).
        Rcpp::Rcout << "  a2_threshold_D: delta grid=[" << lower << ", " << upper << "]"
                    << "  argmin delta=" << params[minIndex] << " (index " << minIndex << "/" << nParam << ")"
                    << "  chosen delta=" << params[selIndex] << " (index " << selIndex << "/" << nParam
                    << (one_se ? ", one-SE rule" : ", argmin") << ")"
                    << "  mean CV error: min=" << min_mean << " (SE " << se_at_min << ")"
                    << ", at chosen=" << col_mean(selIndex)
                    << "  (over " << actual_folds << " folds)\n";
    }

    a2_threshold(B.cwiseAbs(),B.cwiseSign(),params[selIndex],theta,sigma);
    theta = params[selIndex] * theta;
    if (delta_used) *delta_used = params[selIndex];
}

// AdaptThresh's soft-threshold step
// Apply theta at its full CV-calibrated strength, unconditionally:
// D = Pi_{>=gamma I}(SoftThreshold(theta, B_hat))
// S gets the support of SoftThreshold(theta, B_hat) itself (diagonal always
// kept). The PSD projection scatters small values into the thresholded-away
// cells; they are left in place, since exact sparsity is only needed for the
// reported estimate, which the final Dykstra projection onto S provides.
static Eigen::MatrixXd adapt_thresh_apply(const Eigen::MatrixXd & B_hat,
                                          const Eigen::ArrayXXd & theta,
                                          int q,
                                          Eigen::MatrixXi & S,
                                          double gamma = 1e-4)
{
    Eigen::MatrixXd D = B_hat;

    // theta all-zero (burn-in's "no threshold" passes, and any other Apply
    // call before CV has ever selected a threshold): SoftThreshold(theta,
    // B_hat) is B_hat itself.
    if (theta.maxCoeff() > 0.0)
        a2_threshold(B_hat.cwiseAbs(), B_hat.cwiseSign(), 1.0, theta, D);

    S = (D.array() != 0.0).cast<int>().matrix();
    S.diagonal().setOnes();

    eigen_clip_IP(D, gamma);
    return D;
}

// D-update modes for estimate_D:
//   Apply       -- run adapt_thresh_apply with theta as it currently stands.
//                 Used for every EM pass except the one below -- during
//                 burn-in (theta still all-zero) this is the "no
//                 thresholding" pass; after burn-in (theta frozen by
//                 CvThenApply) it's the regular M-step for D.
//   CvThenApply -- (re)select theta via cross-validation first, then also run
//                 adapt_thresh_apply with the freshly selected theta. 
//                 Used on the final burn-in pass.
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
                WoodburyFactors & F,
                Eigen::MatrixXd & D,
                Eigen::MatrixXi & S, // sparsity of thresholded D
                Eigen::ArrayXXd & theta,
                int n, int k, int t, int nkt,
                double gamma = 1e-4,
                int n_params=100,
                int n_fold=5,
                DUpdateMode mode=DUpdateMode::Apply,
                bool timings=false,
                int seed=1111,
                bool soft=1,
                bool one_se=false,
                double delta_fixed=-1.0,           // >= 0: CvThenApply uses this delta instead of CV
                double * delta_used=nullptr,
                bool verbose=false)
{
    int p = 2*k;
    auto t2 = std::chrono::high_resolution_clock::now();


    if (mode == DUpdateMode::CvThenApply)
    {
        // Only theta is needed out of this -- the
        // "if s == n0" block only ever assigns theta, never D.
        Eigen::MatrixXd sigma_unused;
        a2_threshold_D(Zt,Lambda_D,E,r0,off,m,map_idxs_kt,map_idxs_2k,
                       B_hat,b_hat,F,sigma_unused,theta,n,k,t,nkt,n_params,n_fold,seed,timings,one_se,
                       delta_fixed,delta_used,verbose);
    }

    D = adapt_thresh_apply(B_hat, theta, p, S, gamma);
    auto t3 = std::chrono::high_resolution_clock::now();

    // Attempt Cholesky Decomposition (LLT) directly
    Eigen::LLT<Eigen::MatrixXd> llt(D);
    
    // If it fails (matrix is not Positive Definite), apply an iterative ridge
    if(llt.info() == Eigen::NumericalIssue)
    {
        //Project to Positive Definite Space (Eigenvalue Clipping)
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(D);
        Eigen::VectorXd evals = es.eigenvalues();
        Eigen::MatrixXd evecs = es.eigenvectors();

        bool needs_projection = false;
        double min_variance = 1e-8;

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
    
    // We are now guaranteed a valid Lower Triangular matrix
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

// Starting values: algo1's closed-form method-of-moments estimates, without thresholding.
//   beta0 = OLS,  r = y - X beta0.
//   V_hat: pairwise-complete residual second moments (pairwise_sums /
//          omega_from_sums, uncentered, divisor |N_jl| - p/KT).
//   e_k   = (1/(T-2)) tr(V_hat^(kk) - H V_hat^(kk) H): within-subject variance
//          around each node's own line, T-2 = T - rank(H) df.
//   D0    = Pi_{>= gamma I}( Z^+ (V_hat - E_hat) Z^+T ),  Z^+ = (Z^T Z)^{-1} Z^T
//          on the complete master design, gamma = 1e-3
//   Lambda_D = chol(D0), Lambda_E = sqrt(e).
// Z^+ is used directly rather than algo1's 1/T^2 on standardized time, so D0
// is already on the master design's time scale (no unstandardize_D needed).
// Returns the total number of observed slots.
int a2_initial_estimates(const FixedDesign & Xd, const Eigen::VectorXd & y,
                       const Eigen::MatrixXd & Zt,
                       const std::vector<Eigen::VectorXi> & map_idxs_kt,
                       Eigen::MatrixXd & Lambda_D, Eigen::MatrixXd & D,
                       Eigen::VectorXd & Lambda_E, Eigen::VectorXd & beta,
                       Eigen::VectorXd & r,
                       int n, int k, int t)
{
    const int p = Xd.X.cols();
    const int q = 2*k;
    const int kt = k*t;

    // OLS start. X^T X is the unweighted sum of the per-node Gram matrices,
    // so no dense pass over X (and no BLAS call on it) is needed.
    Eigen::MatrixXd XtX = Eigen::MatrixXd::Zero(p, p);
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(k);
    Xd.add_XtWX(ones, XtX);
    Eigen::VectorXd Xty = Xd.XtWv(ones, y);
    beta = solve_normal(XtX, Xty);
    r = y - Xd.X * beta;

    std::vector<int> off(n), m(n);
    int nkt = 0;
    for (int i = 0; i < n; ++i) { m[i] = map_idxs_kt[i].sum(); off[i] = nkt; nkt += m[i]; }

    // E: algo1's projection estimator. The epsilon floor is applied below on
    // a scale-relative level instead of omega_from_sums's absolute one.
    Eigen::MatrixXd SumRR, Ncount, H, V_hat;
    Eigen::VectorXd e;
    const std::vector<char> include(n, 1);
    pairwise_sums(r, off, m, map_idxs_kt, include, SumRR, Ncount, n, kt);
    calc_H(Zt, t, H);
    omega_from_sums(SumRR, Ncount, H, e, V_hat, k, t, p, 0.0);
    const double v_scale = std::max(V_hat.diagonal().mean(), std::numeric_limits<double>::min());
    e = e.array().max(1e-4 * v_scale).matrix();
    Lambda_E = e.array().sqrt().matrix();

    // D: map V_hat - E_hat into random-effect space with Z_+.
    Eigen::MatrixXd M = V_hat;
    for (int j = 0; j < k; ++j)
        M.diagonal().segment(j*t, t).array() -= e(j);
    const Eigen::MatrixXd ZtZ = Zt * Zt.transpose();
    const Eigen::MatrixXd Zplus = ZtZ.ldlt().solve(Zt);     // q x kt
    Eigen::MatrixXd G = Zplus * M * Zplus.transpose();
    G = 0.5 * (G + G.transpose());

    // Scale-relative floor: gamma = 1e-3 * tr(D)/q of the PSD part of G, so
    // the first E-step does not start next to the zero-variance boundary.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
    double tr_pos = es.eigenvalues().cwiseMax(0.0).sum();
    if (!(tr_pos > 0.0)) tr_pos = q * e.mean();   // G has no positive part: fall back to E's scale
    D = project_psd_floor(G, 1e-3 * tr_pos / q);

    Eigen::LLT<Eigen::MatrixXd> llt(D);
    if (llt.info() != Eigen::Success)
        Rcpp::stop("a2_initial_estimates: starting D is not positive definite.");
    Lambda_D = llt.matrixL();
    return nkt;
}


//' Estimate Covariance Matrices and Fixed Effects (C++ Backend)
//'
//' @description A high-performance, OpenMP-enabled C++ backend for iteratively estimating 
//' fixed effects (\code{beta}), random effect covariance (\code{D}), and residual variance (\code{E}) 
//' using block-coordinate descent and cross-validated thresholding.  No thresholding is applied to D until
//'   the LAST burn-in pass, where the adaptive threshold (theta) is selected via cross-validation
//'   once and then frozen for the rest of the algorithm. 
//'
//' @param X Fixed effect design: a numeric matrix or a sparse \code{dgCMatrix} (e.g. from
//'   \code{Matrix::sparse.model.matrix}), one row per observed node/timepoint slot. Either way it is
//'   held sparse internally, so a design with many node-specific interaction columns should be passed
//'   as a \code{dgCMatrix} to avoid ever building it densely in R.
//' @param y Numeric vector of the continuous response variable.
//' @param masterZ Master random effect matrix containing all timepoints used by any subject
//' @param MAP Integer matrix, n x kt describing which node/timepoint combinations each subject has
//' @param n Integer. Number of subjects.
//' @param k Integer. Number of nodes or spatial features.
//' @param t Integer. Number of time points per subject.
//' @param theta Numeric matrix. Initial thresholding parameters for cross-validation.
//' @param max_itr Integer. Maximum number of block-coordinate descent iterations. Default is 250.
//' @param n_burn Integer. Number of burn-in passes to run before the likelihood-checked convergence
//'   loop. Default is 10.
//' @param convergence_cutoff Numeric. Change in error required to declare convergence. Default is 0.0001.
//' @param REML Logical. If TRUE, uses Restricted Maximum Likelihood for variance estimation. Default is FALSE.
//' @param verbose Logical. If TRUE, prints iteration-level errors and matrix updates to the console. Default is FALSE.
//' @param timings Logical. If TRUE, prints millisecond timings for internal C++ functions. Default is FALSE.
//' @param n_params Integer. Number of delta (lambda) values on the cross-validation grid used to choose the threshold. Default is 100.
//' @param n_fold Integer. Number of folds for the internal cross-validation step. Default is 5.
//' @param custom_theta Logical. If TRUE, bypasses cross-validation and uses the user-provided \code{theta}. Default is FALSE.
//'   Cannot be combined with a non-negative \code{delta}.
//' @param n_threads Integer. Number of OpenMP threads to use. Set to 1 if parallelizing at the R level. Default is 1.
//' @param seed Integer. Random seed for ensuring reproducible cross-validation splits. Default is 1234.
//' @param cv_one_se Logical. How cross-validation picks the threshold multiplier: if TRUE, the largest value whose
//'   mean CV error is within one standard error of the minimum (one-standard-error rule); if FALSE, the minimizer.
//'   Default is TRUE.
//' @param delta Double. If non-negative, skips cross-validation and thresholds at this value on the
//'   Cai & Liu (2011) scale: theta is \code{delta * sqrt(log(2k))} times each entry's standard error
//'   (so \code{delta = 2} is their theoretical choice). Burn-in still runs and theta is still set on its
//'   last pass. Negative (the default) chooses delta by cross-validation.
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
//'   \item \code{threshold}: The final threshold matrix selected by cross-validation (or set by \code{delta}).
//'   \item \code{delta}: The delta used, on the same Cai & Liu scale as the \code{delta} argument
//'     (NA if \code{custom_theta} bypassed it).
//'   \item \code{n_burn_actual}: The number of burn-in passes actually run. Equal to \code{n_burn}
//'     whenever burn-in runs at all (0 if \code{custom_theta} bypassed it) -- burn-in no longer
//'     stops early, since theta is only ever computed once, on the final pass.
//' }
//'
//' @export
// [[Rcpp::export]]
Rcpp::List estimate_DEbeta(SEXP X,
                           const Eigen::Map<Eigen::VectorXd> y,
                           const Eigen::Map<Eigen::MatrixXd> masterZ,
                           const Eigen::Map<Eigen::MatrixXi> MAP,
                           int n, int k, int t,
                           Eigen::ArrayXXd theta,
                           int max_itr=250,
                           int n_burn=10,
                           double convergence_cutoff=1e-7,
                           double gamma = 1e-4,
                           int n_params=100,
                           bool REML=false,
                           bool verbose=false,
                           bool timings=false,
                           int n_fold=5,
                           bool custom_theta = false,
                           int n_threads = 1,
                           int seed=1234,
                           bool cv_one_se=false,
                           double delta=-1.0
                        )
{
    // Protect C++ from R's NAs (X is checked when FixedDesign reads it)
    // TODO: better NA handling?
    if (y.hasNaN() || masterZ.hasNaN()) {
        Rcpp::stop("Input matrix X or vector y contains NA/NaN values. Please remove them before running DCENt.");
    }

    if (n_params < 1) Rcpp::stop("n_params must be at least 1.");
    if (custom_theta && delta >= 0.0)
        Rcpp::stop("Pass either a custom theta (custom_theta=TRUE) or delta, not both.");

    // Lock Eigen to 1 thread permanently
    Eigen::setNbThreads(1); 
    
    // Control OpenMP dynamically from R!
    #ifdef _OPENMP
        omp_set_num_threads(n_threads);
    #endif

    Eigen::MatrixXd Lambda_D(2*k,2*k);
    Eigen::MatrixXd D(2*k,2*k);
    // support of the current D; all-ones until estimate_D first sets it
    Eigen::MatrixXi S = Eigen::MatrixXi::Ones(2*k,2*k);
    Eigen::MatrixXi S_prev;
    Eigen::VectorXd Lambda_E(k);
    Eigen::VectorXd r0;
    int q = 2*k;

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
    
    // X, sparse, with its per-node Gram matrices
    const FixedDesign Xd(X, map_idxs_kt, k, t);
    if (y.size() != Xd.X.rows())
        Rcpp::stop("y has length %d but X has %d rows.", (int)y.size(), (int)Xd.X.rows());
    int p = Xd.X.cols();
    Eigen::VectorXd beta(p);

    int nkt = a2_initial_estimates(Xd,y,masterZt,map_idxs_kt,Lambda_D,D,Lambda_E,beta,r0,n,k,t);

    // off/m depend only on MAP, not on the current parameter estimates --
    // compute once, reused by every e_step/estimate_D/estimate_beta call below.
    std::vector<int> off(n), m(n);
    {
        int cnt = 0;
        for (int i = 0; i < n; ++i) { m[i] = map_idxs_kt[i].sum(); off[i] = cnt; cnt += m[i]; }
    }

    // Subjects grouped by missingness pattern, plus the per-pattern Woodbury
    // factors every estimate_beta/e_step/calc_likelihood call below shares.
    WoodburyFactors F(masterZt, map_idxs_kt, m, t);

    Eigen::MatrixXd D_prev;

    // One pass of the ECM loop:
    //   1. E-step at the current (beta, D, E): B_hat and b_hat.
    //   2. CM-step for D. estimate_D gives the candidate: PSD-projected B_hat
    //      while theta is zero (burn-in), the soft-thresholded B_hat once it
    //      is not; with CvThenApply it selects theta by cross-validation
    //      first. With line_search the candidate then goes through
    //      EnsureLikelihoodIncrease, so the penalized likelihood at the new D
    //      is no lower than at the old one (same beta, E and Psi).
    //   3. E-step again at the new D, and the CM-step for E from it.
    //   4. GLS step for beta at the new D and E.
    // Steps 3 and 4 maximize the likelihood over E (in the ECM sense) and
    // beta with everything else held fixed, and the penalty does not involve
    // either, so once the line search is on the penalized observed-data
    // likelihood never decreases from one pass to the next.
    Eigen::MatrixXd B_hat, b_hat;
    Eigen::MatrixXd B_unused, b_unused;
    Eigen::VectorXd r_out(nkt), post_var(nkt);

    // Psi: the adaptive-thresholding penalty used by calc_likelihood /
    // EnsureLikelihoodIncrease. theta with a zeroed diagonal, per
    // AdaptThresh's Psi_kk = 0; set once theta is selected (or given).
    Eigen::MatrixXd Psi = Eigen::MatrixXd::Zero(2*k, 2*k);
    auto set_Psi = [&]() { Psi = theta.matrix(); Psi.diagonal().setZero(); };
    if (custom_theta) set_Psi();

    // lambda applied when theta is selected (CV's or delta * sqrt(log 2k));
    // stays NA if it never is (custom_theta)
    double delta_used = NA_REAL;

    // Penalized likelihood at the current parameters, with D taken as
    // Lambda_D Lambda_D^T.
    auto current_likelihood = [&]() {
        const Eigen::MatrixXd D_eff = Lambda_D * Lambda_D.transpose();
        return calc_likelihood(Lambda_E.array().square(),Lambda_D,masterZt,r0,
                               off,m,D_eff,Psi,map_idxs_kt,F,n,k,t);
    };

    double alpha = 1.0;   // step taken by the last line search
    auto ecm_pass = [&](DUpdateMode d_mode, bool line_search)
    {
        const Eigen::VectorXd E_cur = Lambda_E.array().square();

        // 1. E-step
        e_step(r0,masterZt,Lambda_D,E_cur,off,m,map_idxs_kt,F,
               B_hat,b_hat,r_out,post_var,n,k,t,nkt);

        // 2. CM-step for D
        const Eigen::MatrixXd Lambda_D_old = Lambda_D;
        D_prev = Lambda_D_old * Lambda_D_old.transpose();
        S_prev = S;
        estimate_D(r0,masterZt,E_cur,Lambda_D,
                   map_idxs_kt,map_idxs_2k,off,m,B_hat,b_hat,F,D,S,theta,n,k,t,nkt,
                   gamma,
                   n_params,
                   n_fold,d_mode,timings,seed,/*soft=*/1,cv_one_se,
                   delta,&delta_used,verbose);
        if (d_mode == DUpdateMode::CvThenApply) set_Psi();

        alpha = 1.0;
        if (line_search)
        {
            const double ll_old = calc_likelihood(E_cur,Lambda_D_old,masterZt,r0,
                                                  off,m,D_prev,Psi,map_idxs_kt,F,n,k,t);
            double ll_new;
            alpha = EnsureLikelihoodIncrease(r0,masterZt,E_cur,map_idxs_kt,off,m,D,D_prev,Psi,
                                             ll_old,ll_new,F,n,k,t);
            Lambda_D = D.llt().matrixL();
            // estimate_D's S describes the full-strength candidate only.
            // Keep S in step with the D actually accepted: a full revert
            // (alpha == 0) is D_prev itself, and any blend/overshoot
            // (alpha != 1) mixes D_prev in, so its support is the union.
            if (alpha == 0.0) S = S_prev;
            else if (alpha != 1.0) S = S.cwiseMax(S_prev);
        }

        // 3. E-step at the new D, then the CM-step for E
        e_step(r0,masterZt,Lambda_D,E_cur,off,m,map_idxs_kt,F,
               B_unused,b_unused,r_out,post_var,n,k,t,nkt);
        estimate_E(r_out,post_var,map_idxs_kt,Lambda_E,n,k,t,/*b1_b2=*/true);

        // 4. beta
        estimate_beta(Xd,y,masterZt,Lambda_D,Lambda_E.array().square(),off,m,map_idxs_kt,F,beta,n,k,t);
        r0 = y - Xd.X * beta;
    };

    auto report_pass = [&](const std::string & label, double likelihood, const std::string & extra)
    {
        double d_norm = D.norm();
        double d_offdiag_norm = (D - Eigen::MatrixXd(D.diagonal().asDiagonal())).norm();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (D + D.transpose()));
        double d_min_eig = es.eigenvalues().minCoeff();
        Rcpp::Rcout << label
                    << ": likelihood=" << likelihood << extra
                    << "  ||D||_F=" << d_norm
                    << "  ||D_offdiag||_F=" << d_offdiag_norm
                    << "  min_eig(D)=" << d_min_eig
                    << "\n";
    };

    // Burn-in, passes s = 1..s0 with s0 = n_burn: theta stays all-zero, so
    // estimate_D's candidate is the PSD-projected B_hat.
    // On the last pass (s = s0) theta is selected by cross-validation and the
    // thresholded candidate is accepted as is, with no line search against
    // the dense, unthresholded burn-in D. 
    // From s0 + 1 on, both sides of the comparison are
    // thresholded. n_burn is fixed ahead of time and run to completion.
    //
    // Nothing guards against D collapsing toward the zero-variance boundary
    // during burn-in -- e_step_core's Ui = Lambda_D * Wi^{-1} * Lambda_D^T
    // means once Lambda_D shrinks, the E-step's own evidence for a larger D
    // shrinks with it -- so verbose prints D's smallest eigenvalue per pass.
    double likelihood = 0;
    double prev_likelihood;
    int n_burn_actual = 0;   // stays 0 when custom_theta bypasses burn-in entirely
    if (!custom_theta)
    {
        for (int i = 0; i < n_burn; ++i)
        {
            Rcpp::checkUserInterrupt();
            prev_likelihood = likelihood;

            bool is_last_pass = (i == n_burn - 1);
            ecm_pass(is_last_pass ? DUpdateMode::CvThenApply : DUpdateMode::Apply, /*line_search=*/false);
            likelihood = current_likelihood();
            double err = likelihood - prev_likelihood; // record err just so we can ensure we don't converge
            n_burn_actual = i + 1;


            if (verbose)
            {
                std::ostringstream lab;
                std::ostringstream extra;
                extra << "  gain=" << err / prev_likelihood;
                lab << "burn-in " << (i + 1) << "/" << n_burn
                    << (is_last_pass ? " [threshold selected]" : " [raw, no threshold]");
                report_pass(lab.str(), likelihood, extra.str());
            }
        }
    }

    // Passes s > s0: Psi fixed, line search every pass, stop when the
    // penalized likelihood changes by less than convergence_cutoff.
    likelihood = current_likelihood();
    prev_likelihood = -std::numeric_limits<double>::infinity();
    int n_itr = 0;
    std::vector<double> all_err;
    all_err.reserve(max_itr);
    std::vector<double> all_rel;
    all_err.reserve(max_itr);
    all_rel.reserve(max_itr);

    for (;;)
    {
        // Give control back to R to check for Esc/Ctrl+C
        Rcpp::checkUserInterrupt();
        prev_likelihood = likelihood;

        ecm_pass(DUpdateMode::Apply, /*line_search=*/true);
        likelihood = current_likelihood();

        double err = likelihood - prev_likelihood;
        all_err.push_back(err);
        all_rel.push_back(err / prev_likelihood);
        n_itr++;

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
            std::ostringstream extra;
            extra << "  gain=" << err / prev_likelihood << "  alpha=" << alpha;
            report_pass("iteration " + std::to_string(n_itr), likelihood, extra.str());
        }

        if (n_itr >= max_itr) break;
        // |gain| < cutoff (written so that a NaN gain also stops)
        if (!(std::abs(err)/abs(prev_likelihood+convergence_cutoff) >= convergence_cutoff)) break;
    }

    bool PSD_D = true;
    // Final clean-up of D: nearest gamma-floored
    // PSD matrix to the converged D that keeps its sparsity pattern.
    // Intermediate D's are PSD but not exactly sparse; Dykstra's alternating projection
    // satisfies both constraints jointly. S is the soft-threshold support
    // (diagonal always kept), and gamma
    // is the same scale-adaptive floor used elsewhere in this file.
    Eigen::MatrixXd D_proj;
    
    bool dykstra_converged = dykstra(D, S, D_proj, gamma * D.trace() / q, 1e-8, 1000, verbose);
    // re-zero the ~1e-15 noise the PSD step leaves outside the support
    D = project_support(D_proj, S);
    Eigen::LLT<Eigen::MatrixXd> llt_final(D);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(D);
    if (solver.info() != Eigen::Success) {
        Rcpp::Rcerr << "Eigenvalue computation failed!" << std::endl;
    }
    if (!dykstra_converged)
        Rcpp::warning("estimate_DEbeta: final Dykstra projection of D hit its iteration cap without converging; returned D may not be the nearest PSD matrix on its support.");
    double min_eigenvalue = solver.eigenvalues()[0];
    if (llt_final.info() != Eigen::Success)
    {
        PSD_D = false;
        Rcpp::Rcout << "estimate_DEbeta: returned D is not positive definite after the final Dykstra projection; Lambda_D is unreliable." << std::endl;
        Rcpp::Rcout << "min eigenvalue is "  << min_eigenvalue << std::endl;
        Rcpp::Rcout << "gamma is "  << gamma << std::endl;
    }
    Lambda_D = llt_final.matrixL(); // keep Lambda_D consistent with D
    
    Eigen::VectorXd E = Lambda_E.array().square();

    bool converged = false;
    if(n_itr < max_itr) converged = true;

    Eigen::VectorXd Et(k*t);
    for(int j = 0; j < k; ++j) {
        for(int l = 0; l < t; ++l) {
            Et(j * t + l) = E(j);
        }
    }

    Eigen::MatrixXd Sigma = calc_ZtDZ(masterZt, D, k, t);
    Sigma.diagonal().array() += Et.array();

    // Per-subject BLUPs b_i = E[b_i | y_i] at the final (beta, D, E), from
    // one more E-step. r0 = y - X beta is already current (ecm_pass step 4).
    // Any square root L of D gives the same U_i = L (I + L^T Z^T E^-1 Z L)^-1 L^T,
    // so if the Cholesky factor failed, use the eigen root with eigenvalues clipped at 0.
    // Subjects whose pattern factorization fails are left as zero columns.
    Eigen::MatrixXd L_final = Lambda_D;
    if (!PSD_D) {
        L_final = solver.eigenvectors()
                * solver.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
    }
    Eigen::MatrixXd b_hat_final, B_final_unused;
    Eigen::VectorXd r_final_unused(nkt), pv_final_unused(nkt);
    e_step(r0, masterZt, L_final, E, off, m, map_idxs_kt, F,
           B_final_unused, b_hat_final, r_final_unused, pv_final_unused,
           n, k, t, nkt);
    Eigen::MatrixXd b = b_hat_final.transpose();   // 2k x n, the old calc_b2 layout

    // back to the Cai & Liu scale of the delta argument
    if (!ISNAN(delta_used)) delta_used /= std::sqrt(std::log(2.0 * k));

    return(Rcpp::List::create(Rcpp::Named("Sigma")=Sigma,
           Rcpp::Named("E") = E,Rcpp::Named("D") = D, 
           Rcpp::Named("Lambda_E") = Lambda_E, 
           Rcpp::Named("Lambda_D") = Lambda_D, 
           Rcpp::Named("beta") = beta, 
           Rcpp::Named("n_iter") = n_itr,
           Rcpp::Named("all_err") = all_err,
           Rcpp::Named("all_rel") = all_rel,
           Rcpp::Named("converged") = converged, 
           Rcpp::Named("threshold")=theta,
           Rcpp::Named("MAP")=MAP,
           Rcpp::Named("b") = b,
           Rcpp::Named("n_burn_actual") = n_burn_actual,
           Rcpp::Named("D_PSD") = PSD_D,
           Rcpp::Named("D_min_ev")=min_eigenvalue,
           Rcpp::Named("delta")=delta_used));
}
