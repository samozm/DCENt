#define STRICT_R_HEADERS
#define EIGEN_PERMANENTLY_DISABLE_STUPID_WARNINGS
#include "utils.h"
// [[Rcpp::depends(RcppEigen)]]


std::vector<std::vector<int>> MAP_to_idxs(const Eigen::MatrixXi & MAP,
                                          int n, int k, int t)
{
    std::vector<std::vector<int>> map_idxs(n);
    
    // Precompute the active indices for every subject exactly once
    for(int i = 0; i < n; ++i) {
        for(int j = 0; j < k*t; ++j) {
            if(MAP(i, j) == 1) {
                map_idxs[i].push_back(j);
            }
        }
    }
    return(map_idxs);
}

std::vector<std::vector<int>> MAP_to_idxs_2k(const Eigen::MatrixXi & MAP, int n, int k, int t)
{
    std::vector<std::vector<int>> map_idxs_2k(n);

    for(int i = 0; i < n; ++i) {
        // Random Effects Covariance Mapping (size 2k)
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
    return(map_idxs_2k);
}

double var(const Eigen::VectorXd & vec)
{
    return((vec.array() - vec.array().mean()).square().mean());
}

std::string printdims(const Eigen::MatrixXd & obj)
{
    return ("("+ std::to_string(obj.rows()) + ", " + std::to_string(obj.cols()) + ")\n");
}

std::string printvec(const std::vector<double> & obj)
{
  std::string out = std::to_string(obj[0]);
  for(int i=1; i<obj.size(); ++i)
  {
    out.append(", ").append(std::to_string(obj[i]));
  }
  return(out);
}

std::string BoolToString(bool b)
{
  return b ? "true" : "false";
}

int BoolToInt(bool b)
{
    return b ? 1 : 0;
}

int a_in_b(double a, const Eigen::VectorXd & b)
{
    for(double i: b)
    {
        if(std::abs(a-i)<0.01*b.cwiseAbs().maxCoeff())  //std::max(std::abs(b)))
        {
            return(1);
        }
    }
    return(0);
}

Eigen::ArrayXi loc_a_in_b(double a, const Eigen::VectorXd & b)
{
    std::deque<int> out;
    int n_idx = 0;
    for(int i=0; i<b.rows(); ++i)
    {
        if(std::abs(a-b(i))<0.01*b.cwiseAbs().maxCoeff())  //std::max(std::abs(b)))
        {
            out.push_back(i);
            n_idx++;
        }
    }
    Eigen::ArrayXi out_vec(n_idx);
    for(int i=0; i<n_idx; ++i)
    {
        out_vec(i) = out[i];
    }
    return(out_vec);
}

void build_V_list_from_master(std::vector<Eigen::MatrixXd> & V, const Eigen::MatrixXd & masterV, const std::vector<std::vector<int>> & map_idxs, int n, int k, int t)
{
    for(int i=0; i<n; ++i)
    {
        int kt = map_idxs[i].size();
        Eigen::MatrixXd Vi(kt,kt);
        V_assemble_IP(masterV,Vi,map_idxs[i],kt);
        V[i] = Vi;
    }
}

void V_assemble_IP(const Eigen::Ref<const Eigen::MatrixXd> & masterV, 
                   Eigen::MatrixXd & V_out,
                   const std::vector<int> & map_idxs, int kt)
{
    V_out.setZero(kt,kt);
    int sz = map_idxs.size();
    for(int r = 0; r < sz; ++r) {
        for(int c = 0; c < sz; ++c) {
            V_out(r, c) = masterV(map_idxs[r], map_idxs[c]);
        }
    }
}


Eigen::MatrixXd covCalc(const Eigen::MatrixXd & X)
{
    Eigen::MatrixXd centeredX = X.rowwise() - X.colwise().mean();
    Eigen::MatrixXd cov = (centeredX.adjoint() * centeredX) / double(X.rows());
    return(cov);
}

// [[Rcpp::export]]
Eigen::MatrixXd covCalc(const Eigen::MatrixXd & X, const Eigen::MatrixXi & MAP)
{
    int n = X.rows();
    int p = X.cols();
    int full_kt = MAP.cols();

    Eigen::MatrixXd SumXY = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd SumX_shared = Eigen::MatrixXd::Zero(p, p);

    for(int i = 0; i < n; ++i)
    {
        // 1. Collect non-zero indices to skip the vast majority of the empty matrix
        std::vector<int> active;
        active.reserve(p);
        // DYNAMIC MASKING: Prevent Out-of-Bounds Memory Reads
        if (p == full_kt) {
            // Phase 1: Residual Covariance (X is n x kt)
            for(int c = 0; c < p; ++c) {
                if(MAP(i, c) != 0) active.push_back(c);
            }
        } else {
            // Phase 2: Random Effects Covariance (X is n x 2k)
            int timepts = full_kt / (p / 2);
            for(int c = 0; c < p; ++c) {
                int node = c / 2; // Map slope/intercept back to the node
                bool has_data = false;
                for(int time = 0; time < timepts; ++time) {
                    if(MAP(i, node * timepts + time) != 0) {
                        has_data = true; break;
                    }
                }
                if(has_data) active.push_back(c);
            }
        }

        // 2. Only loop over active observation pairs!
        for(size_t idx1 = 0; idx1 < active.size(); ++idx1)
        {
            int c1 = active[idx1];
            double x1 = X(i, c1);
            for(size_t idx2 = 0; idx2 <= idx1; ++idx2)
            {
                int c2 = active[idx2];
                double x2 = X(i, c2);

                SumXY(c1, c2) += x1 * x2;
                N(c1, c2) += 1.0;
                SumX_shared(c1, c2) += x1;
                if(c1 != c2) {
                    SumX_shared(c2, c1) += x2;
                }
            }
        }
    }

    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(p,p);
    for(int i=0; i < p; ++i)
    {
        for(int j=0; j <= i; ++j)
        {
            double Nij = N(i,j);
            if(Nij > 1.0)
            {
                double val = (SumXY(i, j) - (SumX_shared(i, j) * SumX_shared(j, i) / Nij)) / Nij;
                cov(i,j) = val;
                if(i != j) cov(j,i) = val;
            }
        }
    }
    return cov;
}

Eigen::MatrixXd covCalc(const Eigen::MatrixXd & X, const std::vector<std::vector<int>> & map_idxs, int p)
{
    int n = X.rows();
    Eigen::MatrixXd SumXY = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd SumX_shared = Eigen::MatrixXd::Zero(p, p);

    for(int i = 0; i < n; ++i)
    {
        // Instantly grab the precomputed active list!
        const std::vector<int>& active = map_idxs[i];
        
        for(size_t idx1 = 0; idx1 < active.size(); ++idx1)
        {
            int c1 = active[idx1];
            double x1 = X(i, c1);
            for(size_t idx2 = 0; idx2 <= idx1; ++idx2)
            {
                int c2 = active[idx2];
                double x2 = X(i, c2);

                SumXY(c1, c2) += x1 * x2;
                N(c1, c2) += 1.0;
                SumX_shared(c1, c2) += x1;
                if(c1 != c2) SumX_shared(c2, c1) += x2;
            }
        }
    }

    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(p,p);
    for(int i=0; i < p; ++i) {
        for(int j=0; j <= i; ++j) {
            double Nij = N(i,j);
            if(Nij > 1.0) {
                double val = (SumXY(i, j) - (SumX_shared(i, j) * SumX_shared(j, i) / Nij)) / Nij;
                cov(i,j) = val;
                if(i != j) cov(j,i) = val;
            }
        }
    }
    return cov;
}


void covCalc(const Eigen::MatrixXd & X, const std::vector<std::vector<int>> & map_idxs, 
             Eigen::MatrixXd & cov, int p)
{
    int n = X.rows();
    Eigen::MatrixXd SumXY = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd SumX_shared = Eigen::MatrixXd::Zero(p, p);

    for(int i = 0; i < n; ++i)
    {
        // Instantly grab the precomputed active list!
        const std::vector<int>& active = map_idxs[i];
        
        for(size_t idx1 = 0; idx1 < active.size(); ++idx1)
        {
            int c1 = active[idx1];
            double x1 = X(i, c1);
            for(size_t idx2 = 0; idx2 <= idx1; ++idx2)
            {
                int c2 = active[idx2];
                double x2 = X(i, c2);

                SumXY(c1, c2) += x1 * x2;
                N(c1, c2) += 1.0;
                SumX_shared(c1, c2) += x1;
                if(c1 != c2) SumX_shared(c2, c1) += x2;
            }
        }
    }

    cov = Eigen::MatrixXd::Zero(p,p);
    for(int i=0; i < p; ++i) {
        for(int j=0; j <= i; ++j) {
            double Nij = N(i,j);
            if(Nij > 1.0) {
                double val = (SumXY(i, j) - (SumX_shared(i, j) * SumX_shared(j, i) / Nij)) / Nij;
                cov(i,j) = val;
                if(i != j) cov(j,i) = val;
            }
        }
    }
    return;
}

void get_cov_stats(const Eigen::Ref<const Eigen::MatrixXd>& R, 
                   const std::vector<std::vector<int>>& active_lists, 
                   const std::vector<int>& indices,
                   Eigen::MatrixXd& SumXY, Eigen::MatrixXd& N, 
                   Eigen::MatrixXd& SumX_shared, Eigen::MatrixXd& SumRsq)
{
    int p = R.cols();

    SumXY.setZero(p, p);
    N.setZero(p, p);
    SumX_shared.setZero(p, p);
    SumRsq.setZero(p, p);

    for(int row_idx : indices) 
    {
        // Instantly grab the precomputed active list
        const std::vector<int>& active = active_lists[row_idx];

        // 2. Accumulate raw sums for the active pairs
        for(size_t idx1 = 0; idx1 < active.size(); ++idx1) 
        {
            int c1 = active[idx1];
            double r1 = R(row_idx, c1);
            double rsq1 = r1 * r1;
            
            for(size_t idx2 = 0; idx2 <= idx1; ++idx2) 
            {
                int c2 = active[idx2];
                double r2 = R(row_idx, c2);
                double rsq2 = r2 * r2;

                SumXY(c1, c2) += r1 * r2;
                N(c1, c2) += 1.0;
                SumX_shared(c1, c2) += r1;
                SumRsq(c1, c2) += rsq1 * rsq2;
                
                if(c1 != c2) {
                    SumX_shared(c2, c1) += r2;
                }
            }
        }
    }
}

void build_cov_and_theta(const Eigen::MatrixXd& SumXY, const Eigen::MatrixXd& N, 
                         const Eigen::MatrixXd& SumX_shared, const Eigen::MatrixXd& SumRsq,
                         Eigen::MatrixXd& cov, Eigen::ArrayXXd& theta)
{
    int p = SumXY.cols();
    cov = Eigen::MatrixXd::Zero(p, p);
    theta = Eigen::ArrayXXd::Zero(p, p);

    for(int i = 0; i < p; ++i) 
    {
        for(int j = 0; j <= i; ++j) 
        {
            double Nij = N(i, j);
            if(Nij > 1.0) 
            {
                // 1. Covariance Formula
                double val = (SumXY(i, j) - (SumX_shared(i, j) * SumX_shared(j, i) / Nij)) / Nij;
                cov(i, j) = val;
                
                // 2. R^T R Formula
                double rtr_val = SumRsq(i, j) / Nij;
                
                // 3. Theta (Variance) Formula -> max(0.0) protects against microscopic float noise
                double theta_val = std::max(0.0, rtr_val - (val * val));
                theta(i, j) = std::sqrt(theta_val);
                
                // Mirror to upper triangle
                if(i != j) {
                    cov(j, i) = val;
                    theta(j, i) = theta(i, j);
                }
            }
        }
    }
}

void vec2list(const std::vector<Eigen::MatrixXd>& vec, Rcpp::List & out)
{
    for(int i=0;i<vec.size();++i) //(Eigen::MatrixXd i:vec)
    {
        out[i] = vec[i];//out.push_back(i);
    }
}

void list2vec(std::vector<Eigen::MatrixXd>& vec, const Rcpp::List & list)
{
    if(list.size() != vec.size())
    {
        Rcpp::Rcout << "VEC SIZE (" << vec.size() << ") INCOMPATIBLE W/ LIST SIZE (" << list.size() << ")\n"; 
    }
    for(int i=0;i<list.size();++i) //(Eigen::MatrixXd i:vec)
    {
        vec[i] = list[i];//out.push_back(i);
    }
}

void find_all(const std::vector<int> & vec, const int & val, std::vector<int> & out_val, std::vector<int> & out_not_val)
{
    out_val.reserve(vec.size());
    out_not_val.reserve(vec.size());
    for(int iter=0;iter<vec.size();++iter)
    {
        if(vec[iter] == val)
        {
            out_val.push_back(iter);
        } else
        {
            out_not_val.push_back(iter);
        }
    }
}

void find_all(const Eigen::VectorXi & vec, const int & val, std::vector<int> & out_val, std::vector<int> & out_not_val)
{
    out_val.reserve(vec.size());
    out_not_val.reserve(vec.size());
    for(int iter=0;iter<vec.size();++iter)
    {
        if(vec(iter) == val)
        {
            out_val.push_back(iter);
        } else
        {
            out_not_val.push_back(iter);
        }
    }
}


Eigen::MatrixXd Et_assemble(const Eigen::VectorXd & E, 
                            const Eigen::MatrixXi & MAP, 
                            int i, int k, int t, int kt)
{
    Eigen::MatrixXd Et = Eigen::MatrixXd::Zero(kt,kt);
    int cnt = 0;
    int cnt2 = 0;
    for(int j = 0; j < k; ++j)
    {
        for(int l = 0; l < t; ++l)
        {
        if(MAP(i,cnt2) == 1)
        {
            Et.diagonal()(cnt) = E(j);
            cnt++;
        }
        cnt2++;
        }
    }
  return(Et);
}

//[[Rcpp::export]]
Eigen::MatrixXd Z_assemble(const Eigen::MatrixXd & masterZ, 
                           const Eigen::MatrixXi & MAP,
                           int i, int k, int t, int kt)
{
    Eigen::MatrixXd Z_out = Eigen::MatrixXd::Zero(kt,2*k);
    int cnt = 0;
    for(int j = 0; j<k*t; ++j)
    {
        if(MAP(i,j) == 1)
        {
            Z_out.row(cnt).noalias() = masterZ.row(j);
            cnt++;
        }
    }
    return(Z_out);
}

void Et_assemble_IP(const Eigen::Ref<const Eigen::VectorXd> & E, 
                    Eigen::VectorXd & Et,
                    const std::vector<int> & map_idxs, 
                    int k, int t)
{
    int kt = map_idxs.size();
    Et.resize(kt);
    int cnt = 0;
    int cnt2 = 0;
    for(int j = 0; j < k; ++j)
    {
        for(int l = 0; l < t; ++l)
        {
            if(std::find(map_idxs.begin(), map_idxs.end(), cnt2) != map_idxs.end())
            {
                Et(cnt) = E(j);
                cnt++;
            }
            cnt2++;
        }
    }
}

void Z_assemble_IP(const Eigen::Ref<const Eigen::MatrixXd> & masterZt, 
                   Eigen::MatrixXd & Zt_out,
                   const std::vector<int> & map_idxs,
                   int k)
{
    // Function body remains identical
    int sz = map_idxs.size();
    Zt_out.resize(2*k,sz);
    //int cnt = 0;
    
    for(int j = 0; j<sz; ++j)
    {
        Zt_out.col(j).noalias() = masterZt.col(map_idxs[j]);
    }
}

void estimate_beta(const Eigen::MatrixXd & X, const Eigen::VectorXd & y, 
                   const Eigen::VectorXi kt_vec, const std::vector<std::vector<int>> & map_idxs,
                   const Eigen::MatrixXd & masterV, Eigen::VectorXd & beta,
                   int n, int k, int t, bool verbose, double eigen_threshold)
{
    int q = X.cols();
    Eigen::MatrixXd XVX = Eigen::MatrixXd::Zero(q,q);
    Eigen::VectorXd XVy = Eigen::VectorXd::Zero(q);
    Eigen::MatrixXd Vi(k*t,k*t);//, Xi;
    //Eigen::VectorXd yi;

    int cnt = 0;
    for(int i=0; i<n; ++i)
    {
        int kt = kt_vec(i);
        if(kt == 0) continue;
        V_assemble_IP(masterV,Vi,map_idxs[i],kt);

        // Map the current subject's X and y
        auto Xi = X.block(cnt, 0, kt, q);
        auto yi = y.segment(cnt, kt);

        Eigen::LLT<Eigen::MatrixXd> llt_Vi(Vi);
        if(llt_Vi.info() == Eigen::Success)
        {
            XVX.noalias() += Xi.transpose() * llt_Vi.solve(Xi);
            XVy.noalias() += Xi.transpose() * llt_Vi.solve(yi);
        }
        else{ // fallback if Vi not invertible
            Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod_Vi;
            cod_Vi.setThreshold(eigen_threshold);
            
            cod_Vi.compute(Vi);
            //Eigen::MatrixXd Vi_inv = cod_Vi.pseudoInverse();
            // Reconstruct the safely inverted matrix
            //Eigen::MatrixXd Vi_inv = evecs * evals.asDiagonal() * evecs.transpose();

            XVX.noalias() += Xi.transpose() * cod_Vi.solve(Xi);//Vi_inv * Xi;
            XVy.noalias() += Xi.transpose() * cod_Vi.solve(yi);//Vi_inv * yi;
        }
        cnt += kt;
    }
    Eigen::LDLT<Eigen::MatrixXd> ldlt_XVX(XVX);
    if(ldlt_XVX.info() == Eigen::Success)
    {
        beta = ldlt_XVX.solve(XVy);
    }
    else
    {
        if(verbose) {
            Rcpp::Rcout << "Warning: XVX matrix is not positive definite. Using pseudo-inverse fallback for beta estimation.\n";
        }
        beta = XVX.completeOrthogonalDecomposition().pseudoInverse() * XVy;
    }
    if(verbose)
    {
        Rcpp::Rcout << "XVX" << printdims(XVX) << std::endl;
        Rcpp::Rcout << XVX.block(0,0,5,5) << std::endl;
    }

}

void estimate_beta2(const Eigen::Ref<const Eigen::MatrixXd> & X, 
                    const Eigen::Ref<const Eigen::VectorXd> & y, 
                    const Eigen::Ref<const Eigen::MatrixXd> & Zt,
                    const Eigen::Ref<const Eigen::MatrixXd> & D,
                    const Eigen::Ref<const Eigen::VectorXd> & E,
                    const std::vector<std::vector<int>> & map_idxs_kt,
                    Eigen::VectorXd & beta,
                    int n, int k, int t)
{
    int q = X.cols();
    Eigen::MatrixXd XVX = Eigen::MatrixXd::Zero(q,q);
    Eigen::VectorXd XVy = Eigen::VectorXd::Zero(q);
    /*Eigen::MatrixXd D_inv;
    Eigen::LDLT<Eigen::MatrixXd> ldlt_D(D);
    if(ldlt_D.info() == Eigen::Success) {
        D_inv = ldlt_D.solve(Eigen::MatrixXd::Identity(2*k, 2*k));
    } else {
        D_inv = D.completeOrthogonalDecomposition().pseudoInverse();
    }*/
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(D);
    Eigen::VectorXd evals = es.eigenvalues().cwiseMax(0.0); // Mathematically enforce non-negative
    Eigen::MatrixXd L = es.eigenvectors() * evals.cwiseSqrt().asDiagonal(); // D = LL^T

    Eigen::MatrixXd Zti, ZiX, M;
    Eigen::VectorXd E_inv, Ziy;
    int cnt = 0;
    
    for(int i = 0; i < n; ++i)
    {
        int kt = map_idxs_kt[i].size();//kt_vec(i);
        
        // Get Z for this subject
        Z_assemble_IP(Zt, Zti, map_idxs_kt[i],k);
        
        // Bypass creating a dense Et matrix. Just grab the inverted diagonal
        E_inv.resize(kt);
        int c = 0;
        for(int idx : map_idxs_kt[i]) {
            E_inv(c++) = 1.0 / E(idx / t); 
        }
        
        // Map the current subject's X and y
        auto Xi = X.block(cnt, 0, kt, q);
        auto yi = y.segment(cnt, kt);
        
        // The Woodbury Transformation Variables
        Eigen::MatrixXd X_tilde = E_inv.asDiagonal() * Xi;
        Eigen::VectorXd y_tilde = E_inv.asDiagonal() * yi;
        Eigen::MatrixXd Ui = Zti.transpose() * L;
        Eigen::MatrixXd Ui_tilde = E_inv.asDiagonal() * Ui;
        
        // Accumulate the base E^-1 terms
        XVX.noalias() += Xi.transpose() * X_tilde;
        XVy.noalias() += Xi.transpose() * y_tilde;
    
        
        // Inner matrix M = D^-1 + Z^T * E^-1 * Z  (Always exactly 2k x 2k)
        M = Eigen::MatrixXd::Identity(2*k, 2*k) + Ui.transpose() * Ui_tilde; 

        // Inner Woodbury components
        Eigen::MatrixXd UiX = Ui_tilde.transpose() * Xi;  
        Eigen::VectorXd Uiy = Ui_tilde.transpose() * yi;  
        
        // Fast 2k x 2k decomposition
        Eigen::LLT<Eigen::MatrixXd> llt_M(M);
        if(llt_M.info() == Eigen::Success)
        {
            XVX.noalias() -= UiX.transpose() * llt_M.solve(UiX);
            XVy.noalias() -= UiX.transpose() * llt_M.solve(Uiy);
        }
        else
        {
            Eigen::MatrixXd M_inv = M.completeOrthogonalDecomposition().pseudoInverse();
            XVX.noalias() -= UiX.transpose() * M_inv * UiX;
            XVy.noalias() -= UiX.transpose() * M_inv * Uiy;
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

Eigen::VectorXd R_expand(const Eigen::VectorXd & R,
                         const Eigen::MatrixXi & MAP,
                         int idx, int q)
{
    Eigen::VectorXd R_out = Eigen::VectorXd::Zero(q);
    int cnt = 0;
    for(int i=0;i<q;++i)
    {
        if(MAP(idx,i) == 1)
        {
            R_out(i) = R(cnt);
            cnt++;
        }
    }
    return(R_out);
}

Eigen::MatrixXd RtR(const Eigen::MatrixXd & R, const std::vector<std::vector<int>>& active_lists)
{
    int n = R.rows();
    int p = R.cols();

    Eigen::MatrixXd SumRsq = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(p, p);

    for(int i = 0; i < n; ++i)
    {
        // Instantly grab the precomputed active list
        const std::vector<int>& active = active_lists[i];

        for(size_t idx1 = 0; idx1 < active.size(); ++idx1)
        {
            int c1 = active[idx1];
            double rsq1 = R(i, c1) * R(i, c1); 
            
            for(size_t idx2 = 0; idx2 <= idx1; ++idx2)
            {
                int c2 = active[idx2];
                double rsq2 = R(i, c2) * R(i, c2);

                SumRsq(c1, c2) += rsq1 * rsq2;
                N(c1, c2) += 1.0;
            }
        }
    }

    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(p, p);
    for(int i=0; i < p; ++i)
    {
        for(int j=0; j <= i; ++j)
        {
            if(N(i,j) > 0.0) 
            {
                double val = SumRsq(i, j) / N(i,j);
                cov(i, j) = val;
                if(i != j) cov(j, i) = val;
            }
        }
    }
    return cov;
}

// Helper to calculate the upper/lower bounds safely
void get_bounds(const Eigen::MatrixXd& cov, const Eigen::ArrayXXd& theta, double& lower, double& upper) 
{
    Eigen::ArrayXXd safe_theta = (theta == 0.0).select(1e-8, theta);
    Eigen::MatrixXd delta = (cov.array() / safe_theta).cwiseAbs().matrix();
    delta.diagonal() = Eigen::VectorXd::Zero(delta.rows());
    
    upper = delta.maxCoeff();
    lower = (delta.array() <= 0.0).select(std::numeric_limits<double>::max(), delta).minCoeff();
    if (lower == std::numeric_limits<double>::max()) lower = 0.0;
}

// [[Rcpp::export]]
bool check_openmp() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

SubjectPatterns group_patterns(const std::vector<Eigen::VectorXi> & map_idxs_kt,
                               const std::vector<int> & m)
{
    SubjectPatterns P;
    std::map<std::vector<int>, int> seen;   // observed slots -> pattern index
    for (int i = 0; i < (int)map_idxs_kt.size(); ++i)
    {
        if (m[i] == 0) continue;
        const Eigen::VectorXi & mask = map_idxs_kt[i];
        std::vector<int> active;
        active.reserve(m[i]);
        for (Eigen::Index s = 0; s < mask.size(); ++s) if (mask(s)) active.push_back(s);

        auto it = seen.find(active);
        if (it == seen.end())
        {
            seen.emplace(std::move(active), P.size());
            P.rep.push_back(i);
            P.subjects.push_back({i});
        }
        else P.subjects[it->second].push_back(i);
    }
    return P;
}

static const char * kNaNMessage =
    "Input matrix X or vector y contains NA/NaN values. Please remove them before running DCENt.";

// X as passed from R -- a numeric matrix or a dgCMatrix (other Matrix
// classes are converted to dgCMatrix by the R wrappers) -- as SpMatRM.
// Exact zeros are dropped either way, so a dense matrix and its dgCMatrix
// give the same SpMatRM.
static SpMatRM design_from_R(SEXP X)
{
    SpMatRM out;
    if (Rf_isS4(X))
    {
        if (!Rf_inherits(X, "dgCMatrix"))
            Rcpp::stop("X must be a numeric matrix or a dgCMatrix; convert other Matrix classes with "
                       "as(X, \"CsparseMatrix\").");
        const Eigen::Map<Eigen::SparseMatrix<double>> Xs = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(X);
        if (Eigen::Map<const Eigen::VectorXd>(Xs.valuePtr(), Xs.nonZeros()).hasNaN())
            Rcpp::stop(kNaNMessage);
        out = Xs;
    }
    else
    {
        Rcpp::NumericMatrix Xn(X);
        Eigen::Map<const Eigen::MatrixXd> Xd(Xn.begin(), Xn.nrow(), Xn.ncol());
        if (Xd.hasNaN()) Rcpp::stop(kNaNMessage);
        out = Xd.sparseView();
    }
    out.prune(0.0);
    out.makeCompressed();
    return out;
}

FixedDesign::FixedDesign(SEXP X_in, const std::vector<Eigen::VectorXi> & map_idxs_kt, int k, int t)
    : X(design_from_R(X_in))
{
    row_node.reserve(X.rows());
    for (const Eigen::VectorXi & mask : map_idxs_kt)
        for (Eigen::Index s = 0; s < mask.size(); ++s)
            if (mask(s)) row_node.push_back(int(s / t));
    if ((Eigen::Index)row_node.size() != X.rows())
        Rcpp::stop("X has %d rows but MAP has %d observed node/timepoint slots; X needs one row per "
                   "observed slot.", (int)X.rows(), (int)row_node.size());
    build_grams(k);
}

void FixedDesign::build_grams(int k)
{
    const int p = X.cols();
    std::vector<std::vector<int>> rows(k);
    for (int r = 0; r < (int)row_node.size(); ++r) rows[row_node[r]].push_back(r);

    // columns each node's rows touch
    gram_cols.assign(k, {});
    std::vector<char> seen(p);
    double n_doubles = 0.0;
    for (int j = 0; j < k; ++j)
    {
        std::fill(seen.begin(), seen.end(), 0);
        for (int r : rows[j])
            for (SpMatRM::InnerIterator it(X, r); it; ++it) seen[it.col()] = 1;
        for (int c = 0; c < p; ++c) if (seen[c]) gram_cols[j].push_back(c);
        n_doubles += double(gram_cols[j].size()) * double(gram_cols[j].size());
    }

    grams_stored = n_doubles * sizeof(double) <= kMaxGramBytes;
    if (!grams_stored) return;

    K.assign(k, Eigen::MatrixXd());
    #pragma omp parallel
    {
        std::vector<int> local(p, -1);   // column -> position in gram_cols[j]
        Eigen::MatrixXd Xj;
        #pragma omp for schedule(static)
        for (int j = 0; j < k; ++j)
        {
            const std::vector<int> & cj = gram_cols[j];
            for (int a = 0; a < (int)cj.size(); ++a) local[cj[a]] = a;

            Xj.setZero(rows[j].size(), cj.size());
            for (int b = 0; b < (int)rows[j].size(); ++b)
                for (SpMatRM::InnerIterator it(X, rows[j][b]); it; ++it)
                    Xj(b, local[it.col()]) = it.value();
            K[j].noalias() = Xj.transpose() * Xj;

            for (int c : cj) local[c] = -1;
        }
    }
}

void FixedDesign::add_XtWX(const Eigen::VectorXd & w_node, Eigen::MatrixXd & out) const
{
    if (grams_stored)
    {
        for (int j = 0; j < (int)K.size(); ++j)
        {
            const std::vector<int> & cj = gram_cols[j];
            const double wj = w_node(j);
            for (int b = 0; b < (int)cj.size(); ++b)
                for (int a = 0; a < (int)cj.size(); ++a)
                    out(cj[a], cj[b]) += wj * K[j](a, b);
        }
        return;
    }
    for (int r = 0; r < X.rows(); ++r)
    {
        const double w = w_node(row_node[r]);
        for (SpMatRM::InnerIterator i1(X, r); i1; ++i1)
            for (SpMatRM::InnerIterator i2(X, r); i2; ++i2)
                out(i1.col(), i2.col()) += w * i1.value() * i2.value();
    }
}

Eigen::VectorXd FixedDesign::XtWv(const Eigen::VectorXd & w_node,
                                  const Eigen::Ref<const Eigen::VectorXd> & v) const
{
    Eigen::VectorXd wv(v.size());
    for (Eigen::Index r = 0; r < v.size(); ++r) wv(r) = w_node(row_node[r]) * v(r);
    return X.transpose() * wv;
}

Eigen::VectorXd solve_normal(const Eigen::MatrixXd & A, const Eigen::VectorXd & b)
{
    Eigen::LLT<Eigen::MatrixXd> llt(A);
    if (llt.info() == Eigen::Success) return llt.solve(b);
    Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
    if (ldlt.info() == Eigen::Success) return ldlt.solve(b);
    return A.completeOrthogonalDecomposition().pseudoInverse() * b;
}

// Z^T D Z (kt x kt) for the master design Zt (q x kt), node block by node
// block. Relies on Zt being block-diagonal per node (row pair 2j,2j+1 is
// nonzero only on node j's t columns, as build_map_and_masterZ produces):
// O(k^2 t^2) rather than the dense product's O(k^3 t^2). Used for the
// returned Sigma by both algo1.cpp's estimate_all and algo2.cpp's
// estimate_DEbeta.
Eigen::MatrixXd calc_ZtDZ(const Eigen::MatrixXd & Zt, const Eigen::MatrixXd & D,
                          int k, int t)
{
	const int q = 2*k, kt = k*t;

	// W = D * Zt (q x kt), t columns per node
	Eigen::MatrixXd W(q, kt);
	for (int l = 0; l < k; ++l)
		W.middleCols(l*t, t).noalias() = D.middleCols(2*l, 2) * Zt.block(2*l, l*t, 2, t);

	Eigen::MatrixXd V(kt, kt);
	for (int j = 0; j < k; ++j)
		V.middleRows(j*t, t).noalias() = Zt.block(2*j, j*t, 2, t).transpose() * W.middleRows(2*j, 2);
	return V;
}

// Project X onto the support subspace: zero every entry (r,c) not in S;
// leave in-support entries untouched. S is the q x q entrywise mask (see
// entry_support in algo1.cpp).
Eigen::MatrixXd project_support(const Eigen::MatrixXd & X, const Eigen::MatrixXi & S)
{
    Eigen::MatrixXd out = X;
    for (int r = 0; r < X.rows(); ++r)
        for (int c = 0; c < X.cols(); ++c)
            if (!S(r, c)) out(r, c) = 0.0;
    return out;
}

// Scratch space for psd_floor_into, kept across calls so that repeated
// projections of same-sized matrices (Dykstra's loop) allocate nothing.
struct PsdFloorWork
{
    Eigen::LLT<Eigen::MatrixXd> llt;                      // the "is it already feasible" test
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;    // full decomposition, only when it is not
    Eigen::MatrixXd VL;                                   // V * max(Lambda, gamma)
};

// Project X (assumed symmetric) onto {C : C >= gamma*I}, writing the result
// to `out` (which must not be X itself). This is the standard Euclidean
// projection onto that shifted PSD cone: eigendecompose, raise every
// eigenvalue below gamma to gamma, rebuild.
//
// The eigendecomposition is skipped when it is not needed. A Cholesky
// factorization of sym(X) - gamma*I succeeds exactly when that matrix is
// positive definite, i.e. when every eigenvalue of sym(X) is above gamma; the
// projection then changes nothing and sym(X) is returned as is. Cholesky
// costs a small fraction of an eigendecomposition, and "already feasible" is
// the usual case for the thresholded covariances this is called on. When the
// factorization fails (some eigenvalue is at or below gamma) the full
// decomposition is computed and the matrix rebuilt as V max(Lambda, gamma) V^T.
static void psd_floor_into(const Eigen::MatrixXd & X, double gamma,
                           Eigen::MatrixXd & out, PsdFloorWork & ws)
{
    const Eigen::Index q = X.rows();
    out = 0.5 * (X + X.transpose());
    if (q == 0) return;

    ws.llt.compute(out - gamma * Eigen::MatrixXd::Identity(q, q));
    if (ws.llt.info() == Eigen::Success) return;   // every eigenvalue > gamma: nothing to do

    ws.es.compute(out);
    ws.VL.noalias() = ws.es.eigenvectors() * ws.es.eigenvalues().cwiseMax(gamma).asDiagonal();
    out.noalias() = ws.VL * ws.es.eigenvectors().transpose();
}

Eigen::MatrixXd project_psd_floor(const Eigen::MatrixXd & X, double gamma)
{
    PsdFloorWork ws;
    Eigen::MatrixXd out;
    psd_floor_into(X, gamma, out, ws);
    return out;
}

// Dykstra (man/algos.tex, "Dykstra"): finds
//   C_hat = argmin_C ||G - C||_F^2  s.t.  C >= gamma*I,  C_kl = 0 for (k,l) not in S
// via Dykstra's alternating projection algorithm between the support
// subspace and the gamma-shifted PSD cone. G here is whatever target the
// caller passes -- algo1.cpp's estimate_all passes the soft-thresholded
// D_hat from adapt_threshold_D (man/algos.tex, "DCENt 1": Dykstra(D_hat,
// S, gamma)), algo2.cpp's estimate_DEbeta passes its final D -- so this is
// the nearest gamma-floored PSD matrix to the thresholded estimate that
// keeps its support.
//
// S is the q x q entrywise support mask (algo1.cpp's entry_support).
//
// How the iteration is carried here. The textbook form (man/algos.tex) keeps
// C and two increments P, Q. Because the support set is a linear subspace,
// P never affects anything (it lives off the support and is discarded by the
// support projection), and the rest collapses to a fixed-point iteration in
// a single matrix u, the input to the PSD projection:
//     C    = Pi_{>= gamma I}(u)
//     u'   = u + Pi_S(C) - C            (= u minus the off-support part of C)
// starting from u = Pi_S(G). This produces exactly the same C at every
// iteration as the textbook form (Q = u - C). Two things follow: only the
// off-support entries of u ever change -- its on-support entries stay equal
// to G's, which is what makes the limit the nearest point to G -- and the
// step u' - u is minus the off-support part of C, so its norm measures how
// far C still is from having the required support.
//
// Anderson acceleration (anderson_m > 0). The plain iteration converges
// linearly and can need very many passes. With F the map u -> u' above and
// f = F(u) - u its residual, the last anderson_m differences of f and of
// F(u) are kept, and the next u is the combination of recent F(u) values
// that would have made the residual smallest in the least-squares sense:
//     gamma_ls = argmin || f_k - dF gamma_ls ||,   u_next = F(u_k) - dG gamma_ls
// (dF, dG: columns are successive differences of f and of F(u)). Every dG
// column is zero on the support, so an accelerated u still agrees with G
// there and the limit is unchanged. The projection is not smooth, so a
// combined step can occasionally overshoot: if the residual did not go down
// after one, that step is discarded, the plain step is taken from the
// previous point instead, and the history is cleared. anderson_m = 0 gives
// the plain iteration. Each pass, accepted or discarded, costs one PSD
// projection and counts toward n_max.
bool dykstra(const Eigen::MatrixXd & G, const Eigen::MatrixXi & S,
             Eigen::MatrixXd & C,
             double gamma,
             double tau, int n_max,
             bool verbose,
             int anderson_m)
{
    const Eigen::Index q = G.rows(), nc = G.cols(), qq = q * nc;
    const int m_max = std::max(0, anderson_m);

    // Everything the loop writes into is allocated here, once.
    Eigen::MatrixXd u(q, nc), g(q, nc), f(q, nc), g_prev(q, nc), f_prev(q, nc);
    Eigen::MatrixXd C_new(q, nc), C_old = G;
    Eigen::MatrixXd dF(qq, m_max), dG(qq, m_max);   // Anderson history, one column per stored difference
    PsdFloorWork ws;

    C = G;
    for (Eigen::Index c = 0; c < nc; ++c)
        for (Eigen::Index r = 0; r < q; ++r)
            u(r, c) = S(r, c) ? G(r, c) : 0.0;

    int hist = 0, head = 0;          // stored differences; next column to overwrite
    bool have_prev = false;          // f_prev/g_prev hold the previous accepted point
    bool last_step_accelerated = false;
    double res_prev = std::numeric_limits<double>::infinity();
    int n_accelerated = 0, n_discarded = 0;

    int iters_run = n_max;
    double final_change = std::numeric_limits<double>::quiet_NaN();
    for (int iter = 0; iter < n_max; ++iter)
    {
        // Project onto the PSD cone: C_new = Pi_{>= gamma I}(u)
        psd_floor_into(u, gamma, C_new, ws);

        // Residual of the fixed-point map: f = Pi_S(C_new) - C_new
        for (Eigen::Index c = 0; c < nc; ++c)
            for (Eigen::Index r = 0; r < q; ++r)
                f(r, c) = S(r, c) ? 0.0 : -C_new(r, c);
        const double res = f.norm();

        // Safeguard: an accelerated step that did not reduce the residual is
        // discarded (the comparison is written so that NaN also fails it).
        if (last_step_accelerated && !(res < res_prev))
        {
            u = g_prev;              // the plain step from the previous accepted point
            hist = 0; head = 0;
            last_step_accelerated = false;
            ++n_discarded;
            if (verbose)
                Rcpp::Rcout << "  dykstra: after iter: " << iter+1 << "/" << n_max
                            << " accelerated step discarded (residual " << res << " >= " << res_prev << ")" << std::endl;
            continue;
        }

        C.swap(C_new);
        g = u + f;                   // F(u)

        final_change = (C - C_old).norm();
        const double adj_tau = tau * std::max(1.0, C_old.norm());
        if(verbose)
        {
            Rcpp::Rcout << "  dykstra: after iter: " << iter+1 << "/" << n_max << " iterations"
                        << " change = " << final_change << " (tau=" << tau
                        << "; adj_tau = " << adj_tau << ")"
                        << " residual = " << res
                        << (last_step_accelerated ? " [accelerated]" : "")
                        << std::endl;
        }
        if (final_change < adj_tau) { iters_run = iter + 1; break; }
        C_old = C;

        // Record this point's differences from the previous accepted one.
        if (have_prev && m_max > 0)
        {
            Eigen::Map<Eigen::VectorXd>(dF.col(head).data(), qq) =
                Eigen::Map<const Eigen::VectorXd>(f.data(), qq) - Eigen::Map<const Eigen::VectorXd>(f_prev.data(), qq);
            Eigen::Map<Eigen::VectorXd>(dG.col(head).data(), qq) =
                Eigen::Map<const Eigen::VectorXd>(g.data(), qq) - Eigen::Map<const Eigen::VectorXd>(g_prev.data(), qq);
            head = (head + 1) % m_max;
            hist = std::min(hist + 1, m_max);
        }

        // Next point: the plain step F(u), corrected by the history if there is one.
        u = g;
        last_step_accelerated = false;
        if (hist > 0)
        {
            Eigen::Map<const Eigen::VectorXd> fvec(f.data(), qq);
            Eigen::MatrixXd N = dF.leftCols(hist).transpose() * dF.leftCols(hist);   // hist x hist
            const double scale = N.diagonal().maxCoeff();
            if (scale > 0.0)
            {
                N.diagonal().array() += 1e-10 * scale;   // keeps the small solve well conditioned
                Eigen::VectorXd coef = N.ldlt().solve(dF.leftCols(hist).transpose() * fvec);
                if (coef.allFinite())
                {
                    Eigen::Map<Eigen::VectorXd>(u.data(), qq).noalias() -= dG.leftCols(hist) * coef;
                    last_step_accelerated = true;
                    ++n_accelerated;
                }
            }
        }

        f_prev = f;
        g_prev = g;
        res_prev = res;
        have_prev = true;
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
                    << " (" << n_accelerated << " accelerated steps, " << n_discarded << " discarded)"
                    << "  " << (converged ? "converged" : "DID NOT CONVERGE (hit iteration cap)")
                    << ", final change=" << final_change << " (tau=" << tau << ")"
                    << "  ||C_hat - G||_F=" << (C - G).norm() << "\n";
    }
    return converged;
}

// ---- Closed-form moment estimators shared by algo1.cpp and algo2.cpp ----

// Calculate preliminaries (man/algos.tex, "DCENt 1", "Calculate
// preliminaries"): the single, global H used throughout the rest of the
// algorithm. A pure function of the (complete, all-timepoints) master
// design Zt/t, not of which subjects are included -- computed once here
// (by estimate_all) and threaded through as an input to
// omega_from_sums/adapt_threshold_D, instead of each of those
// recomputing it (adapt_threshold_D in particular would otherwise
// recompute an identical H on every CV fold, for no reason).
//   H = Z(Z^TZ)^{-1}Z^T   (shared T x T per-node hat matrix; see
//       omega_from_sums's comment for why the T x T per-node block
//       equals the paper's global KT x KT H)
void calc_H(const Eigen::MatrixXd & Zt, int t, Eigen::MatrixXd & H)
{
	// H: shared T x T per-node hat matrix, built from any single node's
	// [1,t] design block (every node uses the identical design).
	Eigen::MatrixXd Z0 = Zt.block(0, 0, 2, t).transpose();
	Eigen::MatrixXd Gram0 = Z0.transpose() * Z0;
	H = Z0 * Gram0.ldlt().solve(Z0.transpose());
}

// Pairwise-complete sums behind D0: for every pair of slots (c1 >= c2),
// SumRR(c1,c2) = sum_i r_i,c1 * r_i,c2 and Ncount(c1,c2) = how many subjects
// that sum runs over, taken over the subjects flagged in `include` that are
// observed at both slots. Only the lower triangle is filled. off/m are the
// per-subject offset/count arrays (m[i] = map_idxs_kt[i].sum(); off[i] =
// running sum of m[0..i-1]).
//
// Both are plain sums over subjects, so the sums for any subset of subjects
// are the full-data sums minus the sums for the rest -- which is how
// adapt_threshold_D gets each CV fold's train sums without another pass over
// the train subjects.
void pairwise_sums(const Eigen::VectorXd & r0,
				   const std::vector<int> & off, const std::vector<int> & m,
				   const std::vector<Eigen::VectorXi> & map_idxs_kt,
				   const std::vector<char> & include,
				   Eigen::MatrixXd & SumRR,
				   Eigen::MatrixXd & Ncount,
				   int n, int kt)
{
	SumRR.setZero(kt, kt);
	Ncount.setZero(kt, kt);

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
}

// Closed-form estimate of Omega (man/algos.tex, "DCENt 1", "Closed
// form estimate of Omega"). Returns lowercase omega, length k (one
// variance per node) -- the same role/shape as Lambda_E/E in
// algo2.cpp. Capital Omega in the paper is the length-k*t broadcast
// diagonal (used later as V0 = Z*D*Z' + Omega); callers broadcast omega
// to that on demand rather than this function pre-expanding it. Also
// returns D0 (kt x kt), needed downstream by calc_G_Delta so it isn't
// recomputed.
//
// Works from the pairwise sums/counts (pairwise_sums above) rather than the
// residuals themselves, so the same code serves the full data, a CV fold's
// test subjects, and a CV fold's train subjects (whose sums
// adapt_threshold_D gets by subtraction).
//
// Math:
//   D0_jl = (1/(|N_jl| - p/KT)) sum_i r_ij*r_il, pairwise-complete over
//           subjects observed at both slots j and l (uncentered -- r0 is
//           already ~0-mean from the initial beta fit, so no demeaning
//           term; the p/KT correction accounts for the p fixed-effect
//           parameters spent estimating beta, spread proportionally
//           across the KT slot pairs).
//   H (input, from calc_H) is the shared T x T hat matrix of the
//     per-node time design [1,t] (every node uses the identical design;
//     equals the diagonal block of the paper's global H = Z(Z^TZ)^{-1}Z^T
//     since the global Z is block-diagonal per node).
//   omega_k = (1/(T-2)) * sum_l (D0^(kk) - H D0^(kk) H)_ll   over node k's
//     diagonal T x T block D0^(kk) of D0. T-2 = T - tr(H) since H has
//     rank 2 (intercept + slope); this is what makes the divisor a fixed
//     constant rather than something that varies with missingness.
//   omega = max(omega, epsilon), applied per node.
void omega_from_sums(const Eigen::MatrixXd & SumRR,
					 const Eigen::MatrixXd & Ncount,
					 const Eigen::MatrixXd & H,
					 Eigen::VectorXd & omega,
					 Eigen::MatrixXd & D0,
					 int k, int t, int p,
					 double epsilon)
{
	if (t <= 2) {
		Rcpp::stop("estimate_omega requires t > 2 timepoints per node (the closed-form estimator divides by T-2).");
	}
	const int kt = k*t;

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
