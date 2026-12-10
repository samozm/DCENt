#define STRICT_R_HEADERS
#define EIGEN_PERMANENTLY_DISABLE_STUPID_WARNINGS
#include <Rcpp.h>
#include <RcppEigen.h>
#include <vector>
#include <algorithm>
#include <random>
#include <typeinfo>
#include <deque>
#include <limits>
#include <cmath>
#include <map>
#ifdef _OPENMP
#include <omp.h>
#endif
// [[Rcpp::depends(RcppEigen)]]

// Thread count / current thread index, usable whether or not the build has
// OpenMP (1 and 0 without it).
inline int omp_threads()
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline int omp_thread()
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

typedef Eigen::SparseMatrix<double> SpMat;                    // column-major
typedef Eigen::SparseMatrix<double, Eigen::RowMajor> SpMatRM;

// The fixed-effect design X, stored sparse and row-major, plus what both
// algorithms precompute from it once per fit. X has one row per observed
// node/timepoint slot, subjects in order and each subject's slots in slot
// order, so row_node gives the node of every row.
//
// A design like model.matrix(~ otu*timepoint + otu*age + ...) is mostly
// zeros: each row touches the shared columns plus its own node's
// interaction columns. Per node j, K[j] = X_(j)^T X_(j) over only the
// columns node j's rows touch (gram_cols[j]); E is constant within a node, so
// X^T E^{-1} X = sum_j E_j^{-1} K[j] costs O(sum_j |gram_cols[j]|^2) per
// call instead of a pass over X. If the K[j] would take more than
// kMaxGramBytes (a dense, wide X), they are not kept and add_XtWX makes the
// pass over X's rows instead.
struct FixedDesign
{
    SpMatRM X;
    std::vector<int> row_node;
    std::vector<std::vector<int>> gram_cols;
    std::vector<Eigen::MatrixXd> K;
    bool grams_stored = false;

    // X_in: a numeric matrix or a Matrix::dgCMatrix. Stops if X has NA/NaN
    // or its row count differs from the number of observed slots in
    // map_idxs_kt.
    FixedDesign(SEXP X_in, const std::vector<Eigen::VectorXi> & map_idxs_kt, int k, int t);

    // out += X^T W X, W diagonal with each row weighted by w_node(its node)
    void add_XtWX(const Eigen::VectorXd & w_node, Eigen::MatrixXd & out) const;

    // X^T W v, W as in add_XtWX
    Eigen::VectorXd XtWv(const Eigen::VectorXd & w_node, const Eigen::Ref<const Eigen::VectorXd> & v) const;

private:
    static constexpr double kMaxGramBytes = 1024.0 * 1024.0 * 1024.0;
    void build_grams(int k);
};

// Solves the symmetric p x p normal equations A x = b: Cholesky (LLT, which
// Eigen blocks for large p), falling back to LDLT and then to a
// pseudo-inverse if A is not positive definite.
Eigen::VectorXd solve_normal(const Eigen::MatrixXd & A, const Eigen::VectorXd & b);

// Subjects grouped by missingness pattern (which of the kt slots they have).
// Patterns are numbered in order of first appearance, so when every subject's
// pattern is distinct this is just subject order. Subjects with no observed
// slots belong to no pattern.
struct SubjectPatterns
{
    std::vector<int> rep;                     // one representative subject per pattern
    std::vector<std::vector<int>> subjects;   // subjects sharing each pattern, ascending
    int size() const { return (int)rep.size(); }
};

// m[i] = number of observed slots of subject i (map_idxs_kt[i].sum()).
SubjectPatterns group_patterns(const std::vector<Eigen::VectorXi> & map_idxs_kt,
                               const std::vector<int> & m);

std::vector<std::vector<int>> MAP_to_idxs(const Eigen::MatrixXi & MAP,
                                          int n, int k, int t);

std::vector<std::vector<int>> MAP_to_idxs_2k(const Eigen::MatrixXi & MAP, int n, int k, int t);

double var(const Eigen::VectorXd & vec);

std::string printdims(const Eigen::MatrixXd & obj);

std::string printvec(const std::vector<double> & obj);

std::string BoolToString(bool b);

int BoolToInt(bool b);

int a_in_b(double a, const Eigen::VectorXd & b);

Eigen::ArrayXi loc_a_in_b(double a, const Eigen::VectorXd & b);

void build_V_list_from_master(std::vector<Eigen::MatrixXd> & V, const Eigen::MatrixXd & masterV, const std::vector<std::vector<int>> & map_idxs, int n, int k, int t);

void V_assemble_IP(const Eigen::Ref<const Eigen::MatrixXd> & masterV, 
                   Eigen::MatrixXd & V_out,
                   const std::vector<int> & map_idxs, int kt);

Eigen::MatrixXd covCalc(const Eigen::MatrixXd & X);

Eigen::MatrixXd covCalc(const Eigen::MatrixXd & X, const Eigen::MatrixXi & MAP);

Eigen::MatrixXd covCalc(const Eigen::MatrixXd & X, const std::vector<std::vector<int>> & map_idxs, int p);

void covCalc(const Eigen::MatrixXd & X, const std::vector<std::vector<int>> & map_idxs, 
             Eigen::MatrixXd & cov, int p);

void get_cov_stats(const Eigen::Ref<const Eigen::MatrixXd>& R, 
                   const std::vector<std::vector<int>>& active_lists, 
                   const std::vector<int>& indices,
                   Eigen::MatrixXd& SumXY, Eigen::MatrixXd& N, 
                   Eigen::MatrixXd& SumX_shared, Eigen::MatrixXd& SumRsq);

void build_cov_and_theta(const Eigen::MatrixXd& SumXY, const Eigen::MatrixXd& N, 
                         const Eigen::MatrixXd& SumX_shared, const Eigen::MatrixXd& SumRsq,
                         Eigen::MatrixXd& cov, Eigen::ArrayXXd& theta);

void vec2list(const std::vector<Eigen::MatrixXd>& vec, Rcpp::List & out);

void list2vec(std::vector<Eigen::MatrixXd>& vec, const Rcpp::List & list);

void find_all(const std::vector<int> & vec, const int & val, std::vector<int> & out_val, std::vector<int> & out_not_val);

void find_all(const Eigen::VectorXi & vec, const int & val, std::vector<int> & out_val, std::vector<int> & out_not_val);

Eigen::MatrixXd Et_assemble(const Eigen::VectorXd & E, 
                            const Eigen::MatrixXi & MAP, 
                            int i, int k, int t, int kt);

void Et_assemble_IP(const Eigen::Ref<const Eigen::VectorXd> & E, 
                    Eigen::VectorXd & Et,
                    const std::vector<int> & map_idxs, 
                    int k, int t);

Eigen::MatrixXd Z_assemble(const Eigen::MatrixXd & masterZ, 
                           const Eigen::MatrixXi & MAP,
                           int i, int k, int t, int kt);
void Z_assemble_IP(const Eigen::Ref<const Eigen::MatrixXd> & masterZt, 
                   Eigen::MatrixXd & Zt_out,
                   const std::vector<int> & map_idxs,
                   int k);

void Et_Z_assemble_IP(const Eigen::Ref<const Eigen::VectorXd> & masterE, 
                   Eigen::VectorXd & Et_out,
                   const Eigen::Ref<const Eigen::MatrixXd> & masterZt, 
                   Eigen::MatrixXd & Zt_out,
                   const Eigen::Ref<const Eigen::MatrixXi> & MAP,
                   int i, int k, int t, int kt);
                           void calc_ZDZ_plus_E_list(const Eigen::MatrixXd & masterZ,
                          const Eigen::MatrixXd & D, const Eigen::VectorXd & E,
                          std::vector<Eigen::MatrixXd> & out, 
                          const Eigen::MatrixXi & MAP,
                          int n, int k, int t);

Rcpp::List calc_ZDZ_plus_E_list(const Eigen::MatrixXd & masterZt,
                          const Eigen::MatrixXd & D, const Eigen::VectorXd & E,
                          const Eigen::MatrixXi & MAP,
                          int n, int k, int t);

void calc_ZDZ_plus_E(const Eigen::MatrixXd & masterZt,
                    const Eigen::MatrixXd & D, 
                    const Eigen::VectorXd & E,
                    Eigen::MatrixXd & out, 
                    const Eigen::MatrixXi & MAP,
                    int n, int k, int t, int nkt);

Rcpp::List calc_ZDZ_plus_E(const Eigen::MatrixXd & masterZt,
                          const Eigen::MatrixXd & D,
                          const Eigen::VectorXd & E,
                          const Eigen::MatrixXi & MAP,
                          int n, int k, int t, int nkt);

void estimate_beta(const Eigen::MatrixXd & X, const Eigen::VectorXd & y, 
                   const Eigen::VectorXi kt_vec, const std::vector<std::vector<int>> & map_idxs,
                   const Eigen::MatrixXd & masterV, Eigen::VectorXd & beta,
                   int n, int k, int t, bool verbose, double eigen_threshold=1e-5);

void estimate_beta2(const Eigen::Ref<const Eigen::MatrixXd> & X, 
                    const Eigen::Ref<const Eigen::VectorXd> & y, 
                    const Eigen::Ref<const Eigen::MatrixXd> & Zt,
                    const Eigen::Ref<const Eigen::MatrixXd> & D,
                    const Eigen::Ref<const Eigen::VectorXd> & E,
                    const std::vector<std::vector<int>> & map_idxs_kt,
                    Eigen::VectorXd & beta,
                    int n, int k, int t);

Eigen::VectorXd R_expand(const Eigen::VectorXd & R,
                         const Eigen::MatrixXi & MAP,
                         int idx, int q);

Eigen::MatrixXd RtR(const Eigen::MatrixXd & R, const std::vector<std::vector<int>>& active_lists);

void get_bounds(const Eigen::MatrixXd& cov, const Eigen::ArrayXXd& theta, double& lower, double& upper);

bool check_openmp();

Eigen::MatrixXd calc_ZtDZ(const Eigen::MatrixXd & Zt, const Eigen::MatrixXd & D,
                          int k, int t);

Eigen::MatrixXd project_support(const Eigen::MatrixXd & X, const Eigen::MatrixXi & S);

Eigen::MatrixXd project_psd_floor(const Eigen::MatrixXd & X, double gamma);

bool dykstra(const Eigen::MatrixXd & G, const Eigen::MatrixXi & S,
             Eigen::MatrixXd & C,
             double gamma,
             double tau=1e-8, int n_max=1000,
             bool verbose=false,
             int anderson_m=5);

void calc_H(const Eigen::MatrixXd & Zt, int t, Eigen::MatrixXd & H);

void pairwise_sums(const Eigen::VectorXd & r0,
                   const std::vector<int> & off, const std::vector<int> & m,
                   const std::vector<Eigen::VectorXi> & map_idxs_kt,
                   const std::vector<char> & include,
                   Eigen::MatrixXd & SumRR, Eigen::MatrixXd & Ncount,
                   int n, int kt);

void omega_from_sums(const Eigen::MatrixXd & SumRR, const Eigen::MatrixXd & Ncount,
                     const Eigen::MatrixXd & H, Eigen::VectorXd & omega,
                     Eigen::MatrixXd & D0, int k, int t, int p,
                     double epsilon=1e-4);
