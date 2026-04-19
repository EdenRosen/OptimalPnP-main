/*
===================================================================================
CONFIDENTIAL AND PROPRIETARY SOFTWARE
Title: Native C++ Exact Grid Experiment (No Python, Mini-SymPy Engine)
===================================================================================
*/

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <regex>
#include <gmpxx.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>

using namespace Eigen;
using namespace std;

// ==========================================
// 1. MINI-SYMPY ENGINE FOR C++
// ==========================================
struct Term {
    int e[4]; // exponents for q0, q1, q2, q3
    mpq_class c; // exact rational coefficient
    
    bool operator==(const Term& o) const {
        return e[0]==o.e[0] && e[1]==o.e[1] && e[2]==o.e[2] && e[3]==o.e[3];
    }
};

class Poly {
public:
    vector<Term> terms;
    Poly() {}
    Poly(mpq_class c, int e0, int e1, int e2, int e3) {
        if (c != 0) terms.push_back({{e0, e1, e2, e3}, c});
    }
    
    void add(const Poly& o) {
        for(const auto& t : o.terms) {
            bool found = false;
            for(auto& my_t : terms) {
                if(my_t == t) { my_t.c += t.c; found = true; break; }
            }
            if(!found) terms.push_back(t);
        }
        vector<Term> clean;
        for(const auto& t : terms) if(t.c != 0) clean.push_back(t);
        terms = clean;
    }
    
    Poly operator+(const Poly& o) const { Poly res = *this; res.add(o); return res; }
    Poly operator-(const Poly& o) const {
        Poly res = *this;
        for(auto t : o.terms) { t.c = -t.c; Poly temp; temp.terms.push_back(t); res.add(temp); }
        return res;
    }
    Poly operator*(const Poly& o) const {
        Poly res;
        for(const auto& t1 : terms) {
            for(const auto& t2 : o.terms) {
                Poly temp(t1.c * t2.c, t1.e[0]+t2.e[0], t1.e[1]+t2.e[1], t1.e[2]+t2.e[2], t1.e[3]+t2.e[3]);
                res.add(temp);
            }
        }
        return res;
    }
    
    Poly diff(int var) const {
        Poly res;
        for(const auto& t : terms) {
            if(t.e[var] > 0) {
                Poly temp(t.c * mpq_class(t.e[var]), 
                          t.e[0] - (var==0), t.e[1] - (var==1), 
                          t.e[2] - (var==2), t.e[3] - (var==3));
                res.add(temp);
            }
        }
        return res;
    }
    
    string to_msolve_string() const {
        if(terms.empty()) return "0";
        stringstream ss;
        for(size_t i=0; i<terms.size(); ++i) {
            if(i > 0 && terms[i].c > 0) ss << "+";
            ss << terms[i].c.get_str();
            if(terms[i].e[0]>0) ss << "*q0^" << terms[i].e[0];
            if(terms[i].e[1]>0) ss << "*q1^" << terms[i].e[1];
            if(terms[i].e[2]>0) ss << "*q2^" << terms[i].e[2];
            if(terms[i].e[3]>0) ss << "*q3^" << terms[i].e[3];
        }
        return ss.str();
    }
};

// ==========================================
// 2. SOLVER (Q-MATRIX TO MSOLVE)
// ==========================================
Matrix3d quat_to_R(const vector<double>& q) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n < 1e-8) return Matrix3d::Identity();
    Quaterniond quat(q[0]/n, q[1]/n, q[2]/n, q[3]/n);
    return quat.toRotationMatrix();
}

vector<vector<double>> parse_msolve(const string& output) {
    regex e("(-?\\d+)\\s*/\\s*2\\^(\\d+)");
    sregex_iterator iter(output.begin(), output.end(), e);
    sregex_iterator end;
    
    vector<double> floats;
    while (iter != end) {
        double num = stod((*iter)[1]);
        int exp = stoi((*iter)[2]);
        floats.push_back(num * pow(2.0, -exp));
        ++iter;
    }
    
    vector<vector<double>> sols;
    for(size_t i=0; i+7 < floats.size(); i+=8) {
        sols.push_back({floats[i], floats[i+2], floats[i+4], floats[i+6]});
    }
    return sols;
}

void solve_object_space(const MatrixXd& p3d, const MatrixXd& p2d_noisy, const Matrix3d& invK, double& best_cost, double& t_err) {
    int n = p3d.rows();
    
    // Normalization
    Vector3d p3d_mean = p3d.colwise().mean();
    MatrixXd p3d_centered = p3d.rowwise() - p3d_mean.transpose();
    double dist_avg = p3d_centered.rowwise().norm().mean();
    double scale_3d = sqrt(3.0) / dist_avg;
    MatrixXd p3d_norm = p3d_centered * scale_3d;
    
    MatrixXd rays(n, 3);
    for(int i=0; i<n; ++i) {
        Vector3d r = invK * Vector3d(p2d_noisy(i,0), p2d_noisy(i,1), 1.0);
        rays.row(i) = r.normalized();
    }
    
    // GMP Exact Matrices
    typedef Matrix<mpq_class, 3, 3> Matrix3mpq;
    typedef Matrix<mpq_class, 9, 9> Matrix9mpq;
    typedef Matrix<mpq_class, 3, 9> Matrix3x9mpq;
    
    Matrix3mpq W_sum = Matrix3mpq::Zero();
    Matrix3x9mpq sum_WK = Matrix3x9mpq::Zero();
    
    for (int i = 0; i < n; ++i) {
        Matrix3mpq V;
        for(int r=0; r<3; r++) for(int c=0; c<3; c++) V(r,c) = mpq_class(rays(i, r)) * mpq_class(rays(i, c));
        Matrix3mpq W_i = Matrix3mpq::Identity() - V;
        W_sum += W_i;
        
        Matrix3x9mpq K_i = Matrix3x9mpq::Zero();
        for(int j=0; j<3; j++) {
            K_i(0, j) = mpq_class(p3d_norm(i, j)); K_i(1, j+3) = mpq_class(p3d_norm(i, j)); K_i(2, j+6) = mpq_class(p3d_norm(i, j));
        }
        sum_WK += W_i * K_i;
    }
    
    Matrix3x9mpq T_mat = -W_sum.inverse() * sum_WK;
    Matrix9mpq Q_exact = Matrix9mpq::Zero();
    
    for (int i = 0; i < n; ++i) {
        Matrix3mpq V;
        for(int r=0; r<3; r++) for(int c=0; c<3; c++) V(r,c) = mpq_class(rays(i, r)) * mpq_class(rays(i, c));
        Matrix3mpq W_i = Matrix3mpq::Identity() - V;
        
        Matrix3x9mpq K_i = Matrix3x9mpq::Zero();
        for(int j=0; j<3; j++) {
            K_i(0, j) = mpq_class(p3d_norm(i, j)); K_i(1, j+3) = mpq_class(p3d_norm(i, j)); K_i(2, j+6) = mpq_class(p3d_norm(i, j));
        }
        Matrix3x9mpq A_i = W_i * (K_i + T_mat);
        Q_exact += A_i.transpose() * A_i;
    }
    
    // Mini-SymPy Construction
    Poly q0(1, 1,0,0,0), q1(1, 0,1,0,0), q2(1, 0,0,1,0), q3(1, 0,0,0,1);
    Poly R11 = q0*q0 + q1*q1 - q2*q2 - q3*q3;
    Poly R12 = Poly(2,0,0,0,0)*(q1*q2 - q0*q3);
    Poly R13 = Poly(2,0,0,0,0)*(q1*q3 + q0*q2);
    Poly R21 = Poly(2,0,0,0,0)*(q1*q2 + q0*q3);
    Poly R22 = q0*q0 - q1*q1 + q2*q2 - q3*q3;
    Poly R23 = Poly(2,0,0,0,0)*(q2*q3 - q0*q1);
    Poly R31 = Poly(2,0,0,0,0)*(q1*q3 - q0*q2);
    Poly R32 = Poly(2,0,0,0,0)*(q2*q3 + q0*q1);
    Poly R33 = q0*q0 - q1*q1 - q2*q2 + q3*q3;
    Poly r_sym[9] = {R11, R12, R13, R21, R22, R23, R31, R32, R33};
    
    Poly Sq;
    for(int r=0; r<9; ++r) {
        for(int c=0; c<9; ++c) {
            if(Q_exact(r,c) != 0) {
                Sq = Sq + (r_sym[r] * r_sym[c] * Poly(Q_exact(r,c), 0,0,0,0));
            }
        }
    }
    
    Poly grad[4] = {Sq.diff(0), Sq.diff(1), Sq.diff(2), Sq.diff(3)};
    Poly eqs[4];
    eqs[0] = q0*grad[1] - q1*grad[0];
    eqs[1] = q1*grad[2] - q2*grad[1];
    eqs[2] = q2*grad[3] - q3*grad[2];
    eqs[3] = q0*q0 + q1*q1 + q2*q2 + q3*q3 - Poly(1, 0,0,0,0);
    
    // Call msolve via pipe
    ofstream out("grid_test.ms");
    out << "q0,q1,q2,q3\n0\n" 
        << eqs[0].to_msolve_string() << ",\n" << eqs[1].to_msolve_string() << ",\n" 
        << eqs[2].to_msolve_string() << ",\n" << eqs[3].to_msolve_string() << "\n";
    out.close();
    
    // Assuming msolve is in your PATH or current directory. Update as needed.
    string cmd = "./msolve -f grid_test.ms -v 0 -p 64";
    char buffer[128];
    string result = "";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) { cerr << "Error: Could not run msolve pipe." << endl; return; }
    while (fgets(buffer, sizeof(buffer), pipe) != NULL) result += buffer;
    pclose(pipe);
    
    vector<vector<double>> sols = parse_msolve(result);
    if (sols.empty()) cerr << "[WARNING] msolve returned no solutions. Check grid_test.ms." << endl;

    // Evaluate Solutions
    best_cost = INFINITY;
    Vector3d best_t = Vector3d::Zero();
    
    Matrix3d W_n = Matrix3d::Zero();
    vector<Matrix3d> b_terms_W;
    vector<Vector3d> b_terms_p;
    
    for (int i = 0; i < n; ++i) {
        Matrix3d W_i = Matrix3d::Identity() - rays.row(i).transpose() * rays.row(i);
        W_n += W_i;
        b_terms_W.push_back(W_i);
        b_terms_p.push_back(p3d.row(i).transpose());
    }
    Matrix3d Winv = W_n.inverse();
    
    for(auto& q : sols) {
        Matrix3d R_est = quat_to_R(q);
        Vector3d bc = Vector3d::Zero();
        for(int i=0; i<n; ++i) bc += b_terms_W[i] * (-R_est * b_terms_p[i]);
        Vector3d t_est = Winv * bc;
        
        double obj_err = 0;
        for(int i=0; i<n; ++i) {
            Vector3d pc = R_est * p3d.row(i).transpose() + t_est;
            Vector3d v = rays.row(i).transpose();
            obj_err += (pc - v * (v.dot(pc))).squaredNorm();
        }
        
        if (obj_err < best_cost) {
            best_cost = obj_err;
            best_t = t_est;
        }
    }
    t_err = best_t.norm(); // Assuming true t is Zero
}

// ==========================================
// 3. GRID RUNNER (STRESS TEST 50 POINTS)
// ==========================================
int main() {
    cout << "🚀 GENERATING GRID DATA IN C++ (50 POINTS STRESS TEST)..." << endl << endl;

    Matrix3d K;
    K << 647.8, 0, 335.9,
         0, 645.9, 226.0,
         0, 0, 1.0;
    Matrix3d invK = K.inverse();

    vector<double> depths = {10, 100, 1000, 5000};
    vector<double> noises = {0.1, 1.0, 3.0};
    
    const int N = 50; // הנה 50 הנקודות שלנו!
    MatrixXd base_pts = MatrixXd::Random(N, 3) * 10.0;
    base_pts.col(2).setZero(); // נאפס את עמודת Z כדי שהעומק ייקבע לפי הלולאה
    
    default_random_engine gen(42); 

    ofstream out_csv("grid_full_data.csv");
    out_csv << "depth,noise,my_cost,my_err";
    for(int i=0; i<N; i++) out_csv << ",x"<<i<<",y"<<i<<",z"<<i;
    for(int i=0; i<N; i++) out_csv << ",u"<<i<<",v"<<i;
    out_csv << "\n";

    for (double z : depths) {
        for (double sig : noises) {
            MatrixXd p3d_true = base_pts;
            for(int i=0; i<N; i++) p3d_true(i, 2) += z;
            
            Matrix3d R_true = Matrix3d::Identity();
            Vector3d t_true = Vector3d::Zero();
            
            MatrixXd p2d_noisy(N, 2);
            normal_distribution<double> noise_dist(0.0, sig);
            
            for (int i = 0; i < N; ++i) {
                Vector3d p_cam = R_true * p3d_true.row(i).transpose() + t_true;
                double u = (K(0,0) * p_cam(0) / p_cam(2)) + K(0,2) + noise_dist(gen);
                double v = (K(1,1) * p_cam(1) / p_cam(2)) + K(1,2) + noise_dist(gen);
                p2d_noisy.row(i) << u, v;
            }
            
            double my_cost = 0, t_err = 0;
            cout << "  [GMP] Solving Z=" << z << ", Noise=" << sig << " with 50 points..." << flush;
            solve_object_space(p3d_true, p2d_noisy, invK, my_cost, t_err);
            cout << " Done! Cost: " << my_cost << "\n";
            
            out_csv << z << "," << sig << "," << my_cost << "," << t_err;
            for(int i=0; i<N; ++i) out_csv << "," << p3d_true(i,0) << "," << p3d_true(i,1) << "," << p3d_true(i,2);
            for(int i=0; i<N; ++i) out_csv << "," << p2d_noisy(i,0) << "," << p2d_noisy(i,1);
            out_csv << "\n";
        }
    }
    out_csv.close();
    cout << "\n💾 Saved 'grid_full_data.csv' with 50-point datasets.\n";
    return 0;
}