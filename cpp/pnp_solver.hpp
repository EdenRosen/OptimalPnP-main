/**
 * @file pnp_solver.hpp
 * @brief Robust PnP Solver using exact rational arithmetic (GMP) and Gröbner basis (msolve).
 * * This module implements a weighted Object-Space PnP solver. It constructs a 
 * quadratic cost function using exact rational numbers to prevent numerical 
 * drift, converts the problem into a system of polynomial equations, and 
 * solves for the optimal quaternion using the msolve library.
 */

#pragma once
#include <iostream>
#include <vector>
#include <regex>
#include <fstream>
#include <gmpxx.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include "mini_sympy.hpp" // Symbolic engine for C++ polynomial manipulation

using namespace Eigen;
using namespace std;

// Fixed path to the msolve binary - update this according to your local environment
const string MSOLVE_BINARY = "./msolve";

/**
 * @brief Converts a quaternion vector to a 3x3 Rotation Matrix.
 * @param q A vector containing [q0, q1, q2, q3].
 * @return 3x3 Rotation Matrix (Matrix3d).
 */
Matrix3d quat_to_R(const vector<double>& q) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n < 1e-8) return Matrix3d::Identity();
    // Eigen uses (w, x, y, z) constructor for quaternions
    Quaterniond quat(q[0]/n, q[1]/n, q[2]/n, q[3]/n);
    return quat.toRotationMatrix();
}

/**
 * @brief Parses the output string from the msolve solver.
 * Uses Regex to extract rational solutions in the form of "num / 2^exp".
 * @param output The raw string output from the msolve process.
 * @return A vector of candidate solution quaternions.
 */
vector<vector<double>> parse_msolve(const string& output) {
    regex e("(-?\\d+)\\s*/\\s*2\\^(\\d+)");
    sregex_iterator iter(output.begin(), output.end(), e), end;
    vector<double> floats;
    while (iter != end) {
        // Convert rational string to double: numerator * 2^(-exponent)
        floats.push_back(stod((*iter)[1]) * pow(2.0, -stoi((*iter)[2])));
        ++iter;
    }
    vector<vector<double>> sols;
    // Every 8 numbers in the output correspond to 4 quaternion components (real/imaginary parts)
    for(size_t i=0; i+7 < floats.size(); i+=8) {
        sols.push_back({floats[i], floats[i+2], floats[i+4], floats[i+6]});
    }
    return sols;
}

/**
 * @brief Core PnP Solver using Coreset-weighted points and Exact Arithmetic.
 * * @param p3d N3 Matrix of 3D object points.
 * @param p2d_noisy Nx2 Matrix of observed 2D image points.
 * @param invK Inverse of the camera intrinsic matrix.
 * @param weights A vector of size N containing Coreset-derived weights (sparse).
 * @param best_cost [Output] The minimum reprojection error found.
 * @param best_t [Output] The optimal translation vector.
 */
void solve_pnp(const MatrixXd& p3d, const MatrixXd& p2d_noisy, const Matrix3d& invK, 
               const vector<double>& weights, double& best_cost, Vector3d& best_t) {
    
    int n = p3d.rows();
    
    // --- STEP 1: Data Normalization ---
    // Centering and scaling 3D points to unit variance improves numerical stability in lifting
    Vector3d p3d_mean = p3d.colwise().mean();
    MatrixXd p3d_centered = p3d.rowwise() - p3d_mean.transpose();
    double dist_avg = p3d_centered.rowwise().norm().mean();
    double scale_3d = sqrt(3.0) / dist_avg;
    MatrixXd p3d_norm = p3d_centered * scale_3d;
    
    // Transform 2D pixels into normalized image-plane rays
    MatrixXd rays(n, 3);
    for(int i=0; i<n; ++i) {
        rays.row(i) = (invK * Vector3d(p2d_noisy(i,0), p2d_noisy(i,1), 1.0)).normalized();
    }
    
    // --- STEP 2: Weighted Exact Matrix Construction (GMP) ---
    // We use mpq_class (rational) to represent the cost function without floating-point errors
    typedef Matrix<mpq_class, 3, 3> Matrix3mpq;
    typedef Matrix<mpq_class, 9, 9> Matrix9mpq;
    typedef Matrix<mpq_class, 3, 9> Matrix3x9mpq;
    
    Matrix3mpq W_sum = Matrix3mpq::Zero();
    Matrix3x9mpq sum_WK = Matrix3x9mpq::Zero();
    
    // Aggregate weighted projection matrices
    for (int i = 0; i < n; ++i) {
        if(weights[i] <= 1e-15) continue; // Optimization: skip points excluded by Coreset
        mpq_class w_i(weights[i]);

        // Build the projection matrix V_i = ray * ray^T
        Matrix3mpq V;
        for(int r=0; r<3; r++) for(int c=0; c<3; c++) V(r,c) = mpq_class(rays(i, r)) * mpq_class(rays(i, c));
        
        // W_i = I - V_i represents the distance from a point to the ray
        Matrix3mpq W_i = Matrix3mpq::Identity() - V;
        W_sum += w_i * W_i;
        
        // Construct K_i matrix (the kronecker-like expansion of p3D)
        Matrix3x9mpq K_i = Matrix3x9mpq::Zero();
        for(int j=0; j<3; j++) {
            K_i(0, j) = mpq_class(p3d_norm(i, j)); 
            K_i(1, j+3) = mpq_class(p3d_norm(i, j)); 
            K_i(2, j+6) = mpq_class(p3d_norm(i, j));
        }
        sum_WK += w_i * (W_i * K_i);
    }
    
    // Analytic translation: t = -inv(sum W) * sum(W * R * p)
    Matrix3x9mpq T_mat = -W_sum.inverse() * sum_WK;
    Matrix9mpq Q_exact = Matrix9mpq::Zero();
    
    // Final quadratic form matrix Q representing the object-space error
    for (int i = 0; i < n; ++i) {
        if(weights[i] <= 1e-15) continue;
        mpq_class w_i(weights[i]);

        Matrix3mpq V;
        for(int r=0; r<3; r++) for(int c=0; c<3; c++) V(r,c) = mpq_class(rays(i, r)) * mpq_class(rays(i, c));
        Matrix3mpq W_i = Matrix3mpq::Identity() - V;
        
        Matrix3x9mpq K_i = Matrix3x9mpq::Zero();
        for(int j=0; j<3; j++) {
            K_i(0, j) = mpq_class(p3d_norm(i, j)); 
            K_i(1, j+3) = mpq_class(p3d_norm(i, j)); 
            K_i(2, j+6) = mpq_class(p3d_norm(i, j));
        }
        Matrix3x9mpq A_i = W_i * (K_i + T_mat);
        Q_exact += w_i * (A_i.transpose() * A_i);
    }
    
    // --- STEP 3: Symbolic Polynomial System Construction ---
    // Define the quaternion rotation symbolically to extract the cost polynomial
    Poly q0(1, 1,0,0,0), q1(1, 0,1,0,0), q2(1, 0,0,1,0), q3(1, 0,0,0,1);
    
    // Rotation matrix elements as polynomials of the quaternion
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
    
    // Build the objective function Sq = r^T * Q * r
    Poly Sq;
    for(int r=0; r<9; ++r) {
        for(int c=0; c<9; ++c) {
            if(Q_exact(r,c) != 0) Sq = Sq + (r_sym[r] * r_sym[c] * Poly(Q_exact(r,c), 0,0,0,0));
        }
    }
    
    // Construct the polynomial system: 3 Gradient relations + 1 Unit Constraint
    Poly grad[4] = {Sq.diff(0), Sq.diff(1), Sq.diff(2), Sq.diff(3)};
    Poly eqs[4] = {
        q0*grad[1] - q1*grad[0], 
        q1*grad[2] - q2*grad[1], 
        q2*grad[3] - q3*grad[2], 
        q0*q0 + q1*q1 + q2*q2 + q3*q3 - Poly(1, 0,0,0,0)
    };
    
    // Export system to msolve input format
    ofstream out("grid_test.ms");
    out << "q0,q1,q2,q3\n0\n" 
        << eqs[0].to_msolve_string() << ",\n" 
        << eqs[1].to_msolve_string() << ",\n" 
        << eqs[2].to_msolve_string() << ",\n" 
        << eqs[3].to_msolve_string() << "\n";
    out.close();
    
    // --- STEP 4: Solving via external msolve binary ---
    string cmd = MSOLVE_BINARY + " -f grid_test.ms -v 0 -p 64";
    char buffer[128]; string result = "";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) { cerr << "Error: Could not open pipe to msolve." << endl; return; }
    while (fgets(buffer, sizeof(buffer), pipe) != NULL) result += buffer;
    pclose(pipe);
    
    vector<vector<double>> sols = parse_msolve(result);
    
    // --- STEP 5: Solution Disambiguation (Final Cost Evaluation) ---
    best_cost = INFINITY;
    best_t = Vector3d::Zero();
    Matrix3d W_n = Matrix3d::Zero();
    vector<Matrix3d> b_terms_W; vector<Vector3d> b_terms_p;
    
    // Precompute full system matrices for global cost check
    for (int i = 0; i < n; ++i) {
        Matrix3d W_i = Matrix3d::Identity() - rays.row(i).transpose() * rays.row(i);
        W_n += W_i; 
        b_terms_W.push_back(W_i); 
        b_terms_p.push_back(p3d.row(i).transpose());
    }
    Matrix3d Winv = W_n.inverse();
    
    // Test each candidate solution from msolve
    for(auto& q : sols) {
        Matrix3d R_est = quat_to_R(q); 
        Vector3d bc = Vector3d::Zero();
        for(int i=0; i<n; ++i) bc += b_terms_W[i] * (-R_est * b_terms_p[i]);
        
        Vector3d t_est = Winv * bc; // Calculate optimal translation for this rotation
        
        // Compute total squared residual across ALL points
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
}
