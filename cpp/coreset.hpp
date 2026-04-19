/**
 * @file coreset.hpp
 * @brief Implementation of the Fast Caratheodory Algorithm for Data Reduction.
 *
 * This header provides a recursive Divide and Conquer implementation of 
 * Caratheodory's Theorem. It is used to reduce a large set of N weighted points 
 * in D-dimensional space to a sparse "Coreset" of at most D+1 points, while 
 * perfectly preserving the weighted mean (the first moment) of the set.
 */

#pragma once
#include <vector>
#include <cmath>
#include <Eigen/Dense>
#include <Eigen/SVD>

using namespace Eigen;
using namespace std;

/** * @typedef Scalar
 * @brief Using 'long double' (80-bit or 128-bit precision) to minimize 
 * cumulative rounding errors during recursive weight redistributions.
 */
typedef long double Scalar;
typedef Matrix<Scalar, Dynamic, Dynamic> MatrixXS;
typedef Matrix<Scalar, Dynamic, 1> VectorXS;

/**
 * @brief Base Caratheodory Step: Reduces k points to d+1 points.
 * * This function finds a non-trivial linear combination of the points that 
 * sums to zero (using the Null Space). It then shifts the weights along 
 * this null vector until at least one weight becomes zero.
 * * @param P Matrix of k points (rows) in d dimensions (columns).
 * @param u Vector of k current weights.
 * @return Updated weight vector with at most d+1 non-zero entries.
 */
VectorXS caratheodory_base(const MatrixXS& P, VectorXS u) {
    int d = P.cols();
    
    // Iterate until the number of points with non-zero weights is <= d+1
    while (true) {
        vector<int> active;
        for (int i = 0; i < u.size(); ++i) {
            if (u(i) > 1e-16L) active.push_back(i);
        }
        
        int k = active.size();
        if (k <= d + 1) break; // Reached the theoretical limit

        // Step 1: Center points relative to the last active point to find the Null Space
        MatrixXS A(k - 1, d);
        for (int i = 0; i < k - 1; ++i) {
            A.row(i) = P.row(active[i]) - P.row(active[k - 1]);
        }

        // Step 2: Solve A^T * v = 0 using SVD to find a vector in the kernel
        JacobiSVD<MatrixXS> svd(A.transpose(), ComputeFullV);
        VectorXS v_null = svd.matrixV().col(d);

        // Step 3: Reconstruct the full null vector v (sum of v components must be 0)
        VectorXS v(k);
        v.head(k - 1) = v_null;
        v(k - 1) = -v_null.sum(); 

        // Step 4: Find the optimal step size 'alpha' to eliminate at least one weight
        // alpha = min(u_i / v_i) for all v_i > 0
        Scalar alpha = 1e30L;
        for (int i = 0; i < k; ++i) {
            if (v(i) > 1e-12L) { 
                alpha = min(alpha, u(active[i]) / v(i));
            }
        }

        // Step 5: Update weights: u_new = u - alpha * v
        for (int i = 0; i < k; ++i) {
            u(active[i]) -= alpha * v(i);
            // Numerical cleanup to snap tiny values to absolute zero
            if (u(active[i]) < 1e-15L) u(active[i]) = 0.0L;
        }
    }
    return u;
}

/**
 * @brief Fast Recursive Caratheodory (Divide and Conquer).
 * * Instead of running the O(N^2) base algorithm on the full set, we partition
 * the data into small groups, reduce each group to its mean, and recurse.
 * This reduces complexity to O(N * d^2), making it feasible for millions of points.
 * * @param P The full dataset matrix (N x D).
 * @param u The initial weight vector (usually 1/N for all points).
 * @param target_size The desired number of points (usually D+1).
 * @return A sparse weight vector representing the Coreset.
 */
VectorXS fast_caratheodory(const MatrixXS& P, VectorXS u, int target_size) {
    int n = P.rows();
    int d = P.cols();

    // Extract currently active points (those with weight > 0)
    vector<int> active;
    for (int i = 0; i < n; ++i) {
        if (u(i) > 1e-15L) active.push_back(i);
    }

    // Base case: if active set is small enough, return weights
    if (active.size() <= target_size) {
        return u;
    }

    // Step 1: Partition active points into m = 2d + 2 groups
    int m = 2 * d + 2;
    int chunk_size = ceil((double)active.size() / m);
    int num_groups = ceil((double)active.size() / chunk_size);
    
    MatrixXS group_means = MatrixXS::Zero(num_groups, d);
    VectorXS group_weights = VectorXS::Zero(num_groups);

    // Step 2: Aggregate each group into a single representative mean point
    for (int i = 0; i < num_groups; ++i) {
        int start = i * chunk_size;
        int end = min((int)active.size(), (i + 1) * chunk_size);

        Scalar sum_w = 0;
        Matrix<Scalar, 1, Dynamic> mean = Matrix<Scalar, 1, Dynamic>::Zero(d);
        for (int j = start; j < end; ++j) {
            mean += u(active[j]) * P.row(active[j]);
            sum_w += u(active[j]);
        }
        
        if (sum_w > 0) {
            group_means.row(i) = mean / sum_w;
            group_weights(i) = sum_w;
        }
    }

    // Step 3: Reduce the group means using the base Caratheodory step
    VectorXS reduced_weights = caratheodory_base(group_means, group_weights);

    // Step 4: Redistribute the new weights back to the original points
    VectorXS new_u = VectorXS::Zero(n);
    for (int i = 0; i < num_groups; ++i) {
        if (reduced_weights(i) > 1e-15L) {
            Scalar ratio = reduced_weights(i) / group_weights(i);
            int start = i * chunk_size;
            int end = min((int)active.size(), (i + 1) * chunk_size);
            for (int j = start; j < end; ++j) {
                new_u(active[j]) = u(active[j]) * ratio;
            }
        }
    }

    // Step 5: Recurse until the global target size is reached
    return fast_caratheodory(P, new_u, target_size);
}
