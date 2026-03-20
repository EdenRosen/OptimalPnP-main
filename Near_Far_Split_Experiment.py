import numpy as np
import subprocess
import sympy as sp
import functools
from scipy.spatial.transform import Rotation as R_scipy
import os
import re
import sys
import scipy.io as sio

try:
    sys.set_int_max_str_digits(0)
except AttributeError: pass

from pnp_solver_sympy import solve_object_space, project_points
K = np.array([[647.8, 0, 335.9], [0, 645.9, 226.0], [0, 0, 1.0]])
invK = np.linalg.inv(K)


# ==========================================
# EXPERIMENT: NEAR-FAR SPLIT
# ==========================================
def run_near_far_experiment():
    print("🚀 RUNNING: Near-Far Split Experiment (ULTIMATE EXACT+FAST MODE)")
    print("   Hypothesis: Far points will dominate the cost function, degrading rotation estimation.")
    
    ratios = [1, 5, 10, 50, 100, 500, 1000]
    mat_data = {'experiments': []}
    
    print(f"{'Ratio':<8} | {'My Cost':<15} | {'Rot Err (deg)':<15}")
    print("-" * 45)

    for r in ratios:
        pts_near = np.random.rand(3, 3) - 0.5 
        pts_near[:, 2] = 2.0 + pts_near[:, 2] * 0.1 
        
        pts_far = np.random.rand(3, 3) - 0.5
        pts_far[:, 2] = (2.0 * r) + pts_far[:, 2] * 0.1 
        pts_far[:, 0:2] *= r 
        
        p3d_true = np.vstack([pts_near, pts_far])
        R_true = np.eye(3)
        t_true = np.zeros(3)
        
        p2d_clean = project_points(R_true, t_true, p3d_true)
        np.random.seed(42)
        noise = np.random.normal(0, 1.0, p2d_clean.shape) 
        p2d_noisy = p2d_clean + noise
        
        R_est, t_est, my_cost = solve_object_space(p3d_true, p2d_noisy)
        
        R_diff = R_est @ R_true.T
        tr = np.trace(R_diff)
        tr = np.clip(tr, -1.0, 3.0) 
        ang_rad = np.arccos((tr - 1) / 2)
        rot_err_deg = np.degrees(ang_rad)
        
        exp_entry = {'ratio': r, 'p3d': p3d_true, 'p2d_noisy': p2d_noisy, 'my_cost': my_cost, 'rot_err': rot_err_deg}
        mat_data['experiments'].append(exp_entry)
        
        print(f"{r:<8} | {my_cost:.4e}       | {rot_err_deg:.4f}")

    sio.savemat('near_far_data.mat', {
        'ratios': ratios,
        'p3d_all': [e['p3d'] for e in mat_data['experiments']],
        'p2d_all': [e['p2d_noisy'] for e in mat_data['experiments']],
        'my_cost_all': [e['my_cost'] for e in mat_data['experiments']],
        'rot_err_all': [e['rot_err'] for e in mat_data['experiments']],
        'K': K
    })
    print("\n💾 Saved 'near_far_data.mat'. Now run MATLAB.")

if __name__ == "__main__":
    run_near_far_experiment()