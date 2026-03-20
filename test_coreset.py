import numpy as np
import subprocess
import sympy as sp
import mpmath
import ast
import re
from scipy.spatial.transform import Rotation as R_scipy
import os
import sys
import time
from coreset_booster import pnp_point_to_ray_caratheodory_weights, ray_to_orthonormal_V
from pnp_solver_sympy import solve_object_space, project_points


K = np.array([[647.8, 0, 335.9], [0, 645.9, 226.0], [0, 0, 1.0]])
invK = np.linalg.inv(K)


def run_benchmark():
    print("🚀 --- DYNAMIC PRECISION RUR PIPELINE --- 🚀")
    np.random.seed(42)
    n_points = 200 
    p3d = np.random.rand(n_points, 3) * 10
    p3d[:, 2] += 5.0 
    R_true = R_scipy.from_euler('xyz', [5, -5, 10], degrees=True).as_matrix()
    t_true = np.array([0.5, -0.2, 1.0])
    p2d = project_points(R_true, t_true, p3d)
    p2d += np.random.normal(0, 0.5, p2d.shape)
    
    V_list = []
    for uv in p2d:
        r = invK @ np.array([uv[0], uv[1], 1])
        V_list.append(ray_to_orthonormal_V(r))
    weights_core, idx = pnp_point_to_ray_caratheodory_weights(p3d, np.array(V_list), np.zeros((n_points, 2)))

    
    print("\n🏁 Starting Solver Race (Dynamic Precision)...")
    R_full, t_full, cost_full = solve_object_space(p3d, p2d, weights=None)
    R_core, t_core, cost_core = solve_object_space(p3d, p2d, weights=weights_core)
    
    print("\n🏆 --- RESULTS --- 🏆")
    print(f"Cost (Full)   : {cost_full:.6f}")
    print(f"Cost (Coreset): {cost_core:.6f}")

if __name__ == "__main__":
    run_benchmark()