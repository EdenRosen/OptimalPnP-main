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
import platform

from pnp_general import equations_for_pnp, find_best_solution, project_points

MSOLVE_PIPE = "/mnt/c/Users/user/Desktop/PnP_Project/OptimalPnP-main/msolve_pipe_wsl.py"

# runs msolve in a universal way that works on both Windows and Linux, using WSL if on Windows. Communicates via stdin/stdout pipes.
def run_msolve_pipeline(msolve_input):
    # different command for Windows (using WSL) vs Linux
    is_windows = platform.system() == "Windows"
    cmd = ["python3", MSOLVE_PIPE]
    if is_windows:
        cmd = ["wsl"] + cmd

    # the pipe
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    stdout, stderr = process.communicate(input=msolve_input)
    
    if process.returncode != 0:
        print(f"Error: {stderr}", file=sys.stderr)
    return stdout

# Solves the PnP problem given 3D points and 2D projections, returning R,t and cost
def solve_object_space(p3d, p2d, weights=None):
    n_points = len(p3d)
    if weights is None: weights = np.ones(n_points)
    # Generate the polynomial equations for PnP
    eqs, rays = equations_for_pnp(p3d, p2d, weights)
    polys = [str(sp.expand(sp.together(e).as_numer_denom()[0])).replace("**","^") for e in eqs]
    
    # constructing the msolve input format
    clean_polys = [str(p).replace(" ", "").strip() for p in polys]
    polys_block = ",\n".join(clean_polys)
    vars_line = "q0,q1,q2,q3"
    field_line = "0"
    msolve_input = f"{vars_line}\n{field_line}\n{polys_block}\n"

    print(f" Running msolve...")
    t_start_msolve = time.perf_counter()
    # out_txt = run_msolve_pipeline(msolve_input)

    cache_file = "msolve_output_cache.txt"

    # בדיקה: האם הקובץ כבר קיים?
    if os.path.exists(cache_file):
        print(f" 💾 Loading msolve output from cache: {cache_file}")
        with open(cache_file, "r") as f:
            out_txt = f.read()
    else:
        print(f" 🚀 Cache not found. Running msolve solver...")
        # הרצה של הסולבר המקורי
        out_txt = run_msolve_pipeline(msolve_input)
        
        # שמירת התוצאה לקובץ בפעם הראשונה
        with open(cache_file, "w") as f:
            f.write(out_txt)
        print(f" ✅ Output saved to {cache_file} for future runs.")


    t_end_msolve = time.perf_counter()
    msolve_duration = t_end_msolve - t_start_msolve
    print(f" ✅ Msolve finished in {msolve_duration:.4f}s")


    # processing the output to extract the RUR parametrization
    start_idx = out_txt.find('[')
    end_idx = out_txt.rfind(']') + 1
    
    if start_idx == -1:
        print("  [ERROR] Could not find RUR in msolve output!")
        return np.eye(3), np.zeros(3), np.inf
        
    rur_str = out_txt[start_idx:end_idx]
    safe_str = re.sub(r'(-?\s*\d+\s*/\s*2\^\d+)', r'"\1"', rur_str)
    raw_list = ast.literal_eval(safe_str)

    # data fix for new version of msolve that adds an extra nesting level
    raw_list = raw_list[1][1]
    for i in range(len(raw_list)):
        raw_list[i] = [raw_list[i][j][0] for j in range(len(raw_list[0]))]
    
    # ממיר הכל רקורסיבית לאובייקטי mpmath ללא איבוד דיוק
    def to_float(item):
        if isinstance(item, list):
            # מטפל ברשימות מקוננות (רקורסיה)
            return [to_float(x) for x in item]
        
        elif isinstance(item, str):
            # מטפל בפורמט השברים של msolve: "num / 2^exp"
            if '/' in item:
                num_str, denom_str = item.split('/')
                num = float(num_str.replace(" ", ""))
                # חילוץ המעריך מתוך ה-2^exp
                exp = int(denom_str.split('^')[1].strip())
                return num / (2.0**exp)
            return float(item)
        
        else:
            return float(item)
    
    quaternions = to_float(raw_list)
    
    # Evaluate the candidate solutions and find the best one
    best_R, best_t, best_obj_err = find_best_solution(quaternions, p3d, rays, weights)
    return best_R, best_t, best_obj_err


def run_benchmark():
    print("🚀 --- Eden's PnP solver test (using msolve) --- 🚀")
    np.random.seed(42)
    n_points = 50
    p3d = np.random.rand(n_points, 3) * 10
    p3d[:, 2] += 5.0 
    R_true = R_scipy.from_euler('xyz', [5, -5, 10], degrees=True).as_matrix()
    t_true = np.array([0.5, -0.2, 1.0])
    p2d = project_points(R_true, t_true, p3d)
    p2d += np.random.normal(0, 0.5, p2d.shape)

    R_est, t_est, obj_cost = solve_object_space(p3d, p2d, weights=None)
    
    print("\n🏆 --- RESULTS --- 🏆")
    print(f"R:\n{R_est}\nt:\n{t_est}\n")
    print(f"Cost: {obj_cost:.6f}")

if __name__ == "__main__":
    run_benchmark()