import numpy as np
import sympy as sp
from sympy.polys.polytools import groebner
import subprocess
import ast
import re
import sys
import platform


# ====================================
# Msolve Solver
# ====================================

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
def solve_with_msolve(equations):
    polys = [str(sp.expand(sp.together(e).as_numer_denom()[0])).replace("**","^") for e in equations]
    
    # constructing the msolve input format
    clean_polys = [str(p).replace(" ", "").strip() for p in polys]
    polys_block = ",\n".join(clean_polys)
    vars_line = "q0,q1,q2,q3"
    field_line = "0"
    msolve_input = f"{vars_line}\n{field_line}\n{polys_block}\n"

    out_txt = run_msolve_pipeline(msolve_input)

    # processing the output to extract the RUR parametrization
    start_idx = out_txt.find('[')
    end_idx = out_txt.rfind(']') + 1
    
    if start_idx == -1:
        print("  [ERROR] Could not find RUR in msolve output!")
        return []
        
    rur_str = out_txt[start_idx:end_idx]
    safe_str = re.sub(r'(-?\s*\d+\s*/\s*2\^\d+)', r'"\1"', rur_str)
    raw_list = ast.literal_eval(safe_str)

    # data fix for new version of msolve that adds an extra nesting level
    raw_list = raw_list[1][1]
    for i in range(len(raw_list)):
        raw_list[i] = [raw_list[i][j][0] for j in range(len(raw_list[0]))]
    
    def to_float(item):
        if isinstance(item, list):
            return [to_float(x) for x in item]
        
        elif isinstance(item, str):
            if '/' in item:
                num_str, denom_str = item.split('/')
                num = float(num_str.replace(" ", ""))
                exp = int(denom_str.split('^')[1].strip())
                return num / (2.0**exp)
            return float(item)
        
        else:
            return float(item)
    
    quaternions = to_float(raw_list)
    
    return quaternions

# ====================================
# SymPy Solvers
# ====================================

def solve_with_sympy(equations):
    q0, q1, q2, q3 = sp.symbols('q0 q1 q2 q3')
    
    try:
        initial_guess = [1, 0, 0, 0] 
        sol = sp.nsolve(equations, (q0, q1, q2, q3), initial_guess)
        return [[float(v) for v in sol]]
    except Exception as e:
        print(f"❌ SymPy Solver failed: {e}")
        return []

def solve_with_sympy_exact(equations):
    q0, q1, q2, q3 = sp.symbols('q0 q1 q2 q3')
    try:
        solutions = sp.solve(equations, (q0, q1, q2, q3), dict=True)
        
        results = []
        for s in solutions:
            res = [float(s[q0]), float(s[q1]), float(s[q2]), float(s[q3])]
            results.append(res)
        return results
    except Exception as e:
        print(f"❌ SymPy Exact Solver failed: {e}")
        return []
    
def solve_with_sympy_poly(equations):
    q0, q1, q2, q3 = sp.symbols('q0 q1 q2 q3')
    try:
        solutions = sp.solve_poly_system(equations, q0, q1, q2, q3)
        return [[float(v) for v in sol] for sol in solutions]
    except Exception as e:
        print(f"❌ SymPy Poly Solver failed: {e}")
        return []

def solve_with_sympy_poly_optimized(equations):
    vars = sp.symbols('q0 q1 q2 q3')
    try:
        print(" ⏳ Step 1/3: Converting equations to Polynomial objects...")
        poly_eqs = [sp.Poly(e, *vars, domain='QQ') for e in equations]
        
        print(" ⏳ Step 2/3: Computing Groebner Basis (This is the heavy part)...")
        # פקודה זו היא הלב של הפתרון, כאן בדרך כלל זה נתקע
        basis = groebner(poly_eqs, *vars, order='lex')
        print(" ✅ Step 2/3: Finished Groebner Basis computation.")
        
        print(" ⏳ Step 3/3: Extracting roots from basis...")
        # כאן SymPy פותר את המערכת המפושטת
        solutions = sp.solve_poly_system(basis, *vars)
        
        return [[float(v) for v in sol] for sol in solutions]
    except Exception as e:
        print(f"❌ Failed: {e}")
        return []

def solve_with_sympy_fast(equations):
    q0, q1, q2, q3 = sp.symbols('q0 q1 q2 q3')
    
    # We provide multiple initial guesses to find different potential solutions
    # The first one is the "no rotation" identity [1, 0, 0, 0]
    guesses = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.5, 0.5, 0.5, 0.5]
    ]
    
    results = []
    for guess in guesses:
        try:
            # nsolve is the numerical solver - it's MUCH faster than solve_poly_system
            sol = sp.nsolve(equations, (q0, q1, q2, q3), guess, tol=1e-6)
            q_sol = [float(v) for v in sol]
            # Avoid duplicates
            if not any(np.allclose(q_sol, r, atol=1e-3) for r in results):
                results.append(q_sol)
        except:
            continue # If one guess fails to converge, try the next
            
    return results