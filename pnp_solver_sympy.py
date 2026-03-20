import numpy as np
import sympy as sp
from scipy.spatial.transform import Rotation as R_scipy
from sympy.polys.polytools import groebner
import time

from pnp_general import equations_for_pnp, find_best_solution, project_points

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


# Solves the PnP problem given 3D points and 2D projections, returning R,t and cost
def solve_object_space(p3d, p2d, weights=None):
    n_points = len(p3d)
    if weights is None: weights = np.ones(n_points)
    # Generate the polynomial equations for PnP
    eqs, rays = equations_for_pnp(p3d, p2d, weights)
    
    print(f" Running SymPy polynomial solving...")
    t_start_sympy = time.perf_counter()
    raw_list = solve_with_sympy_fast(eqs)
    print(raw_list)
    t_end_sympy = time.perf_counter()
    sympy_duration = t_end_sympy - t_start_sympy
    print(f" ✅ SymPy solving finished in {sympy_duration:.4f}s")

    # Evaluate the candidate solutions and find the best one
    best_R, best_t, best_obj_err = find_best_solution(raw_list, p3d, p2d, rays, weights)
    return best_R, best_t, best_obj_err

def run_benchmark():
    print("🚀 --- Eden's PnP solver test (using SymPy) --- 🚀")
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
    
    # print(f"R:\n{R_true}\nt:\n{t_true}\n")
    

if __name__ == "__main__":
    run_benchmark()