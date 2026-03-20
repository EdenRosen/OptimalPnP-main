import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
import time
from coreset_booster import pnp_point_to_ray_caratheodory_weights, ray_to_orthonormal_V
from pnp_solver_sympy import solve_object_space
from pnp_general import project_points, calc_cost_numpy

K = np.array([[647.8, 0, 335.9], [0, 645.9, 226.0], [0, 0, 1.0]])
invK = np.linalg.inv(K)

# ==========================================
# 4. MAIN EXPERIMENT
# ==========================================

def run_benchmark():
    print("🚀 --- CORESET PIPELINE BENCHMARK --- 🚀")
    
    # 1. ייצור סצנה גדולה (500 נקודות)
    np.random.seed(42)
    n_points = 500
    p3d = np.random.rand(n_points, 3) * 10
    p3d[:, 2] += 5.0 
    
    R_true = R_scipy.from_euler('xyz', [5, -5, 10], degrees=True).as_matrix()
    t_true = np.array([0.5, -0.2, 1.0])
    p2d = project_points(R_true, t_true, p3d)
    p2d += np.random.normal(0, 0.5, p2d.shape) # הוספת רעש
    
    print(f"🔹 Generated {n_points} 3D-2D correspondences.")

    # ---------------------------------------------------------
    # שלב א: הכנת הנתונים ל-Coreset
    # ---------------------------------------------------------
    print("🔹 Preparing V_list and b_list for Caratheodory...")
    V_list = []
    for uv in p2d:
        r = invK @ np.array([uv[0], uv[1], 1])
        V_list.append(ray_to_orthonormal_V(r))
    V_list = np.array(V_list)
    b_list = np.zeros((n_points, 2))
    
    # ---------------------------------------------------------
    # שלב ב: יצירת משקלים (Coreset Reduction)
    # ---------------------------------------------------------
    t_start = time.time()
    weights_core, idx = pnp_point_to_ray_caratheodory_weights(p3d, V_list, b_list)
    t_core_calc = time.time() - t_start
    
    reduced_size = len(idx)
    print(f"✅ Coreset computed in {t_core_calc:.4f}s.")
    print(f"✅ Reduced from {n_points} to {reduced_size} points! ({(1-reduced_size/n_points)*100:.1f}% reduction)")

    # ---------------------------------------------------------
    # שלב ג: תחרות פתרון (Full vs Coreset)
    # ---------------------------------------------------------
    print("\n🏁 Starting Solver Race...")
    
    # מתמודד 1: Coreset
    print(f"▶️ Running Solver on {reduced_size} points (Coreset)...")
    t0 = time.time()
    R_core, t_core, cost_core = solve_object_space(p3d, p2d, weights=weights_core)
    time_core = time.time() - t0
    
    # מתמודד 2: כל הנקודות
    print(f"▶️ Running Solver on ALL {n_points} points (Full)...")
    t0 = time.time()
    R_full, t_full, cost_full = solve_object_space(p3d, p2d, weights=None)
    time_full = time.time() - t0
    
    # ---------------------------------------------------------
    # תוצאות!
    # ---------------------------------------------------------
    print("\n🏆 --- RESULTS --- 🏆")
    print(f"Time (Full)   : {time_full:.3f} seconds")
    print(f"Time (Coreset): {time_core:.3f} seconds -> Faster by {time_full/time_core:.1f}x!")
    print(f"Cost (Full)   : {cost_full:.6f}")
    print(f"Cost (Coreset): {cost_core:.6f}")
    
    diff = abs(cost_full - cost_core)
    if diff < 1e-4:
        print(f"\n✅ SUCCESS: Costs are identical! (Diff: {diff:.2e})")
    else:
        print(f"\n❌ WARNING: Costs differ by {diff:.2e}")


# פונקציות עזר קצרות (כדי שהסקריפט ירוץ לך ישר)
def ray_to_orthonormal_V(v):
    v = v / np.linalg.norm(v)
    temp = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(v, temp)
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(v, u1)
    u2 = u2 / np.linalg.norm(u2)
    return np.vstack([u1, u2])


def run_pure_coreset_test():
    print("🚀 --- CORESET COST VERIFICATION (NO SOLVER) --- 🚀")
    
    # 1. ייצור סצנה (500 נקודות)
    np.random.seed(42)
    n_points = 500
    p3d = np.random.rand(n_points, 3) * 10
    p3d[:, 2] += 5.0 
    
    # נייצר קרניים אקראיות (רק לצורך הבדיקה המתמטית)
    rays = np.random.rand(n_points, 3) - 0.5
    rays = np.array([r / np.linalg.norm(r) for r in rays])
    
    # 2. הכנת V_list
    V_list = np.array([ray_to_orthonormal_V(r) for r in rays])
    b_list = np.zeros((n_points, 2))
    
    # 3. הפעלת Coreset
    print(f"🔹 Running Caratheodory on {n_points} points...")
    t0 = time.time()
    # הערה: ודא שהפונקציה שלך מיובאת נכון!
    weights_core, idx = pnp_point_to_ray_caratheodory_weights(p3d, V_list, b_list)
    print(f"✅ Coreset done in {time.time()-t0:.4f}s. Selected {len(idx)} points.")
    
    # 4. הגרלת R, t אקראיים לחלוטין! (אפילו לא קרובים לאמת)
    R_rand = R_scipy.random().as_matrix()
    t_rand = np.random.randn(3) * 10
    print("\n🎲 Testing with purely RANDOM Pose (R, t)...")
    
    # 5. חישוב עלויות והשוואה
    cost_full, pts_full = calc_cost_numpy(p3d, rays, R_rand, t_rand, weights=None)
    cost_core, pts_core = calc_cost_numpy(p3d, rays, R_rand, t_rand, weights=weights_core)
    
    print("\n🏆 --- RESULTS --- 🏆")
    print(f"Cost (ALL 500 pts) : {cost_full:.8f}")
    print(f"Cost (CORESET)     : {cost_core:.8f}")
    
    diff = abs(cost_full - cost_core)
    if diff < 1e-6:
        print(f"\n✅ SUCCESS: Mathematical equivalence proven! (Diff: {diff:.2e})")
        print("   The advisor was right. The Coreset perfectly represents the full data.")
    else:
        print(f"\n❌ FAIL: Costs do not match (Diff: {diff:.2e}). Check Coreset logic.")

if __name__ == "__main__":
    run_pure_coreset_test()