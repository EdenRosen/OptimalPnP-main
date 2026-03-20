import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
import time

from coreset_booster import pnp_point_to_ray_caratheodory_weights, ray_to_orthonormal_V
from pnp_general import calc_cost_numpy



def run_proof_for_advisor():
    print("🚀 --- ULTIMATE CORESET PROOF: VARYING DATASET SIZES --- 🚀\n")
    
    # נריץ את הניסוי על כמויות הולכות וגדלות של נתונים!
    dataset_sizes = [200, 1000, 5000]
    
    for n_points in dataset_sizes:
        print("="*60)
        print(f"📦 TEST: N = {n_points} POINTS")
        print("="*60)
        
        # 1. הכנת נתונים
        np.random.seed(42 + n_points)
        p3d = np.random.rand(n_points, 3) * 10
        p3d[:, 2] += 5.0 
        rays = np.random.rand(n_points, 3) - 0.5
        rays = np.array([r / np.linalg.norm(r) for r in rays])
        
        V_list = np.array([ray_to_orthonormal_V(r) for r in rays])
        b_list = np.zeros((n_points, 2))
        
        # 2. חישוב הקורסט
        print(f"🔹 Running Caratheodory on {n_points} points...")
        t0 = time.time()
        weights_core, idx = pnp_point_to_ray_caratheodory_weights(p3d, V_list, b_list)
        print(weights_core)
        t_core = time.time() - t0
        coreset_size = len(idx)
        print(f"✅ Coreset computed in {t_core:.3f}s. Selected {coreset_size} points.")
        print(f"   (Data reduced by {(1 - coreset_size/n_points)*100:.2f}%)\n")
        
        # 3. בדיקה מול פוזה רנדומלית "קשוחה"
        R_test = R_scipy.random().as_matrix()
        t_test = np.random.randn(3) * 100 # t גדול כדי שהעלות תהיה משמעותית
        
        print(f"🔄 Testing with a highly Random Pose (R, t)")
        
        t0 = time.time()
        cost_full, pts_full = calc_cost_numpy(p3d, rays, R_test, t_test, weights=None)
        t_cost_full = time.time() - t0
        
        t0 = time.time()
        cost_core, pts_core = calc_cost_numpy(p3d, rays, R_test, t_test, weights=weights_core)
        t_cost_core = time.time() - t0
        
        diff = abs(cost_full - cost_core)
        
        print(f"   ├─ Full Data ({pts_full:4d} pts) : {cost_full:.8f}  (Time: {t_cost_full:.4f}s)")
        print(f"   ├─ Coreset   ({pts_core:4d} pts)  : {cost_core:.8f}  (Time: {t_cost_core:.4f}s)")
        
        if diff < 1e-6:
            print(f"   └─ ✅ PERFECT MATCH! (Diff: {diff:.2e})\n")
        else:
            print(f"   └─ ❌ FAIL! (Diff: {diff:.2e})\n")

if __name__ == "__main__":
    run_proof_for_advisor()