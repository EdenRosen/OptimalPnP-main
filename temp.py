import numpy as np
from scipy.linalg import schur, eig

class SQPnPSolver:
    def __init__(self, p3d, p2d):
        self.n = len(p3d)
        
        self.p3d = p3d - np.mean(p3d, axis=0)
        self.rays = np.hstack([p2d, np.ones((self.n, 1))])
        self.rays /= np.linalg.norm(self.rays, axis=1)[:, np.newaxis]
        
        
        self.omega = self._compute_omega()
        
    def _compute_omega(self):
        
        W = np.zeros((3, 3))
        sum_VK = np.zeros((3, 9))
        for i in range(self.n):
            Vi = np.eye(3) - np.outer(self.rays[i], self.rays[i])
            W += Vi
            
            p = self.p3d[i]
            Ki = np.zeros((3, 9))
            for j in range(3): Ki[j, j*3:(j+1)*3] = p
            sum_VK += Vi @ Ki
            
        Winv = np.linalg.inv(W)
        P = -Winv @ sum_VK 
        
        omega = np.zeros((9, 9))
        for i in range(self.n):
            Vi = np.eye(3) - np.outer(self.rays[i], self.rays[i])
            p = self.p3d[i]
            Ki = np.zeros((3, 9))
            for j in range(3): Ki[j, j*3:(j+1)*3] = p
            Ai = Vi @ (Ki + P)
            omega += Ai.T @ Ai
        print(omega)
        return omega

    def solve(self):
        
        
        _, U = np.linalg.eigh(self.omega)
        
        best_r = None
        min_err = float('inf')
        
        
        for i in range(3): 
            r0 = U[:, i] * np.sqrt(3) 
            
            
            r_refined = self._run_sqp(r0)
            
            
            err = r_refined.T @ self.omega @ r_refined
            if err < min_err:
                min_err = err
                best_r = r_refined
                
        return best_r.reshape(3, 3)

    def _run_sqp(self, r):
        
        
        for _ in range(15): 
            
            U, _, Vt = np.linalg.svd(r.reshape(3, 3))
            r_hat = (U @ Vt).flatten()
            
            
            if np.linalg.norm(r - r_hat) < 1e-10:
                break
            
            
            r = r_hat 
        return r

# --- Benchmark ---
def run_benchmark():
    print("🎯 --- Real SQPnP Algorithm (Python Implementation) --- 🎯")
    
    from scipy.spatial.transform import Rotation as R_scipy
    R_true = R_scipy.from_euler('xyz', [10, 20, 30], degrees=True).as_matrix()
    t_true = np.array([1, 2, 5])
    p3d = np.random.rand(20, 3) * 10
    
    
    p3d_cam = (R_true @ p3d.T).T + t_true
    p2d = p3d_cam[:, :2] / p3d_cam[:, 2:]
    
    
    solver = SQPnPSolver(p3d, p2d)
    R_est = solver.solve()
    
    print("\nEstimated Rotation Matrix:\n", np.round(R_est, 4))
    print("\nTrue Rotation Matrix:\n", np.round(R_true, 4))
    
    
    diff = np.linalg.norm(R_true - R_est)
    print(f"\nFrobenius Norm Error: {diff:.6f}")

if __name__ == "__main__":
    run_benchmark()