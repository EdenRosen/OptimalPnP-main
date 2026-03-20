import numpy as np
from scipy.linalg import schur, eig

class SQPnPSolver:
    def __init__(self, p3d, p2d):
        self.n = len(p3d)
        # 1. נרמול נקודות (בדומה ל-PnPSolver::PnPSolver בקוד המקור)
        self.p3d = p3d - np.mean(p3d, axis=0)
        self.rays = np.hstack([p2d, np.ones((self.n, 1))])
        self.rays /= np.linalg.norm(self.rays, axis=1)[:, np.newaxis]
        
        # בניית Omega (המרכיב המרכזי שמופיע בשורה 46 בקוד ה-C++)
        self.omega = self._compute_omega()
        
    def _compute_omega(self):
        # חישוב t אופטימלי כפונקציה של r
        W = np.zeros((3, 3))
        sum_VK = np.zeros((3, 9))
        for i in range(self.n):
            Vi = np.eye(3) - np.outer(self.rays[i], self.rays[i])
            W += Vi
            # בניית K_i (מטריצת המבנה של הנקודה התלת-ממדית)
            p = self.p3d[i]
            Ki = np.zeros((3, 9))
            for j in range(3): Ki[j, j*3:(j+1)*3] = p
            sum_VK += Vi @ Ki
            
        Winv = np.linalg.inv(W)
        P = -Winv @ sum_VK # מטריצת ההשלכה מ-r ל-t
        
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
        # 2. מציאת ניחוש התחלתי (שורות 79-84 בקוד ה-C++)
        # לוקחים את הוקטורים העצמיים של אומגה
        _, U = np.linalg.eigh(self.omega)
        
        best_r = None
        min_err = float('inf')
        
        # סריקת הווקטורים העצמיים ה"מועמדים"
        for i in range(3): # בדרך כלל בודקים את ה-3 הנמוכים ביותר
            r0 = U[:, i] * np.sqrt(3) # סקאלה לפי הסטנדרט של SQPnP
            
            # 3. הרצת ה-SQP (שורות 133-145 בקוד ששלחת)
            r_refined = self._run_sqp(r0)
            
            # חישוב שגיאה: r^T * Omega * r
            err = r_refined.T @ self.omega @ r_refined
            if err < min_err:
                min_err = err
                best_r = r_refined
                
        return best_r.reshape(3, 3)

    def _run_sqp(self, r):
        # זהו מימוש פשוט של SolveSQPSystem (שורות 203-253)
        # במציאות SQPnP משתמש ב-Jacobian של האילוצים
        for _ in range(15): # מקסימום 15 איטרציות
            # הטלה למרחב הסיבוב הקרוב ביותר (Nearest Rotation Matrix)
            U, _, Vt = np.linalg.svd(r.reshape(3, 3))
            r_hat = (U @ Vt).flatten()
            
            # בדיקת התכנסות
            if np.linalg.norm(r - r_hat) < 1e-10:
                break
            
            # עדכון הדרגתי (במקור משתמשים ב-Step delta)
            r = r_hat 
        return r

# --- Benchmark ---
def run_benchmark():
    print("🎯 --- Real SQPnP Algorithm (Python Implementation) --- 🎯")
    # יצירת נתונים סינתטיים
    from scipy.spatial.transform import Rotation as R_scipy
    R_true = R_scipy.from_euler('xyz', [10, 20, 30], degrees=True).as_matrix()
    t_true = np.array([1, 2, 5])
    p3d = np.random.rand(20, 3) * 10
    
    # הקרנה
    p3d_cam = (R_true @ p3d.T).T + t_true
    p2d = p3d_cam[:, :2] / p3d_cam[:, 2:]
    
    # פתרון
    solver = SQPnPSolver(p3d, p2d)
    R_est = solver.solve()
    
    print("\nEstimated Rotation Matrix:\n", np.round(R_est, 4))
    print("\nTrue Rotation Matrix:\n", np.round(R_true, 4))
    
    # בדיקת שגיאה
    diff = np.linalg.norm(R_true - R_est)
    print(f"\nFrobenius Norm Error: {diff:.6f}")

if __name__ == "__main__":
    run_benchmark()