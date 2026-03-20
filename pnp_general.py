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

try: sys.set_int_max_str_digits(0)
except AttributeError: pass

K = np.array([[647.8, 0, 335.9], [0, 645.9, 226.0], [0, 0, 1.0]])
invK = np.linalg.inv(K)

def quat_to_R(q):
    n = np.linalg.norm(q)
    return np.eye(3) if n < 1e-8 else R_scipy.from_quat([q[1]/n, q[2]/n, q[3]/n, q[0]/n]).as_matrix()

def project_points(R, t, p3d):
    p3d_cam = (R @ p3d.T).T + t.reshape(1,3)
    p2d = p3d_cam[:, :2] / p3d_cam[:, 2:]
    return (K[:2,:2] @ p2d.T).T + K[:2,2]

# ===========================================
# Helpers for testing and benchmarking
# ===========================================

def calc_cost_numpy(p3d, rays, R, t, weights=None):
    """ מחשב את השגיאה הגיאומטרית הטהורה - מרחק נקודה לקרן """
    n = len(p3d)
    if weights is None:
        weights = np.ones(n)
        
    cost = 0.0
    active_points = 0
    
    for i in range(n):
        if weights[i] < 1e-12: 
            continue # מדלגים על משקל אפס
            
        active_points += 1
        v = rays[i]
        P_cam = R @ p3d[i] + t
        proj = v * np.dot(v, P_cam)
        err_sq = np.sum((P_cam - proj)**2)
        cost += weights[i] * err_sq
        
    return cost, active_points

# ==========================================
# Solver auxiliaires
# ==========================================

def equations_for_pnp(p3d, p2d, weights):
    valid_mask = weights > 1e-9
    p3d_valid = p3d[valid_mask]
    p2d_valid = p2d[valid_mask]
    weights_valid = weights[valid_mask]
    n_valid = len(p3d_valid)
    
    p3d_mean = np.average(p3d_valid, axis=0, weights=weights_valid)
    p3d_centered = p3d_valid - p3d_mean
    dist_avg = np.mean(np.linalg.norm(p3d_centered, axis=1))
    scale_3d = np.sqrt(3) / dist_avg
    p3d_norm = p3d_centered * scale_3d
    
    rays = [invK @ np.array([uv[0], uv[1], 1]) for uv in p2d_valid]
    rays = [r / np.linalg.norm(r) for r in rays]
    
    W = np.zeros((3,3))
    for i in range(n_valid): W += weights_valid[i] * (np.eye(3) - np.outer(rays[i], rays[i]))
    Winv = np.linalg.inv(W)
    
    sum_VK = np.zeros((3, 9))
    for i in range(n_valid):
        V_i = np.eye(3) - np.outer(rays[i], rays[i])
        p = p3d_norm[i]
        K_i = np.zeros((3, 9)); K_i[0, 0:3] = p; K_i[1, 3:6] = p; K_i[2, 6:9] = p
        sum_VK += weights_valid[i] * (V_i @ K_i)
        
    T_mat = - Winv @ sum_VK
    
    Q = np.zeros((9, 9))
    for i in range(n_valid):
        V_i = np.eye(3) - np.outer(rays[i], rays[i])
        p = p3d_norm[i]
        K_i = np.zeros((3, 9)); K_i[0, 0:3] = p; K_i[1, 3:6] = p; K_i[2, 6:9] = p
        A_i = V_i @ (K_i + T_mat)
        Q += weights_valid[i] * (A_i.T @ A_i)
    


    # # ודא שהמיפוי הזה מיושם בדיוק כך (שים לב לסימנים!)
    # M = np.zeros((4, 4))
    # # אלכסון
    # M[0,0] = Q[0,0] + Q[4,4] + Q[8,8]
    # M[1,1] = Q[0,0] - Q[4,4] - Q[8,8]
    # M[2,2] = -Q[0,0] + Q[4,4] - Q[8,8]
    # M[3,3] = -Q[0,0] - Q[4,4] + Q[8,8]

    # # מחוץ לאלכסון (Horn mapping)
    # M[0,1] = Q[7,5] - Q[5,7]; M[0,2] = Q[2,6] - Q[6,2]; M[0,3] = Q[3,1] - Q[1,3]
    # M[1,2] = Q[1,3] + Q[3,1]; M[1,3] = Q[6,2] + Q[2,6]; M[2,3] = Q[5,7] + Q[7,5]

    # # סימטריה
    # for i in range(4):
    #     for j in range(i+1, 4):
    #         M[j,i] = M[i,j]
    # # --- 3. בניית משוואות SymPy (דרגה 2) ---
    # q_vars = sp.symbols('q0 q1 q2 q3')
    # q0, q1, q2, q3 = q_vars
    
    # # עיגול לשלמים (סקאלה של 1000) כדי ש-SymPy יטוס
    # def to_rat(x): return sp.nsimplify(x, tolerance=1e-8, rational=True)
    # M_sp = sp.Matrix([[to_rat(x) for x in row] for row in M])
    
    # # הנגזרת של q.T * M * q היא ליניארית: grad = 2 * M * q
    # grad = 2 * M_sp * sp.Matrix(q_vars)





    # q0, q1, q2, q3 = q_vars
    # eqs = [
    #     sp.expand(q0*grad[1] - q1*grad[0]),
    #     sp.expand(q1*grad[2] - q2*grad[1]),
    #     sp.expand(q2*grad[3] - q3*grad[2]),
    #     q0**2 + q1**2 + q2**2 + q3**2 - 1
    # ]
    # print(grad,'\n')
    # print(eqs)
    # print(f"✅ Generated {len(eqs)} equations.")
    # print(f"📊 Max terms in equation: {max([len(sp.Add.make_args(e)) for e in eqs])}")
    
    # return eqs, rays








    q0,q1,q2,q3 = sp.symbols('q0 q1 q2 q3')
    R11 = q0**2 + q1**2 - q2**2 - q3**2; R12 = 2*(q1*q2 - q0*q3); R13 = 2*(q1*q3 + q0*q2)
    R21 = 2*(q1*q2 + q0*q3); R22 = q0**2 - q1**2 + q2**2 - q3**2; R23 = 2*(q2*q3 - q0*q1)
    R31 = 2*(q1*q3 - q0*q2); R32 = 2*(q2*q3 + q0*q1); R33 = q0**2 - q1**2 - q2**2 + q3**2
    r_sym = sp.Matrix([R11, R12, R13, R21, R22, R23, R31, R32, R33])
    
    def to_rat(x): return sp.Integer(int(round(float(x) * 1)))
    # def to_rat(x): return sp.Integer(int(round(float(x) * 1)))
    # def to_rat(x): return sp.nsimplify(round(float(x), 2), rational=True)
    # def to_rat(x): return sp.nsimplify(x, tolerance=1e-8, rational=True)
    Q_rat = sp.Matrix(9, 9, [to_rat(x) for x in Q.flatten()])
    print(Q_rat)
    Sq = (r_sym.T * Q_rat * r_sym)[0]
    
    grad = [sp.diff(Sq, x) for x in [q0,q1,q2,q3]]
    eqs = [
        q0*grad[1]-q1*grad[0],
        q1*grad[2]-q2*grad[1],
        q2*grad[3]-q3*grad[2],
        q0**2+q1**2+q2**2+q3**2-1
    ]
    print(eqs)
    return eqs, rays

def find_best_solution(quaternions, p3d, p2d, rays, weights):
    if (len(quaternions) == 0):
        print(" ⚠️  No quaternion was found by the solver")
        return np.eye(3), np.zeros(3), np.inf

    valid_mask = weights > 1e-9
    p3d_valid = p3d[valid_mask]
    weights_valid = weights[valid_mask]

    print(f" Finding best solution among {len(quaternions)} quaternions...")
    best_obj_err = np.inf
    best_R = np.eye(3)
    best_t = np.zeros(3)

    W_sum = np.zeros((3, 3))
    for i in range(len(rays)):
        v = rays[i].reshape(3, 1)
        # Projection matrix onto the space orthogonal to the ray
        W_i = weights_valid[i] * (np.eye(3) - v @ v.T)
        W_sum += W_i
    
    Winv_full = np.linalg.inv(W_sum)
    
    rays_full = [invK @ np.array([uv[0], uv[1], 1]) for uv in p2d]
    rays_full = [r / np.linalg.norm(r) for r in rays_full]
    
    for q in quaternions:
        q_norm = np.linalg.norm(q)
        q = q / q_norm
        R_est = quat_to_R(q)
        
        # 2. Solve for optimal t: (Sum W_i) * t = -Sum (W_i * R * P_i)
        rhs = np.zeros((3, 1))
        for i in range(len(p3d_valid)):
            v = rays[i].reshape(3, 1)
            W_i = weights_valid[i] * (np.eye(3) - v @ v.T)
            # Apply rotation to the 3D point
            rotated_p = (R_est @ p3d_valid[i].reshape(3, 1))
            rhs += W_i @ rotated_p
        
        # The optimal translation
        t_est = -(Winv_full @ rhs).flatten()
        
        # בדיקת שגיאה
        obj_err = 0
        for i in range(len(p3d)):
            pc = R_est @ p3d[i] + t_est
            v = rays_full[i]
            # שגיאת מרחק מקרן אופטית
            obj_err += weights[i] * np.sum((pc - v * np.dot(v, pc))**2)
        
        if obj_err < best_obj_err:
            best_obj_err = obj_err
            best_R = R_est
            best_t = t_est
    return best_R, best_t, best_obj_err

def main():
    print("pnp_general.py main function - this file is not meant to be run directly")

if __name__ == "__main__":
    main()