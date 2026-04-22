import numpy as np
import json
from scipy.spatial.transform import Rotation as R_scipy

# generates one example test to run PNP solvers on
def generate_test_unit(n_points=50, noise_std=0.5):
    # camera intrinsic matrix
    K = np.array([
        [647.8, 0.0,   335.9],
        [0.0,   645.9, 226.0],
        [0.0,   0.0,   1.0]
    ])
    
    # create random 3D points
    p3d = np.random.rand(n_points, 3) * 10
    p3d[:, 2] += 5.0
    
    # give random camera position and orientation (translation + rotation)
    R_true = R_scipy.from_euler('xyz', np.random.uniform(-15, 15, 3), degrees=True).as_matrix()
    t_true = np.array([0.5, -0.2, 1.0]) + np.random.normal(0, 0.1, 3)
    
    # project 3D points to 2D image
    pc = (R_true @ p3d.T).T + t_true
    p2d = (K[:2, :2] @ (pc[:, :2] / pc[:, 2:]).T).T + K[:2, 2]
    
    # add gaussian noise to 2D points
    p2d += np.random.normal(0, noise_std, p2d.shape)
    
    return {
        "p3d": p3d.tolist(),
        "p2d": p2d.tolist(),
        "R": R_true.tolist(),
        "t": t_true.tolist()
    }

def main():
    N_UNITS = 3  # number of test cases to generate
    data = []
    
    print(f"Generating {N_UNITS} test units...")
    
    for i in range(N_UNITS):
        data.append(generate_test_unit())
        
    output_path = "test_data.json"
    with open(output_path, "w") as f:
        json.dump(data, f, indent=4)
        
    print(f"Created {N_UNITS} test units in '{output_path}'")
    print("Each unit contains: p3d (3D points), p2d (2D points), R (True Rotation), t (True Translation)")

if __name__ == "__main__":
    main()