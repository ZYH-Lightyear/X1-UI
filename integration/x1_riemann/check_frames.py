"""Check transforms against the pinned Riemann geometry, without contacting a robot."""
import numpy as np
from scipy.spatial.transform import Rotation
from riemann_rua.robot.geometry import rotation_of
from frames import arm_base_goal, grasp_goal, table_to_base


def main():
    table = table_to_base([0.2, -0.1, 0.76])
    np.testing.assert_allclose(table @ [0.02, 0.03, 0.04, 1], [0.23, -0.12, 0.8, 1])
    rng = np.random.default_rng(311)
    for p, y, r in rng.uniform(-180, 180, size=(100, 3)):
        goal = grasp_goal(rng.random(3), p, y, r)
        np.testing.assert_allclose(goal[:3, :3], rotation_of(p, y, r), atol=1e-12)
        base_arm, ee_grasp = [grasp_goal(rng.random(3), *rng.uniform(-90, 90, 3)) for _ in range(2)]
        xyz, xyzw = arm_base_goal(goal, table, base_arm, ee_grasp)
        actual = np.eye(4)
        actual[:3, 3] = xyz
        actual[:3, :3] = Rotation.from_quat(xyzw).as_matrix()
        np.testing.assert_allclose(base_arm @ actual @ ee_grasp, table @ goal, atol=1e-12)
    print("100 numerical pose checks passed. Physical calibration not tested.")


if __name__ == "__main__":
    main()
