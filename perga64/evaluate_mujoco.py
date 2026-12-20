"""Run evaluate_realism with the MuJoCo physics world (mujoco_world.MujocoWorld) in place of the kinematic one.

Same arguments as evaluate_realism.py.
"""

from . import evaluate_realism, mujoco_world

if __name__ == "__main__":
    evaluate_realism.world = mujoco_world.world
    evaluate_realism.main()
