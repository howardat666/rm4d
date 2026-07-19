import numpy as np

from .base import RobotBase
from .assets import FRANKA_URDF


class Franka(RobotBase):
    ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
    FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
    TCP_LINK_NAME = "panda_grasptarget"

    def __init__(self, simulator, base_pos=None, base_orn=None, urdf_fn=None):
        super().__init__(simulator, base_pos, base_orn)
        self.urdf_fn = urdf_fn or FRANKA_URDF
        self._robot_id = self.sim.bullet_client.loadURDF(
            self.urdf_fn, self.base_pos, self.base_orn, useFixedBase=True)

        self._read_urdf_joint_layout()
        self.home_conf = np.array([
            -0.017792060227770554,
            -0.7601235411041661,
            0.019782607023391807,
            -2.342050140544315,
            0.029840531355804868,
            1.5411935298621688,
            0.7534486589746342,
        ])

        limits = [
            self.sim.bullet_client.getJointInfo(self.robot_id, joint_id)[8:10]
            for joint_id in self.arm_joint_ids
        ]
        self._joint_limits = np.asarray(limits, dtype=float)

        self.reset_joint_pos(self.home_conf)
        for finger_id in self._finger_joint_ids:
            self.sim.bullet_client.resetJointState(self.robot_id, finger_id, 0.04)

    @staticmethod
    def _decode(value):
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    def _read_urdf_joint_layout(self):
        bc = self.sim.bullet_client
        joint_info = [
            bc.getJointInfo(self.robot_id, joint_id)
            for joint_id in range(bc.getNumJoints(self.robot_id))
        ]
        joint_name_to_id = {
            self._decode(info[1]): joint_id
            for joint_id, info in enumerate(joint_info)
        }
        link_name_to_id = {
            self._decode(info[12]): joint_id
            for joint_id, info in enumerate(joint_info)
        }

        missing = [name for name in self.ARM_JOINT_NAMES if name not in joint_name_to_id]
        if missing:
            raise ValueError(
                f"URDF {self.urdf_fn!r} is missing Franka arm joints: {missing}")

        self._arm_joint_ids = [joint_name_to_id[name] for name in self.ARM_JOINT_NAMES]
        self._finger_joint_ids = [
            joint_name_to_id[name]
            for name in self.FINGER_JOINT_NAMES
            if name in joint_name_to_id
        ]

        if self.TCP_LINK_NAME not in link_name_to_id:
            raise ValueError(
                f"URDF {self.urdf_fn!r} is missing TCP link {self.TCP_LINK_NAME!r}")
        self._end_effector_link_id = link_name_to_id[self.TCP_LINK_NAME]

        movable = [
            (int(info[3]), joint_id)
            for joint_id, info in enumerate(joint_info)
            if int(info[3]) >= 0
        ]
        movable.sort()
        self._movable_joint_ids = [joint_id for _, joint_id in movable]
        movable_index = {
            joint_id: dof_index
            for dof_index, joint_id in enumerate(self._movable_joint_ids)
        }
        self._arm_dof_indices = [movable_index[joint_id] for joint_id in self._arm_joint_ids]

        self._parent_link = {
            joint_id: int(info[16])
            for joint_id, info in enumerate(joint_info)
        }
        self._collision_link_ids = [
            link_id
            for link_id in [-1] + list(range(len(joint_info)))
            if bc.getCollisionShapeData(self.robot_id, link_id)
        ]
        self._excluded_self_collision_pairs = set()
        for child_link, parent_link in self._parent_link.items():
            self._excluded_self_collision_pairs.add(
                frozenset((child_link, parent_link)))
            grandparent_link = self._parent_link.get(parent_link)
            if grandparent_link is not None:
                self._excluded_self_collision_pairs.add(
                    frozenset((child_link, grandparent_link)))

    @property
    def range_radius(self) -> float:
        return 1.05

    @property
    def range_z(self) -> float:
        return 1.35

    @property
    def end_effector_link_id(self):
        return self._end_effector_link_id

    @property
    def robot_id(self):
        return self._robot_id

    @property
    def arm_joint_ids(self):
        return self._arm_joint_ids

    @property
    def finger_joint_ids(self):
        return self._finger_joint_ids

    @property
    def skeleton_link_ids(self):
        return self._arm_joint_ids

    @property
    def joint_limits(self):
        return self._joint_limits

    def in_self_collision(self):
        bc = self.sim.bullet_client
        for first_index, first_link in enumerate(self._collision_link_ids):
            for second_link in self._collision_link_ids[first_index + 1:]:
                if frozenset((first_link, second_link)) in self._excluded_self_collision_pairs:
                    continue
                if bc.getClosestPoints(
                        self.robot_id, self.robot_id, 0.0,
                        linkIndexA=first_link, linkIndexB=second_link):
                    return True
        return False

    def _movable_joint_positions(self):
        bc = self.sim.bullet_client
        return [
            bc.getJointState(self.robot_id, joint_id)[0]
            for joint_id in self._movable_joint_ids
        ]

    def get_jacobian(self):
        positions = self._movable_joint_positions()
        zero_vec = [0.0] * len(positions)
        jac_t, jac_r = self.sim.bullet_client.calculateJacobian(
            self.robot_id,
            self.end_effector_link_id,
            [0.0, 0.0, 0.0],
            positions,
            zero_vec,
            zero_vec,
        )
        jac = np.concatenate([np.asarray(jac_t), np.asarray(jac_r)], axis=0)
        return jac[:, self._arm_dof_indices]

    def _do_inverse_kinematics(
            self, pos, quat, start_q, rest_q, n_iterations, threshold):
        self.reset_joint_pos(start_q)

        lower_limits = []
        upper_limits = []
        joint_ranges = []
        rest_poses = []
        arm_by_joint_id = {
            joint_id: arm_index
            for arm_index, joint_id in enumerate(self.arm_joint_ids)
        }

        for joint_id in self._movable_joint_ids:
            if joint_id in arm_by_joint_id:
                arm_index = arm_by_joint_id[joint_id]
                lower = float(self.joint_limits[arm_index, 0])
                upper = float(self.joint_limits[arm_index, 1])
                rest = float(rest_q[arm_index])
            else:
                info = self.sim.bullet_client.getJointInfo(self.robot_id, joint_id)
                lower = float(info[8])
                upper = float(info[9])
                rest = float(np.clip(0.04, lower, upper))

            lower_limits.append(lower)
            upper_limits.append(upper)
            joint_ranges.append(upper - lower)
            rest_poses.append(rest)

        full_joint_positions = self.sim.bullet_client.calculateInverseKinematics(
            self.robot_id,
            self.end_effector_link_id,
            pos,
            quat,
            lowerLimits=lower_limits,
            upperLimits=upper_limits,
            jointRanges=joint_ranges,
            restPoses=rest_poses,
            maxNumIterations=n_iterations,
            residualThreshold=threshold,
        )
        full_joint_positions = np.asarray(full_joint_positions)
        return full_joint_positions[self._arm_dof_indices]
