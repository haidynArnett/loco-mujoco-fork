import mujoco
from mujoco import MjSpec

from .unitreeH1 import UnitreeH1


class MjxUnitreeH1(UnitreeH1):

    mjx_enabled = True
    
    def __init__(self, timestep=0.002, n_substeps=5, arm_self_collision=False, **kwargs):
        # opt-in option, default off (model unchanged): primitive arm-vs-body collision geoms, see
        # _add_arm_self_collision. Set before super().__init__, which calls _modify_spec_for_mjx.
        self._arm_self_collision = bool(arm_self_collision)
        if "model_option_conf" not in kwargs.keys():
            model_option_conf = dict(iterations=2, ls_iterations=4, disableflags=mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
        else:
            model_option_conf = kwargs["model_option_conf"]
            del kwargs["model_option_conf"]
        super().__init__(timestep=timestep, n_substeps=n_substeps, model_option_conf=model_option_conf, **kwargs)

    def _modify_spec_for_mjx(self, spec: MjSpec):
        """
        Mjx is bad in handling many complex contacts. To speed-up simulation significantly we apply
        some changes to the XML:
            1. Replace the complex foot meshes with primitive shapes. Here, one foot mesh is replaced with
               two capsules.
            2. Disable all contacts except the ones between feet and the floor.

        Args:
            spec (MjSpec): Mujoco specification.

        Returns:
            Modified Mujoco specification.

        """

        # --- 1. remove old feet and add new ones ---
        # remove original foot meshes
        for g in spec.geoms:
            if g.name in ["right_foot", "left_foot"]:
                spec.delete(g)

        # --- 2. Make all geoms have contype and conaffinity of 0 ---
        for g in spec.geoms:
            g.contype = 0
            g.conaffinity = 0

        # --- 3. add primitive foot shapes ---
        back_foot_attr = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, quat=[1.0, 0.0, 1.0, 0.0], pos=[-0.03, 0.0, -0.05],
                              size=[0.015, 0.025, 0.0], rgba=[1.0, 1.0, 1.0, 0.2], contype=0, conaffinity=0)
        front_foot_attr = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, quat=[1.0, 1.0, 0.0, 0.0], pos=[0.15, 0.0, -0.054],
                               size=[0.02, 0.025, 0.0], rgba=[1.0, 1.0, 1.0, 0.2], contype=0, conaffinity=0)

        r_foot_b = [body for body in spec.bodies if body.name == "right_ankle_link"][0]
        r_foot_b.add_geom(name="right_foot1", **back_foot_attr)
        r_foot_b.add_geom(name="right_foot2", **front_foot_attr)

        l_foot_b = [body for body in spec.bodies if body.name == "left_ankle_link"][0]
        l_foot_b.add_geom(name="left_foot1", **back_foot_attr)
        l_foot_b.add_geom(name="left_foot2", **front_foot_attr)

        # --- 4. Define specific contact pairs ---
        spec.add_pair(geomname1="floor", geomname2="right_foot1")
        spec.add_pair(geomname1="floor", geomname2="right_foot2")
        spec.add_pair(geomname1="floor", geomname2="left_foot1")
        spec.add_pair(geomname1="floor", geomname2="left_foot2")
        spec.add_pair(geomname1="right_foot1", geomname2="left_foot1")
        spec.add_pair(geomname1="right_foot1", geomname2="left_foot2")
        spec.add_pair(geomname1="right_foot2", geomname2="left_foot1")
        spec.add_pair(geomname1="right_foot2", geomname2="left_foot2")

        # --- 5. (opt-in, default off) primitive arm self-collision geoms ---
        if getattr(self, "_arm_self_collision", False):
            spec = self._add_arm_self_collision(spec)

        return spec

    # collision bits of the opt-in arm self-collision geoms. Arm geoms only have contype bits, body geoms only
    # conaffinity bits, so an arm geom collides only with body geoms: not with another arm geom, not with the
    # floor or the feet (contype = conaffinity = 0 after step 2; their contacts are the explicit pairs above).
    ARM_COLL_BIT_UPPER = 2  # torso and pelvis
    ARM_COLL_BIT_LOWER = 4  # hip roll housings and thighs

    # (body, geom name, type, size, fromto or pos) in the body frame. Sizes are fitted to the h1.xml collision
    # meshes of each body: mesh bounding boxes and
    # the 5-95 % vertex spread around the main axis. Left and right are mirror images (y -> -y).
    ARM_COLL_ARM_GEOMS = [
        # upper arm: shoulder yaw link, from 13 cm below the shoulder roll joint to the elbow joint
        ("left_shoulder_yaw_link", "left_upper_arm_coll", "capsule", 0.04, (0.0, 0.0, -0.01, 0.0185, 0.0, -0.198)),
        ("right_shoulder_yaw_link", "right_upper_arm_coll", "capsule", 0.04, (0.0, 0.0, -0.01, 0.0185, 0.0, -0.198)),
        # forearm + hand: elbow link, mesh x -0.04..0.316 (hand at x = 0.3)
        ("left_elbow_link", "left_forearm_coll", "capsule", 0.035, (0.0, 0.0, -0.012, 0.28, 0.0, -0.012)),
        ("right_elbow_link", "right_forearm_coll", "capsule", 0.035, (0.0, 0.0, -0.012, 0.28, 0.0, -0.012)),
    ]
    ARM_COLL_BODY_GEOMS = [
        # torso column (mesh x -0.073..0.073, y -0.105..0.105 below the shoulders): two vertical capsules side by side
        ("torso_link", "torso_left_coll", "capsule", 0.07, (0.0, 0.035, 0.07, 0.0, 0.035, 0.40)),
        ("torso_link", "torso_right_coll", "capsule", 0.07, (0.0, -0.035, 0.07, 0.0, -0.035, 0.40)),
        # pelvis (mesh x -0.069..0.069, y -0.153..0.153, z -0.085..0.008): one capsule along y
        ("pelvis", "pelvis_coll", "capsule", 0.055, (0.0, -0.09, -0.04, 0.0, 0.09, -0.04)),
        # hip roll motor housings (below the pelvis, either side of the crotch): spheres
        ("left_hip_roll_link", "left_hip_roll_coll", "sphere", 0.055, (-0.012, -0.009, 0.0)),
        ("right_hip_roll_link", "right_hip_roll_coll", "sphere", 0.055, (-0.012, 0.009, 0.0)),
        # thighs: hip pitch link, from the pitch joint (housing leans medially) to 4 cm above the knee joint
        ("left_hip_pitch_link", "left_thigh_coll", "capsule", 0.055, (0.005, -0.045, 0.0, 0.015, 0.0, -0.36)),
        ("right_hip_pitch_link", "right_thigh_coll", "capsule", 0.055, (0.005, 0.045, 0.0, 0.015, 0.0, -0.36)),
    ]

    @classmethod
    def _add_arm_self_collision(cls, spec: MjSpec) -> MjSpec:
        """
        Adds primitive collision geoms so that the upper arms collide with the torso and the pelvis, and the
        forearms with the torso, the pelvis, the hip roll housings and the thighs. Contacts are frictionless
        (condim 1: one constraint row each); the geoms add no mass (every H1 body has an explicit inertial).

        Args:
            spec (MjSpec): Mujoco specification (after the MJX changes above).

        Returns:
            Modified Mujoco specification.

        """
        bodies = {b.name: b for b in spec.bodies}
        upper, lower = cls.ARM_COLL_BIT_UPPER, cls.ARM_COLL_BIT_LOWER
        for i, (body, name, gtype, radius, where) in enumerate(cls.ARM_COLL_ARM_GEOMS + cls.ARM_COLL_BODY_GEOMS):
            is_arm = i < len(cls.ARM_COLL_ARM_GEOMS)
            if is_arm:
                contype, conaffinity = (upper | lower if "forearm" in name else upper), 0
            else:
                contype, conaffinity = 0, (upper if body in ("torso_link", "pelvis") else lower)
            attr = dict(name=name, contype=contype, conaffinity=conaffinity, condim=1, group=3,
                        rgba=[1.0, 0.2, 0.2, 0.3], margin=0.0, gap=0.0)
            if gtype == "capsule":
                attr.update(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[radius, 0.0, 0.0], fromto=list(where))
            else:
                attr.update(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0.0, 0.0], pos=list(where))
            bodies[body].add_geom(**attr)
        return spec
