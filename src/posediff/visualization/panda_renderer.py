import math
import mujoco
import numpy as np

from typing import Optional
from dataclasses import dataclass

# The Franka Panda of MuJoCo Menagerie (scripts/download_panda_model.sh). Its body frames are the link frames of
# posediff.kinematics.PandaKinematics, so a pose (joint angles, base rotation and translation in the camera frame)
# renders where its keypoints are.

FINGER_OPENING = 0.03  # metres per finger, the clips do not track the gripper

# camera axes are x right, y down, z forward (OpenCV); MuJoCo cameras look along -z with y up
OPENCV_TO_MUJOCO = np.diag([1.0, -1.0, -1.0])


@dataclass
class ViewCamera:
    rotation: np.ndarray  # 3, 3: view camera axes (x right, y down, z forward) in the real camera's frame
    position: np.ndarray  # 3: in the real camera's frame
    width:    int
    height:   int
    # perspective with these intrinsics (fx, fy, cx, cy in pixels), or orthographic showing this many metres
    # top to bottom
    intrinsics:   Optional[np.ndarray] = None
    ortho_height: Optional[float]      = None

    def project(self, points: np.ndarray) -> np.ndarray:
        """Real-camera-frame points to pixels of this view; points are ..., 3"""
        local = (points - self.position) @ self.rotation  # ..., 3

        if self.ortho_height is not None:
            pixels_per_metre = self.height / self.ortho_height

            return np.stack([
                self.width / 2 + local[..., 0] * pixels_per_metre,
                self.height / 2 + local[..., 1] * pixels_per_metre,
            ], axis=-1)

        fx, fy, cx, cy = self.intrinsics

        return np.stack([
            cx + fx * local[..., 0] / local[..., 2],
            cy + fy * local[..., 1] / local[..., 2],
        ], axis=-1)


class PandaRenderer:
    """Offscreen renders of the Panda at a given pose, seen from a ViewCamera"""

    def __init__(self, model_path: str, color: Optional[tuple[float, float, float]] = None, max_size: int = 1600):
        spec = mujoco.MjSpec.from_file(model_path)

        spec.visual.global_.offwidth = max_size
        spec.visual.global_.offheight = max_size

        spec.worldbody.add_camera(name='view')
        spec.worldbody.add_light(
            pos=[0.0, 0.0, 3.0],
            dir=[0.0, 0.0, -1.0],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.5, 0.5, 0.5]
        )

        # tinted copy, keeping the model's light and dark parts apart
        if color is not None:
            for material in spec.materials:
                brightness = float(np.mean(material.rgba[:3]))
                material.rgba[:3] = np.array(color) * (0.35 + 0.65 * brightness)

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.camera_id = self.model.camera('view').id
        self.renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    def _renderer(self, height: int, width: int) -> mujoco.Renderer:
        if (height, width) not in self.renderers:
            self.renderers[(height, width)] = mujoco.Renderer(self.model, height, width)

        return self.renderers[(height, width)]

    def render(
        self,
        joint_angles: np.ndarray,
        base_rotation: np.ndarray,
        base_translation: np.ndarray,
        view: ViewCamera
    ) -> tuple[np.ndarray, np.ndarray]:
        """RGB (height, width, 3, uint8) and a mask of the robot's pixels with their depth (inf elsewhere)"""
        self.data.qpos[:7] = joint_angles
        self.data.qpos[7:9] = FINGER_OPENING
        mujoco.mj_kinematics(self.model, self.data)

        # the robot stays at the world origin; the view camera moves into the robot's base frame instead
        camera_rotation = base_rotation.T @ view.rotation @ OPENCV_TO_MUJOCO
        camera_position = base_rotation.T @ (view.position - base_translation)

        camera_quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(camera_quaternion, camera_rotation.flatten())

        self.model.cam_pos[self.camera_id] = camera_position
        self.model.cam_quat[self.camera_id] = camera_quaternion

        # a perspective view renders a canvas centred on the principal point, then crops it to the image
        if view.ortho_height is not None:
            self.model.cam_projection[self.camera_id] = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
            self.model.cam_fovy[self.camera_id] = view.ortho_height
            canvas_width, canvas_height, crop_x, crop_y = view.width, view.height, 0, 0

        else:
            fx, fy, cx, cy = view.intrinsics
            canvas_width = 2 * math.ceil(max(cx, view.width - cx))
            canvas_height = 2 * math.ceil(max(cy, view.height - cy))
            crop_x = round(canvas_width / 2 - cx)
            crop_y = round(canvas_height / 2 - cy)

            self.model.cam_projection[self.camera_id] = mujoco.mjtProjection.mjPROJ_PERSPECTIVE
            self.model.cam_fovy[self.camera_id] = math.degrees(2 * math.atan(canvas_height / 2 / fy))

        mujoco.mj_camlight(self.model, self.data)
        renderer = self._renderer(canvas_height, canvas_width)
        renderer.update_scene(self.data, camera=self.camera_id)

        rgb = renderer.render()

        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()

        far = self.model.vis.map.zfar * self.model.stat.extent
        depth = np.where(depth < 0.999 * far, depth, np.inf)

        crop = (slice(crop_y, crop_y + view.height), slice(crop_x, crop_x + view.width))

        return rgb[crop], depth[crop]
