import json
import torch
import numpy as np
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF

from PIL import Image
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from torchvision.transforms import v2
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


@dataclass
class FrameIndex:
    image_names:  list[str]
    keypoints:    np.ndarray       # num_frames, num_keypoints, 3 (metres, camera frame)
    projections:  np.ndarray       # num_frames, num_keypoints, 2 (pixels, raw image)
    joint_angles: np.ndarray       # num_frames, 7 (radians, panda_joint1 to panda_joint7)
    intrinsics:   np.ndarray       # 3, 3 (raw image)
    raw_size:     tuple[int, int]  # width, height


class DreamDataset(Dataset):
    """DREAM (NDDS format) frames, letterboxed to the network input with matching intrinsics"""
    INDEX_NAME = '.posediff_index.npz'

    def __init__(
        self,
        directory: str | Path,
        keypoint_names: list[str],
        image_size: tuple[int, int] = (240, 320),
        color_jitter: float = 0.0,
        frame_indices: Optional[np.ndarray] = None,
        target_intrinsics: Optional[np.ndarray] = None,
        camera_window_probability: float = 0.0,
        camera_window_max_zoom: float = 2.2
    ):
        super().__init__()

        self.directory = Path(directory).expanduser()
        if not self.directory.exists():
            raise ValueError(f'Dataset directory {self.directory} does not exist; see scripts/download_dream.sh')

        self.index = self.build_index(self.directory, keypoint_names)
        self.image_size = image_size
        self.frame_indices = (
            np.arange(len(self.index.image_names))
            if frame_indices is None
            else frame_indices
        )

        self._setup_resampling(target_intrinsics)

        self.color_jitter = (
            v2.ColorJitter(color_jitter, color_jitter, color_jitter, color_jitter / 4)
            if color_jitter > 0
            else None
        )

        self.camera_window_probability = camera_window_probability
        self.camera_window_max_zoom = camera_window_max_zoom

    def _setup_resampling(self, target_intrinsics: Optional[np.ndarray]):
        """Scale and offset that map raw pixels to network input pixels"""
        raw_width, raw_height = self.index.raw_size
        raw_intrinsics = self.index.intrinsics
        output_height, output_width = self.image_size

        # default: letterbox, the whole raw image fitted into the network input
        if target_intrinsics is None:
            scale = min(output_width / raw_width, output_height / raw_height)
            scale_x = scale_y = scale

        # otherwise resample into a virtual camera with the given intrinsics (scale and shift only),
        # padding with black where that camera sees past the raw image and cropping where it sees less
        else:
            scale_x = target_intrinsics[0, 0] / raw_intrinsics[0, 0]
            scale_y = target_intrinsics[1, 1] / raw_intrinsics[1, 1]

        self.resized_width = round(raw_width * scale_x)
        self.resized_height = round(raw_height * scale_y)

        # the exact scale of the rounded resize, so projections and intrinsics match the pixels
        self.scale = np.array([self.resized_width / raw_width, self.resized_height / raw_height])

        self.offset = (
            np.array([output_width - self.resized_width, output_height - self.resized_height]) // 2
            if target_intrinsics is None
            else np.round(target_intrinsics[:2, 2] - raw_intrinsics[:2, 2] * self.scale).astype(int)
        )

        intrinsics = raw_intrinsics.copy()
        intrinsics[:2] *= self.scale[:, None]
        intrinsics[:2, 2] += self.offset

        self.intrinsics = torch.tensor(intrinsics, dtype=torch.float32)  # of the network input

    @classmethod
    def build_index(cls, directory: Path, keypoint_names: list[str]) -> FrameIndex:
        cache_path = directory / cls.INDEX_NAME
        if cache_path.exists():
            cache = np.load(cache_path, allow_pickle=False)

            if 'joint_angles' in cache.files and list(cache['names']) == keypoint_names:
                return FrameIndex(
                    list(cache['image_names']),
                    cache['keypoints'],
                    cache['projections'],
                    cache['joint_angles'],
                    cache['intrinsics'],
                    tuple(int(value) for value in cache['raw_size'])  # type: ignore
                )

        intrinsics, raw_size = cls._read_camera_settings(directory)

        # synthetic NDDS data is in centimetres, the real captures are in metres
        unit_scale = 0.01 if 'synth' in directory.name else 1.0

        image_names, keypoints, projections, joint_angles = [], [], [], []
        for annotation_path in sorted(directory.glob('[!_]*.json')):
            frame_id = annotation_path.name.removesuffix('.json')

            image_path = next(
                (
                    directory / f'{frame_id}.rgb{extension}'
                    for extension
                    in ('.jpg', '.png')
                    if (directory / f'{frame_id}.rgb{extension}').exists()
                ),
                None
            )
            if image_path is None:
                continue

            with open(annotation_path) as file:
                annotation = json.load(file)

            keypoints_by_name = {
                keypoint['name']: keypoint
                for keypoint
                in annotation['objects'][0]['keypoints']
            }
            if not all(name in keypoints_by_name for name in keypoint_names):
                continue

            # synthetic captures prefix joint names with the robot's scene path
            positions_by_joint = {
                joint['name'].split('/')[-1]: joint['position']
                for joint
                in annotation['sim_state']['joints']
            }

            image_names.append(image_path.name)
            joint_angles.append([positions_by_joint[f'panda_joint{index}'] for index in range(1, 8)])
            keypoints.append([keypoints_by_name[name]['location'] for name in keypoint_names])
            projections.append([keypoints_by_name[name]['projected_location'] for name in keypoint_names])

        index = FrameIndex(
            image_names,
            np.asarray(keypoints, dtype=np.float64) * unit_scale,
            np.asarray(projections, dtype=np.float64),
            np.asarray(joint_angles, dtype=np.float64),
            intrinsics,
            raw_size
        )

        cls._save_index(cache_path, index, keypoint_names)

        return index

    @staticmethod
    def _read_camera_settings(directory: Path) -> tuple[np.ndarray, tuple[int, int]]:
        with open(directory / '_camera_settings.json') as file:
            camera = json.load(file)['camera_settings'][0]

        settings = camera['intrinsic_settings']
        intrinsics = np.array([
            [settings['fx'], 0.0, settings['cx']],
            [0.0, settings['fy'], settings['cy']],
            [0.0, 0.0, 1.0],
        ])

        size = camera['captured_image_size']

        return intrinsics, (int(size['width']), int(size['height']))

    @staticmethod
    def _save_index(cache_path: Path, index: FrameIndex, keypoint_names: list[str]):
        try:
            np.savez(
                cache_path,
                image_names=np.array(index.image_names),
                keypoints=index.keypoints,
                projections=index.projections,
                joint_angles=index.joint_angles,
                intrinsics=index.intrinsics,
                raw_size=np.array(index.raw_size),
                names=np.array(keypoint_names)
            )

        # read-only dataset directory, the index is rebuilt next time
        except OSError:
            pass

    def __len__(self) -> int:
        return len(self.frame_indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        frame_index = int(self.frame_indices[item])

        image = Image.open(self.directory / self.index.image_names[frame_index]).convert('RGB')
        if image.size != self.index.raw_size:
            raise ValueError(
                f'{self.index.image_names[frame_index]} has size {image.size}, '
                f'but the camera settings say {self.index.raw_size}'
            )

        image = self._resample(TF.to_image(image))

        if self.color_jitter is not None:
            image = self.color_jitter(image)

        # after the jitter, so the blacked-out border stays exactly black, as in a resampled real image
        if np.random.rand() < self.camera_window_probability:
            image = self._camera_window(image)

        image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        projections = (
            self.index.projections[frame_index] * self.scale +
            self.offset
        )

        return {
            'image':        image,                                                                   # 3, height, width
            'keypoints':    torch.tensor(self.index.keypoints[frame_index], dtype=torch.float32),     # num_keypoints, 3
            'projections':  torch.tensor(projections, dtype=torch.float32),                          # num_keypoints, 2
            'joint_angles': torch.tensor(self.index.joint_angles[frame_index], dtype=torch.float32),  # 7
            'intrinsics':   self.intrinsics,
            'frame_index':  frame_index,
        }

    def _camera_window(self, image: torch.Tensor) -> torch.Tensor:
        """Black out all but what a longer-focal-length camera at the same pose would see"""
        # a real camera resampled into this camera covers a centred window of it, smaller by fx / fx_real
        zoom = np.exp(np.random.uniform(0.0, np.log(self.camera_window_max_zoom)))

        raw_width, raw_height = self.index.raw_size
        half_width = raw_width * self.scale[0] / zoom / 2
        half_height = raw_height * self.scale[1] / zoom / 2

        # real principal points are off centre by a few percent of the image
        center_x = float(self.intrinsics[0, 2]) + np.random.uniform(-0.03, 0.03) * raw_width * self.scale[0]
        center_y = float(self.intrinsics[1, 2]) + np.random.uniform(-0.03, 0.03) * raw_height * self.scale[1]

        left, right = max(0, round(center_x - half_width)), round(center_x + half_width)
        top, bottom = max(0, round(center_y - half_height)), round(center_y + half_height)

        windowed = torch.zeros_like(image)
        windowed[:, top:bottom, left:right] = image[:, top:bottom, left:right]

        return windowed

    def _resample(self, image: torch.Tensor) -> torch.Tensor:
        output_height, output_width = self.image_size
        offset_x, offset_y = (int(value) for value in self.offset)

        image = TF.resize(image, [self.resized_height, self.resized_width], antialias=True)
        image = TF.to_dtype(image, torch.float32, scale=True)

        # negative padding crops
        return F.pad(
            image,
            [
                offset_x,
                output_width - self.resized_width - offset_x,
                offset_y,
                output_height - self.resized_height - offset_y,
            ]
        )


def split_indices(num_frames: int, val_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    permutation = np.random.default_rng(seed).permutation(num_frames)
    num_val = int(round(num_frames * val_fraction))

    return np.sort(permutation[num_val:]), np.sort(permutation[:num_val])
