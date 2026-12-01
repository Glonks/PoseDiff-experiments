import json
import torch
import numpy as np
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
    image_names: list[str]
    keypoints:   np.ndarray       # num_frames, num_keypoints, 3 (metres, camera frame)
    projections: np.ndarray       # num_frames, num_keypoints, 2 (pixels, raw image)
    intrinsics:  np.ndarray       # 3, 3 (raw image)
    raw_size:    tuple[int, int]  # width, height


class DreamDataset(Dataset):
    """DREAM (NDDS format) frames, letterboxed to the network input with matching intrinsics"""
    INDEX_NAME = '.posediff_index.npz'

    def __init__(
        self,
        directory: str | Path,
        keypoint_names: list[str],
        image_size: tuple[int, int] = (240, 320),
        color_jitter: float = 0.0,
        frame_indices: Optional[np.ndarray] = None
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

        self._setup_letterbox()

        self.color_jitter = (
            v2.ColorJitter(color_jitter, color_jitter, color_jitter, color_jitter / 4)
            if color_jitter > 0
            else None
        )

    def _setup_letterbox(self):
        raw_width, raw_height = self.index.raw_size
        output_height, output_width = self.image_size

        self.scale = min(output_width / raw_width, output_height / raw_height)
        self.resized_width = round(raw_width * self.scale)
        self.resized_height = round(raw_height * self.scale)
        self.pad_x = (output_width - self.resized_width) // 2
        self.pad_y = (output_height - self.resized_height) // 2

        intrinsics = self.index.intrinsics.copy()
        intrinsics[:2, :2] *= self.scale
        intrinsics[0, 2] = intrinsics[0, 2] * self.scale + self.pad_x
        intrinsics[1, 2] = intrinsics[1, 2] * self.scale + self.pad_y

        self.intrinsics = torch.tensor(intrinsics, dtype=torch.float32)  # of the network input

    @classmethod
    def build_index(cls, directory: Path, keypoint_names: list[str]) -> FrameIndex:
        cache_path = directory / cls.INDEX_NAME
        if cache_path.exists():
            cache = np.load(cache_path, allow_pickle=False)

            if 'image_names' in cache.files and list(cache['names']) == keypoint_names:
                return FrameIndex(
                    list(cache['image_names']),
                    cache['keypoints'],
                    cache['projections'],
                    cache['intrinsics'],
                    tuple(int(value) for value in cache['raw_size'])  # type: ignore
                )

        intrinsics, raw_size = cls._read_camera_settings(directory)

        # synthetic NDDS data is in centimetres, the real captures are in metres
        unit_scale = 0.01 if 'synth' in directory.name else 1.0

        image_names, keypoints, projections = [], [], []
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

            image_names.append(image_path.name)
            keypoints.append([keypoints_by_name[name]['location'] for name in keypoint_names])
            projections.append([keypoints_by_name[name]['projected_location'] for name in keypoint_names])

        index = FrameIndex(
            image_names,
            np.asarray(keypoints, dtype=np.float64) * unit_scale,
            np.asarray(projections, dtype=np.float64),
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

        image = self._letterbox(TF.to_image(image))

        if self.color_jitter is not None:
            image = self.color_jitter(image)

        image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        projections = (
            self.index.projections[frame_index] * self.scale +
            np.array([self.pad_x, self.pad_y])
        )

        return {
            'image':       image,                                                                   # 3, height, width
            'keypoints':   torch.tensor(self.index.keypoints[frame_index], dtype=torch.float32),   # num_keypoints, 3
            'projections': torch.tensor(projections, dtype=torch.float32),                         # num_keypoints, 2
            'intrinsics':  self.intrinsics,
            'frame_index': frame_index,
        }

    def _letterbox(self, image: torch.Tensor) -> torch.Tensor:
        output_height, output_width = self.image_size

        image = TF.resize(image, [self.resized_height, self.resized_width], antialias=True)

        image = TF.pad(
            image,
            [
                self.pad_x,
                self.pad_y,
                output_width - self.resized_width - self.pad_x,
                output_height - self.resized_height - self.pad_y,
            ]
        )

        return TF.to_dtype(image, torch.float32, scale=True)


def split_indices(num_frames: int, val_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    permutation = np.random.default_rng(seed).permutation(num_frames)
    num_val = int(round(num_frames * val_fraction))

    return np.sort(permutation[num_val:]), np.sort(permutation[:num_val])


def compute_target_statistics(keypoints: np.ndarray, mode: str = 'isotropic') -> tuple[np.ndarray, np.ndarray]:
    if mode not in {'isotropic', 'axis'}:
        raise ValueError(f'Unknown target normalization {mode}')

    points = keypoints.reshape(-1, 3)
    mean, std = points.mean(axis=0), points.std(axis=0)

    if mode == 'isotropic':
        std = np.full(3, np.sqrt((std ** 2).mean()))

    return mean, std
