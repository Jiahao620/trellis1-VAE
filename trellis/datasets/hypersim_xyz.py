"""Hypersim JSONL-indexed dataset for XYZ VAE training (camera-MoGe space).

Reads a JSONL sample index produced by sam-3d-objects'
``scripts/sam3d_scene/build_index.py`` (same file used for DiT training)
and for each sample:

  1. Loads the sparse-voxel .npz (has ``coords``, ``center``, ``extent``).
  2. Loads the object's ``world_pose.npy`` + camera extrinsics + m_per_unit.
  3. Computes camera-MoGe pose (rotation, scale, translation).
  4. Builds a (3, 64, 64, 64) camera-space XYZ volume at occupied voxels.
  5. Returns ``{'ss': xyz_vol, 'occ': occ_mask, 'part_membership_*': ...}``.

Every sample also carries a sparse per-voxel part-id membership for the
seg VAE path. Hypersim is a single-object voxelization so K=1 and all
occupied voxels map to part 0; Partgen samples have genuine multi-part
structure (back-projected from ``part_coords`` to the global 64^3 grid).

No NPZ-scan at init — just reads JSONL lines (~130k lines, <1s).
"""

import os
import csv
import json
from pathlib import Path
from typing import Union, Optional, List, Dict

import numpy as np
import torch
from torch.utils.data import Dataset

HYPERSIM_CASES_ROOT = Path(
    "/root/chongjie/code/scenegens/hypersim_process/data/single_objects_processed"
)
RENDERS_DIR = Path(
    "/root/chongjie/code/scenegens/hypersim_process/data/renders"
)
_F_GL_TO_MOGE = np.diag([-1.0, 1.0, -1.0])


def _meters_per_unit(scene_name: str, cache: dict) -> float:
    if scene_name in cache:
        return cache[scene_name]
    meta_path = RENDERS_DIR / scene_name / "_detail" / "metadata_scene.csv"
    with open(meta_path) as f:
        for row in csv.DictReader(f):
            if row["parameter_name"] == "meters_per_asset_unit":
                val = float(row["parameter_value"])
                cache[scene_name] = val
                return val
    raise ValueError(f"meters_per_asset_unit not found for {scene_name}")


class HypersimXYZ(Dataset):
    """XYZ VAE training dataset driven by a JSONL sample index.

    Args:
        roots: kept for API compatibility (ignored — we use fixed paths).
        resolution: voxel grid resolution R.
        min_occupied: reject samples with < this many occupied voxels.
        num_parts_max: reject partgen samples with K > this. For Hypersim
            this is always safe (K=1).
        index_path: JSONL sample index (hypersim camera-MoGe samples).
        partgen_root: root directory of ``partgen_xl_data/part_renders``.
        partgen_ratio: probability of drawing a partgen sample per step
            (0 disables partgen).
        aug_scale_range / aug_trans_xy_range / aug_trans_z_range: ranges
            for the random pose sampled for partgen samples.
    """

    def __init__(
        self,
        roots: str,
        resolution: int = 64,
        min_occupied: int = 10,
        num_parts_max: int = 32,
        index_path: str = "/root/public-read/sam3d-scene-part/index/hypersim_train.jsonl",
        partgen_root: Optional[str] = None,
        partgen_ratio: float = 0.0,
        aug_scale_range: tuple = (0.3, 3.0),
        aug_trans_xy_range: tuple = (-2.0, 2.0),
        aug_trans_z_range: tuple = (0.5, 5.0),
        split: str = 'train',
        val_cases: int = 150,
        test_cases: int = 150,
    ):
        super().__init__()
        if split not in ('train', 'val', 'test'):
            raise ValueError(f"split must be 'train' / 'val' / 'test', got {split!r}")
        self.resolution = resolution
        self.min_occupied = min_occupied
        self.num_parts_max = num_parts_max
        self.index_path = index_path
        self.split = split
        self.val_cases = val_cases
        self.test_cases = test_cases
        self.value_range = (-5.0, 5.0)

        # --- Load all hypersim samples, then case-level holdout split ---
        all_hyp: list[dict] = []
        with open(index_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    s = json.loads(line)
                    if s.get("source") != "hypersim":
                        continue
                    all_hyp.append(s)
        if not all_hyp:
            raise RuntimeError(f"no hypersim samples found in {index_path}")

        # Holdout by unique case name (deterministic alphabetical sort).
        all_cases = sorted({s["case"] for s in all_hyp})
        holdout = val_cases + test_cases
        if holdout >= len(all_cases):
            raise RuntimeError(
                f"val+test={holdout} >= total {len(all_cases)} cases"
            )
        if split == 'train':
            cases = set(all_cases[:-holdout])
        elif split == 'val':
            cases = set(all_cases[-holdout:-test_cases]) if test_cases > 0 else set(all_cases[-holdout:])
        else:  # test
            cases = set(all_cases[-test_cases:])
        self.hypersim_samples = [s for s in all_hyp if s["case"] in cases]

        # --- Partgen samples: only for train split (val/test use hypersim only). ---
        self.partgen_samples: list[str] = []
        enable_partgen = (
            split == 'train'
            and partgen_root and os.path.isdir(partgen_root)
            and partgen_ratio > 0
        )
        if enable_partgen:
            self.partgen_samples = [
                os.path.join(partgen_root, d, "render_results.npz")
                for d in sorted(os.listdir(partgen_root))
            ]
        self.partgen_ratio = partgen_ratio if (enable_partgen and self.partgen_samples) else 0.0

        self.aug_scale_range = aug_scale_range
        self.aug_trans_xy_range = aug_trans_xy_range
        self.aug_trans_z_range = aug_trans_z_range
        self.partgen_root = partgen_root

        self._m_cache: dict[str, float] = {}
        self._stats = {
            os.path.basename(index_path): {
                'Split': split,
                'Hypersim samples': len(self.hypersim_samples),
                'Hypersim unique cases': len(cases),
                'Partgen objects': len(self.partgen_samples),
                'Partgen ratio': self.partgen_ratio,
                'num_parts_max': self.num_parts_max,
            }
        }

    def __len__(self):
        # Report combined length so DDP / PL sees enough samples per epoch
        return len(self.hypersim_samples) + len(self.partgen_samples)

    # --- Random augmentation helpers (partgen only) ---

    @staticmethod
    def _random_rotation() -> np.ndarray:
        """Uniform random SO(3) rotation matrix via Shoemake's quaternion sampling."""
        u1, u2, u3 = np.random.rand(3)
        q = np.array([
            np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
            np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1)     * np.sin(2 * np.pi * u3),
            np.sqrt(u1)     * np.cos(2 * np.pi * u3),
        ])
        x, y, z, w = q
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
            [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
        ], dtype=np.float64)
        return R

    def _sample_aug_pose(self):
        R = self._random_rotation().astype(np.float32)
        s = float(np.random.uniform(*self.aug_scale_range))
        tx = np.random.uniform(*self.aug_trans_xy_range)
        ty = np.random.uniform(*self.aug_trans_xy_range)
        tz = np.random.uniform(*self.aug_trans_z_range)
        t = np.array([tx, ty, tz], dtype=np.float32)
        return R, s, t

    def _compute_pose(self, s: dict, extent: float):
        """Camera-MoGe (rotation, scale, translation) for one sample."""
        scene, obj = s["case"].split("__", 1)
        m = _meters_per_unit(scene, self._m_cache)

        wp = np.load(HYPERSIM_CASES_ROOT / scene / obj / "world_pose.npy").astype(np.float64)
        with open(s["camera_path"]) as f:
            cam = json.load(f)
        ext = np.array(cam["extrinsics"], dtype=np.float64)

        wp_meters = wp.copy()
        wp_meters[:3, :] *= m
        pose_cam_gl = ext @ wp_meters

        pose_cam = np.eye(4, dtype=np.float64)
        pose_cam[:3, :3] = _F_GL_TO_MOGE @ pose_cam_gl[:3, :3]
        pose_cam[:3, 3] = _F_GL_TO_MOGE @ pose_cam_gl[:3, 3]

        rot_part = pose_cam[:3, :3]
        col_norms = np.linalg.norm(rot_part, axis=0)
        pose_scale = col_norms.mean()
        pure_rotation = rot_part / col_norms[None, :]
        translation = pose_cam[:3, 3].astype(np.float32)

        scale = float(pose_scale * extent)
        return pure_rotation.astype(np.float32), scale, translation

    def _build_sample(self, unique_coords: np.ndarray, rotation, scale, translation):
        """Common path: (unique_coords, R, s, t) → {ss, occ} at occupied voxels.

        The ``unique_coords`` array must be de-duplicated (one row per
        occupied voxel); part membership can still reference the same
        coord across multiple parts separately.
        """
        v = unique_coords.astype(np.float32) / (self.resolution - 1) - 0.5
        xyz_cam = (rotation @ (v * scale).T).T + translation

        R = self.resolution
        ss = torch.zeros(3, R, R, R, dtype=torch.float32)
        ss[:, unique_coords[:, 0], unique_coords[:, 1], unique_coords[:, 2]] = \
            torch.from_numpy(xyz_cam.T).float()

        occ = torch.zeros(1, R, R, R, dtype=torch.float32)
        occ[:, unique_coords[:, 0], unique_coords[:, 1], unique_coords[:, 2]] = 1.0

        return {'ss': ss, 'occ': occ}

    def _load_hypersim(self, s: dict):
        data = np.load(s["voxel_path"], allow_pickle=True)
        coords = data["coords"].astype(np.int64)
        extent = float(np.asarray(data["extent"]).reshape(()))
        if len(coords) < self.min_occupied:
            raise RuntimeError(f"too few occupied voxels ({len(coords)})")

        unique_coords = np.unique(coords, axis=0)
        rotation, scale, translation = self._compute_pose(s, extent)
        sample = self._build_sample(unique_coords, rotation, scale, translation)

        # New npz format (prepare_voxels.py with part support) carries
        # per-part voxel coords in the shared canonical grid; older files
        # have no parts → fall back to K=1 (all voxels → part 0).
        if 'part_coords' in data.files:
            part_coords_list = data['part_coords']
            K = int(len(part_coords_list))
            if K > self.num_parts_max:
                raise RuntimeError(
                    f"num_parts {K} > num_parts_max {self.num_parts_max}"
                )
            coord_list: List[np.ndarray] = []
            part_list: List[np.ndarray] = []
            for k in range(K):
                pc = part_coords_list[k]
                if pc is None or len(pc) == 0:
                    continue
                vox = np.unique(np.asarray(pc, dtype=np.int64), axis=0)
                coord_list.append(vox)
                part_list.append(np.full(len(vox), k, dtype=np.int64))
            if not coord_list:
                raise RuntimeError("no part produced any voxel")
            all_coords = np.concatenate(coord_list, axis=0)
            all_parts = np.concatenate(part_list, axis=0)
            sample['part_membership_coords'] = torch.from_numpy(all_coords).long()
            sample['part_membership_part'] = torch.from_numpy(all_parts).long()
            sample['num_parts'] = len(coord_list)
        else:
            M = unique_coords.shape[0]
            sample['part_membership_coords'] = torch.from_numpy(unique_coords).long()
            sample['part_membership_part'] = torch.zeros(M, dtype=torch.long)
            sample['num_parts'] = 1
        return sample

    def _load_partgen(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        part_coords_list = d['part_coords']
        K = int(len(part_coords_list))
        if K < 1 or K > self.num_parts_max:
            raise RuntimeError(f"num_parts {K} out of range [1, {self.num_parts_max}]")
        part_centers = np.asarray(d['part_center'], dtype=np.float32)
        part_scales = np.asarray(d['part_scale'], dtype=np.float32).reshape(-1)
        if part_centers.shape[0] != K or part_scales.shape[0] != K:
            raise RuntimeError("part_center / part_scale length mismatch")

        R = self.resolution
        coord_list: List[np.ndarray] = []
        part_list: List[np.ndarray] = []
        for k in range(K):
            pc = part_coords_list[k]
            if pc is None or len(pc) == 0:
                continue
            local = np.asarray(pc, dtype=np.float32)
            center = part_centers[k]
            scale_k = float(part_scales[k])
            world = ((local + 0.5) / R - 0.5) / scale_k + center + 0.5
            vox = np.clip(np.floor(world * R).astype(np.int64), 0, R - 1)
            vox = np.unique(vox, axis=0)
            coord_list.append(vox)
            part_list.append(np.full(len(vox), k, dtype=np.int64))

        if not coord_list:
            raise RuntimeError("no part produced any voxel")

        all_coords = np.concatenate(coord_list, axis=0)   # duplicates across parts kept
        all_parts = np.concatenate(part_list, axis=0)

        # Dedupe for occ/xyz (one record per voxel); membership keeps duplicates.
        unique_coords = np.unique(all_coords, axis=0)
        if len(unique_coords) < self.min_occupied:
            raise RuntimeError(f"too few occupied voxels ({len(unique_coords)})")

        rotation, pose_scale, translation = self._sample_aug_pose()
        sample = self._build_sample(unique_coords, rotation, pose_scale, translation)

        sample['part_membership_coords'] = torch.from_numpy(all_coords).long()
        sample['part_membership_part'] = torch.from_numpy(all_parts).long()
        sample['num_parts'] = K
        return sample

    def __getitem__(self, idx):
        while True:
            try:
                if self.partgen_ratio > 0 and np.random.rand() < self.partgen_ratio:
                    p = self.partgen_samples[
                        np.random.randint(len(self.partgen_samples))
                    ]
                    return self._load_partgen(p)
                else:
                    h = self.hypersim_samples[idx % len(self.hypersim_samples)]
                    return self._load_hypersim(h)
            except Exception:
                idx = np.random.randint(0, max(1, len(self.hypersim_samples)))

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """Stack dense tensors, concatenate variable-length membership rows."""
        ss = torch.stack([b['ss'] for b in batch], dim=0)
        occ = torch.stack([b['occ'] for b in batch], dim=0)
        num_parts = torch.tensor([b['num_parts'] for b in batch], dtype=torch.long)

        coords_list = [b['part_membership_coords'] for b in batch]
        parts_list = [b['part_membership_part'] for b in batch]
        batch_idx_list = [
            torch.full((c.shape[0],), i, dtype=torch.long)
            for i, c in enumerate(coords_list)
        ]

        return {
            'ss': ss,
            'occ': occ,
            'part_membership_coords': torch.cat(coords_list, dim=0),
            'part_membership_part': torch.cat(parts_list, dim=0),
            'part_membership_batch': torch.cat(batch_idx_list, dim=0),
            'num_parts': num_parts,
        }

    @torch.no_grad()
    def visualize_sample(self, ss: Union[torch.Tensor, dict]):
        """Render XYZ-colored occupancy from 4 views (for TensorBoard snapshots)."""
        from ..representations.octree import DfsOctree as Octree
        from ..renderers import OctreeRenderer
        import utils3d

        if isinstance(ss, dict):
            ss = ss['ss']

        renderer = OctreeRenderer()
        renderer.rendering_options.resolution = 512
        renderer.rendering_options.near = 0.8
        renderer.rendering_options.far = 1.6
        renderer.rendering_options.bg_color = (0, 0, 0)
        renderer.rendering_options.ssaa = 4
        renderer.pipe.primitive = 'voxel'

        yaws = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
        yaws_offset = np.random.uniform(-np.pi / 4, np.pi / 4)
        yaws = [y + yaws_offset for y in yaws]
        pitch = [np.random.uniform(-np.pi / 4, np.pi / 4) for _ in range(4)]

        exts, ints = [], []
        for yaw, p in zip(yaws, pitch):
            orig = torch.tensor([
                np.sin(yaw) * np.cos(p),
                np.cos(yaw) * np.cos(p),
                np.sin(p),
            ]).float().cuda() * 2
            fov = torch.deg2rad(torch.tensor(30)).cuda()
            extrinsics = utils3d.torch.extrinsics_look_at(
                orig, torch.tensor([0, 0, 0]).float().cuda(),
                torch.tensor([0, 0, 1]).float().cuda(),
            )
            intrinsics = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
            exts.append(extrinsics)
            ints.append(intrinsics)

        images = []
        ss = ss.cuda()
        for i in range(ss.shape[0]):
            representation = Octree(
                depth=10, aabb=[-0.5, -0.5, -0.5, 1, 1, 1],
                device='cuda', primitive='voxel', sh_degree=0,
                primitive_config={'solid': True},
            )
            coords = torch.nonzero((ss[i].abs().sum(dim=0) > 0.001).float(), as_tuple=False)
            if coords.shape[0] == 0:
                images.append(torch.zeros(3, 1024, 1024).cuda())
                continue
            representation.position = coords.float() / self.resolution
            representation.depth = torch.full(
                (coords.shape[0], 1), int(np.log2(self.resolution)),
                dtype=torch.uint8, device='cuda',
            )
            xyz = ss[i, 0:, coords[:, 0], coords[:, 1], coords[:, 2]].t().contiguous()
            xyz_min, xyz_max = xyz.min(), xyz.max()
            color = ((xyz - xyz_min) / (xyz_max - xyz_min + 1e-6)).clamp(0.0, 1.0)

            image = torch.zeros(3, 1024, 1024).cuda()
            tile = [2, 2]
            for j, (ext, intr) in enumerate(zip(exts, ints)):
                res = renderer.render(representation, ext, intr, colors_overwrite=color)
                image[:, 512 * (j // tile[1]):512 * (j // tile[1] + 1),
                      512 * (j % tile[1]):512 * (j % tile[1] + 1)] = res['color']
            images.append(image)

        return torch.stack(images)

    def __str__(self):
        lines = [self.__class__.__name__,
                 f'  - Total instances: {len(self)}',
                 '  - Sources:']
        for key, stats in self._stats.items():
            lines.append(f'    - {key}:')
            for k, v in stats.items():
                lines.append(f'      - {k}: {v}')
        return '\n'.join(lines)
