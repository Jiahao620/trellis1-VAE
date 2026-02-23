import os
import json
from typing import Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import utils3d
from .components import StandardDatasetBase
from ..representations.octree import DfsOctree as Octree
from ..renderers import OctreeRenderer
from ..utils.data_utils import unnormlize,voxel2unit
import random

def blender_depth_2_nocs(depth_map: np.ndarray, K: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """
    批量将深度图转换为点云。
    
    参数：
    - depth_map: 深度图，形状为 (b, h, w)，每个样本的深度图。
    - K: 相机内参矩阵，形状为 (b, 3, 3)，每个样本的相机内参。
    - pose: 相机外参矩阵，形状为 (b, 4, 4)，每个样本的相机外参。
    
    返回：
    - points: 每个样本对应的点云，形状为 (b, N, 3), N为每个深度图的点数。
    """
    b, h, w = depth_map.shape
    # depth_map[depth_map == 65504.] = 0. 

    # 生成像素坐标网格
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    # u = u.astype(float)
    # v = v.astype(float)

    # 将深度图转换为相机坐标系下的三维坐标
    Z = depth_map.reshape(b, h * w)  # (b, h * w,)
    X = (u.flatten()[None] - K[:, 0, 2][:,None]) * Z / K[:, 0, 0][:,None]
    Y = (v.flatten()[None] - K[:, 1, 2][:,None]) * Z / K[:, 1, 1][:,None]

    # 组合相机坐标系下的三维坐标
    camera_points = np.stack((X, Y, Z, np.ones_like(Z)), axis=2).reshape(b, h * w, 4, 1)  # (b, h * w, 4, 1)

    # 将相机坐标系下的点转换到世界坐标系
    # c2w[:, :3, 1:3] *= -1
    # pose_inv = np.linalg.inv(c2w)[:, None]  # (b, 1, 4, 4)
    pose_inv = c2w[:, None]  # (b, 1, 4, 4)
    world_points = np.matmul(pose_inv, camera_points)  # (b, h * w, 4, 1)
    world_points = world_points[:, :, :3, 0]  # (b, h * w, 3)

    # 将点云添加到列表
    point_clouds = world_points.reshape(b, h, w, 3)

    # return (point_clouds + 0.5).clip(0,1)
    return point_clouds

class BoundingBoxError(Exception):
    pass

class SparseStructure(StandardDatasetBase):
    """
    Sparse structure dataset

    Args:
        roots (str): path to the dataset
        resolution (int): resolution of the voxel grid
        min_aesthetic_score (float): minimum aesthetic score of the instances to be included in the dataset
    """

    def __init__(self,
        roots,
        resolution: int = 64,
        min_aesthetic_score: float = 5.0,
    ):
        self.resolution = resolution
        self.min_aesthetic_score = min_aesthetic_score
        self.value_range = (0, 1)
        # self.max_list = []
        # self.min_list = []
        super().__init__(roots)
        
    # def filter_metadata(self, metadata):
    #     stats = {}
    #     metadata = metadata[metadata[f'voxelized']]
    #     stats['Voxelized'] = len(metadata)
    #     metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
    #     stats[f'Aesthetic score >= {self.min_aesthetic_score}'] = len(metadata)
    #     return metadata, stats

    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata['voxelized'] == True]
        stats['Voxelized'] = len(metadata)
        return metadata, stats

    def get_instance_old(self, root, instance):
        npz_path = f"{root}/{instance}"
        dat = np.load(npz_path,allow_pickle=True)
        coords_np = dat['part_coords']
        center = dat['part_center']
        scale = dat['part_scale']

        position = torch.tensor(unnormlize(voxel2unit(coords_np),center,scale),dtype=torch.float32)
        coords = torch.tensor(coords_np).int().contiguous()
        ss = torch.zeros(4, self.resolution, self.resolution, self.resolution, dtype=torch.float32) # [mask, x, y, z] xyz in whole mesh [-0.5,0.5] space.
        ss[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
        ss[1:,coords[:, 0], coords[:, 1], coords[:, 2]] = position.t()
        return {'ss':ss}

    # def get_instance(self,root,instance):
    #     # 
    #     npz_path = os.path.join(root,instance,'render_results.npz')

    #     '''
    #     ['aabb',
    #     'center',
    #     'scale',
    #     'coords',
    #     'part_scale',
    #     'part_center',
    #     'part_coords',
    #     'semantics',
    #     'depths',
    #     'normal',
    #     'mask',
    #     'extrinsics',
    #     'intrinsics']
    #     '''
    #     dat = np.load(npz_path,allow_pickle=True)
    #     num_part = len(dat['part_coords'])
    #     assert num_part >0,"part number shoud at least one."
    #     sses=[]
        
    #     for i in range(num_part):
    #         coords_np = dat['part_coords'][i]
    #         center = dat['part_center'][i]
    #         scale = dat['part_scale'][i]

    #         position = torch.tensor(unnormlize(voxel2unit(coords_np),center,scale),dtype=torch.float32)
    #         coords = torch.tensor(coords_np).int().contiguous()
    #         # ss = torch.zeros(4, self.resolution, self.resolution, self.resolution, dtype=torch.float32) # [mask, x, y, z] xyz in whole mesh [-0.5,0.5] space.
    #         # ss[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    #         # ss[1:,coords[:, 0], coords[:, 1], coords[:, 2]] = position.t()
    #         ss = torch.zeros(3, self.resolution, self.resolution, self.resolution, dtype=torch.float32) # [mask, x, y, z] xyz in whole mesh [-0.5,0.5] space.
    #         ss[0:,coords[:, 0], coords[:, 1], coords[:, 2]] = position.t()
    #         sses.append(ss)

    #     return {'ss': torch.stack(sses)} # [B,3,64,64,64]

    def get_instance(self, root, instance):
        # 
        npz_path = os.path.join(root, instance, 'render_results.npz')

        '''
        ['aabb',
        'center',
        'scale',
        'coords',
        'part_scale',
        'part_center',
        'part_coords',
        'semantics',
        'depths',
        'normal',
        'mask',
        'extrinsics',
        'intrinsics']
        '''
        npz_data = np.load(npz_path,allow_pickle=True)
        _data_len = len(npz_data['depths'])
        image_indice = random.sample(range(_data_len), 1)[0]
        n = random.randint(1, 4)
        image_indices = [(image_indice + i)%_data_len for i in range(n)]
        extrinsics_all = npz_data['extrinsics'].reshape(-1, 4, 4)
        intrinsics_all = npz_data['intrinsics'].reshape(-1, 3, 3)

        masks_list      = []
        pointmaps_list  = []
        depth_maps_list = []
        
        for image_idx in image_indices:

            # --- mask ---
            mask = npz_data['mask'][image_idx]                  # H, W
            mask = (mask > 0).astype(np.uint8)
            mask_tensor = torch.tensor(mask).float().unsqueeze(0)  # 1, H, W

            # --- depth → pointmap ---
            depth_map  = npz_data['depths'][image_idx]           # H, W
            extrinsics = extrinsics_all[image_idx]               # 4, 4
            intrinsics = intrinsics_all[image_idx].copy()        # 3, 3  (copy to avoid in-place mutation)
            intrinsics[:2, :] *= depth_map.shape[0]
            point_map = blender_depth_2_nocs(
                depth_map[None],
                intrinsics[None].astype(np.float32),
                np.linalg.inv(extrinsics.astype(np.float32))[None]
            )[0]  # H, W, 3
            point_map[depth_map != 255] = (point_map[depth_map != 255] + 0.5).clip(0, 1)
            point_map[depth_map == 255] = -1
            depth_map[depth_map == 255] = -1
            point_map = torch.tensor(point_map).permute(2, 0, 1).float()  # 3, H, W

            depth_map_tensor = torch.tensor(depth_map).float().unsqueeze(0)  # 1, H, W

            masks_list.append(mask_tensor)
            pointmaps_list.append(point_map)
            depth_maps_list.append(depth_map_tensor)

        # Stack views: (V, C, H, W)
        masks_out      = torch.stack(masks_list,      dim=0)  # V, 1, H, W
        pointmaps_out  = torch.stack(pointmaps_list,  dim=0)  # V, 3, H, W
        depth_maps_out = torch.stack(depth_maps_list, dim=0)  # V, 1, H, W

        _N, _, _H, _W = masks_out.shape
        w2c_0 = torch.tensor(extrinsics_all[image_indices[0]], dtype=torch.float32)  # 4, 4
        R = w2c_0[:3, :3]  # 3, 3
        t = w2c_0[:3, 3]   # 3,
        valid_flat = (masks_out > 0.5).reshape(_N, 1, -1)          # V, 1, N
        pm_flat    = pointmaps_out.reshape(_N, 3, -1)  
        xyz_world = pm_flat  
        xyz_cam = torch.einsum('ij,vjn->vin', R, xyz_world) \
                  + t.view(3, 1)   
        xyz_cam_norm = xyz_cam
        xyz_cam_norm = xyz_cam_norm * valid_flat.float()            # zero out bg/occ

        pointmaps_out = xyz_cam_norm.reshape(_N, 3, _H, _W)
        # --- global shape voxel grid ---
        global_coord = torch.tensor(npz_data['coords']).to(torch.int32)  # N, 3
        # global_ss = torch.zeros(64, 64, 64, dtype=torch.long)
        # global_ss = global_ss.index_put_(
        #     (global_coord[:, 0], global_coord[:, 1], global_coord[:, 2]),
        #     torch.tensor(1, dtype=global_ss.dtype)
        # )
        # global_ss = global_ss[None].float()  # 1, 64, 64, 64
        
        # --- 多视角点云合并归一化 (沿 B 维度并行) ---
        # pointmaps: (B, N, 3, H, W)，无效像素值为 0，masks: (B, N, 1, H, W)
        # 1. 展平空间维度，得到 (B, N*H*W, 3)
        masks = masks_out[None]
        pointmaps = pointmaps_out[None]
        w2c = w2c_0[None]
        _B = 1       
        pts   = pointmaps.permute(0, 1, 3, 4, 2).reshape(_B, _N * _H * _W, 3)   # (B, M, 3)
        valid = (masks > 0.5).reshape(_B, _N * _H * _W) 

        # 2. 用 NaN 屏蔽无效点，再做批量鲁棒百分位（抑制噪声）
        pts_nan = pts.float().clone()
        pts_nan[~valid] = float('nan')                                            # (B, M, 3)
        _p = 2.0   # 使用 2nd ~ 98th 百分位
        lo = torch.nanquantile(pts_nan,       _p / 100.0, dim=1)                 # (B, 3)
        hi = torch.nanquantile(pts_nan, 1.0 - _p / 100.0, dim=1)                # (B, 3)

        # 3. 归一化到 [0, 1]^3：直接用 lo 为原点，(hi - lo) 的最大轴长为尺度
        #    p_norm = (p - lo) / range，有效点约落在 [0, 1]^3，无效点置 -1
        range_ = (hi - lo).max(dim=-1, keepdim=True)[0]                          # (B, 1) 最大轴范围
        range_ = range_.clamp(min=1e-6)

        # 4. 归一化：p_norm = (p - lo) / range；无效点置 -1
        pts_norm = (pts.float() - lo.unsqueeze(1)) / range_.unsqueeze(1)         # (B, M, 3)
        pts_norm[~valid] = -1.0
        pointmaps = pts_norm.reshape(_B, _N, _H, _W, 3).permute(0, 1, 4, 2, 3)  # (B, N, 3, H, W)
        pointmaps = pointmaps.to(w2c.dtype)

        # 5. 归一化变换矩阵 T，满足 p_norm_h = T @ p_h（齐次列向量）
        #    p_norm = (p - lo) / range = (1/range)*p + (-lo/range)
        #    [ 1/r   0    0   -lox/r ]
        #    [  0   1/r   0   -loy/r ]
        #    [  0    0   1/r  -loz/r ]
        #    [  0    0    0      1   ]
        r_inv = 1.0 / range_                                                      # (B, 1)
        norm_T = torch.zeros(_B, 4, 4, device=pointmaps.device, dtype=torch.float32)
        norm_T[:, 0, 0] = r_inv[:, 0]
        norm_T[:, 1, 1] = r_inv[:, 0]
        norm_T[:, 2, 2] = r_inv[:, 0]
        norm_T[:, 3, 3] = 1.0
        norm_T[:, :3, 3] = -lo * r_inv                                           # (B, 3)
        # norm_T: (B, 4, 4)  归一化变换矩阵，可用于将其他坐标映射到同一 [0,1]^3 空间
        final_transformation = torch.matmul(norm_T, w2c)

        resolution = 64
        coords = global_coord
        xyz = (coords + 0.5) / resolution
        xyz = torch.cat([xyz, torch.ones_like(xyz[:,:1])], dim=-1)
        xyz = torch.matmul(xyz, final_transformation[0].permute(1,0))[:,:3]
        xyz_ss = torch.zeros(3, resolution, resolution, resolution, dtype=torch.float32).to(final_transformation.device)
        xyz_ss[:,coords[:, 0], coords[:, 1], coords[:, 2]] = xyz.t().float() 
        if torch.isnan(xyz).any():
            raise BoundingBoxError("There is nan in xyz!")
        # self.max_list.append(xyz.max())
        # self.min_list.append(xyz.min())
        if xyz.max() > 5:
            raise BoundingBoxError("xyz_max is over 5!")
        if xyz.min() < -5:
            raise BoundingBoxError("xyz_max is below -5!")
        return {'ss': xyz_ss} # [3,64,64,64]

    # @staticmethod
    # def collate_fn(batch):
    #     all_parts = [item['ss'] for item in batch]
    #     # print(len(all_parts),'debug-------',all_parts[0].shape,torch.cat(all_parts, dim=0).shape)
    #     return {'ss': torch.cat(all_parts, dim=0)}

    @staticmethod
    def collate_fn(batch):
        all_parts = [item['ss'] for item in batch]
        # print(len(all_parts),'debug-------',all_parts[0].shape,torch.cat(all_parts, dim=0).shape)
        return {'ss': torch.stack(all_parts, dim=0)} #[B,3,64,64,64]

    @torch.no_grad()
    def visualize_sample(self, ss: Union[torch.Tensor, dict]):
        ss = ss if isinstance(ss, torch.Tensor) else ss['ss']
        
        renderer = OctreeRenderer()
        renderer.rendering_options.resolution = 512
        renderer.rendering_options.near = 0.8
        renderer.rendering_options.far = 1.6
        renderer.rendering_options.bg_color = (0, 0, 0)
        renderer.rendering_options.ssaa = 4
        renderer.pipe.primitive = 'voxel'
        
        # Build camera
        yaws = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
        yaws_offset = np.random.uniform(-np.pi / 4, np.pi / 4)
        yaws = [y + yaws_offset for y in yaws]
        pitch = [np.random.uniform(-np.pi / 4, np.pi / 4) for _ in range(4)]

        exts = []
        ints = []
        for yaw, pitch in zip(yaws, pitch):
            orig = torch.tensor([
                np.sin(yaw) * np.cos(pitch),
                np.cos(yaw) * np.cos(pitch),
                np.sin(pitch),
            ]).float().cuda() * 2
            fov = torch.deg2rad(torch.tensor(30)).cuda()
            extrinsics = utils3d.torch.extrinsics_look_at(orig, torch.tensor([0, 0, 0]).float().cuda(), torch.tensor([0, 0, 1]).float().cuda())
            intrinsics = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
            exts.append(extrinsics)
            ints.append(intrinsics)

        images = []
        
        # Build each representation
        ss = ss.cuda()
        for i in range(ss.shape[0]):
            representation = Octree(
                depth=10,
                aabb=[-0.5, -0.5, -0.5, 1, 1, 1],
                device='cuda',
                primitive='voxel',
                sh_degree=0,
                primitive_config={'solid': True},
            )
            # coords = torch.nonzero(ss[i, 0], as_tuple=False)
            coords = torch.nonzero((ss[i].abs().sum(dim=0) > 0.001).float(), as_tuple=False)
            representation.position = coords.float() / self.resolution
            representation.depth = torch.full((representation.position.shape[0], 1), int(np.log2(self.resolution)), dtype=torch.uint8, device='cuda')

            # xyz = ss[i, 1:, coords[:,0], coords[:,1], coords[:,2]].t().contiguous()
            xyz = ss[i, 0:, coords[:,0], coords[:,1], coords[:,2]].t().contiguous()
            color = (xyz + 0.5).clamp(0.0, 1.0)

            image = torch.zeros(3, 1024, 1024).cuda()
            tile = [2, 2]
            for j, (ext, intr) in enumerate(zip(exts, ints)):
                # res = renderer.render(representation, ext, intr, colors_overwrite=representation.position)
                res = renderer.render(representation, ext, intr, colors_overwrite=torch.tensor(color))
                image[:, 512 * (j // tile[1]):512 * (j // tile[1] + 1), 512 * (j % tile[1]):512 * (j % tile[1] + 1)] = res['color']
            images.append(image)
            
        return torch.stack(images)
       