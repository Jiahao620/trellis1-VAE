import os
import sys
import json
import glob
import argparse
from easydict import EasyDict as edict

import torch
import torch.multiprocessing as mp
import numpy as np
import random
import trimesh
from trellis import models, datasets, trainers
from trellis.utils.dist_utils import setup_dist
from torch.utils.data import DataLoader

from trellis.utils.data_utils import recursive_to_device, cycle, ResumableSampler

def load_ckpt(ckpt_dir,model):
    ckpt = torch.load(ckpt_dir, map_location='cpu')
    model.load_state_dict(ckpt, strict=True)
    return model

# ===================== 1. 配置加载 =====================
config_file = "configs/vae/ss_vae_conv3d_16l8_fp16.json"
config = json.load(open(config_file, 'r'))
cfg = edict()
cfg.update(config)

# ===================== 2. 数据加载器准备 =====================
def prepare_dataloader(dataset):
    """Prepare dataloader with cycle iterator."""
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        collate_fn=dataset.collate_fn if hasattr(dataset, 'collate_fn') else None
    )
    data_iterator = cycle(dataloader)
    return data_iterator

# 加载数据集
dataset = getattr(datasets, cfg.dataset.name)(
    "/cuhk_sz/csz/sunwanhu/dataset/data_sample", 
    **cfg.dataset.args
)
data_iter = prepare_dataloader(dataset)

# ===================== 3. 模型加载 =====================
model_dict = {
    name: getattr(models, model.name)(**model.args).cuda()
    for name, model in cfg.models.items()
    if name in ['encoder', 'decoder']
}
encoder_ckpt = "outputs/ss_dense_xyz_vae_v5/ckpts/encoder_ema0.9999_step0010000.pt"
decoder_ckpt = "outputs/ss_dense_xyz_vae_v5/ckpts/decoder_ema0.9999_step0010000.pt"
encoder = load_ckpt(encoder_ckpt,model_dict['encoder'])
decoder = load_ckpt(decoder_ckpt,model_dict['decoder'])

# ===================== 4. 前向推理 & 数据提取 =====================
# 加载一个batch数据
batch = next(data_iter)
ss = batch['ss'].cuda()[0:1, ...]  # [1, C, 64, 64, 64]

# 编码器前向
z, mean, logvar = encoder(ss.float(), sample_posterior=True, return_raw=True)

# 解码器前向
pred = decoder(z)  # [1, 4, 64, 64, 64] (1=logit, 3=xyz)

# -------------------- 核心1：提取xyz坐标点云（保存到独立文件） --------------------
# 1. 提取预测xyz点云（红色）
pred_xyz = pred[0, 1:, ...]  # [3,64,64,64] 预测xyz坐标
pred_logit = pred[0, 0, ...]  # [64,64,64] 预测掩码
pred_mask = pred_logit > 0.5  # 筛选有效预测点

# 维度转换：[3,64,64,64] → [64,64,64,3]
pred_xyz_reshaped = pred_xyz.permute(1, 2, 3, 0)
# 筛选有效预测xyz点
valid_pred_xyz = pred_xyz_reshaped[pred_mask]
pred_xyz_np = valid_pred_xyz.cpu().detach().numpy()  # [N,3]

# 2. 提取GT xyz点云（绿色）
gt_xyz = ss[0, 1:, ...]  # [3,64,64,64] GT xyz坐标
gt_logit = ss[0, 0, ...]  # [64,64,64] GT掩码
gt_mask = gt_logit > 0.5  # 筛选有效GT点

# 维度转换：[3,64,64,64] → [64,64,64,3]
gt_xyz_reshaped = gt_xyz.permute(1, 2, 3, 0)
# 筛选有效GT xyz点
valid_gt_xyz = gt_xyz_reshaped[gt_mask]
gt_xyz_np = valid_gt_xyz.cpu().detach().numpy()  # [M,3]

# 3. 保存xyz点云到独立文件（红=pred，绿=GT）
pred_xyz_pcd = trimesh.PointCloud(
    pred_xyz_np,
    colors=np.array([[255, 0, 0, 255]] * len(pred_xyz_np))
)
gt_xyz_pcd = trimesh.PointCloud(
    gt_xyz_np,
    colors=np.array([[0, 255, 0, 255]] * len(gt_xyz_np))
)
# 合并xyz点云并保存
xyz_combined_vertices = np.concatenate([pred_xyz_np, gt_xyz_np], axis=0)
xyz_combined_colors = np.concatenate([pred_xyz_pcd.colors, gt_xyz_pcd.colors], axis=0)
xyz_combined_pcd = trimesh.PointCloud(xyz_combined_vertices, colors=xyz_combined_colors)
xyz_combined_pcd.export("xyz_pred_gt_combined.ply")  # xyz点云独立文件

# -------------------- 核心2：提取有效voxel位置（原有逻辑） --------------------
# 生成voxel的网格索引（d:深度, h:高度, w:宽度），范围0-63
d_coords = np.arange(64)
h_coords = np.arange(64)
w_coords = np.arange(64)
# 生成网格坐标矩阵：shape=(64,64,64,3)，每个位置是 (d,h,w)
voxel_grid = np.stack(np.meshgrid(d_coords, h_coords, w_coords, indexing='ij'), axis=-1)

# 1. 提取预测有效voxel位置（红色）
pred_mask_np = pred_mask.cpu().detach().numpy()  # 转numpy布尔数组
pred_voxel_coords = voxel_grid[pred_mask_np]

# 2. 提取GT有效voxel位置（绿色）
gt_mask_np = gt_mask.cpu().detach().numpy()  # 转numpy布尔数组
gt_voxel_coords = voxel_grid[gt_mask_np]

# 3. 保存voxel位置到文件（原有文件）
pred_voxel_pcd = trimesh.PointCloud(
    pred_voxel_coords,
    colors=np.array([[255, 0, 0, 255]] * len(pred_voxel_coords))
)
gt_voxel_pcd = trimesh.PointCloud(
    gt_voxel_coords,
    colors=np.array([[0, 255, 0, 255]] * len(gt_voxel_coords))
)
# 合并voxel位置并保存
voxel_combined_vertices = np.concatenate([pred_voxel_coords, gt_voxel_coords], axis=0)
voxel_combined_colors = np.concatenate([pred_voxel_pcd.colors, gt_voxel_pcd.colors], axis=0)
voxel_combined_pcd = trimesh.PointCloud(voxel_combined_vertices, colors=voxel_combined_colors)
voxel_combined_pcd.export("voxel_mask_combined.ply")  # voxel位置文件

