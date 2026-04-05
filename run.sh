# python dataset_toolkits/voxelize.py ObjaverseXL \
#  --metadata_dir data/missing_from_subsets.csv \
#  --output_dir /cuhk_sz_image_tmp \
#  --rank 0 \
#  --world_size 1


# python train.py \
#   --config configs/vae/ss_vae_conv3d_16l8_fp16.json \
#   --output_dir outputs/ss_dense_xyz_vae_v5 \
#   --data_dir  /cuhk_sz/csz/sunwanhu/dataset/data_sample \
#   --num_gpus 8 \
#   --auto_retry 1 \
  # --decoder_ckpt /cuhk_sz/csz/sunwanhu/.cache/sam3d/checkpoints/ss_decoder.ckpt \
  # --encoder_ckpt ckpts/ss_enc_conv3d_16l8_fp16.safetensors


# python train.py \
#   --config configs/vae/ss_vae_conv3d_16l8_fp16.json \
#   --output_dir outputs/ss_dense_only_xyz_vae_v2 \
#   --data_dir /root/public-read/partgen_xl_data/part_renders \
#   --num_gpus 4 \
#   --auto_retry 1

python train.py \
  --config configs/vae/ss_vae_conv3d_16l8_fp16_occ_cond.json \
  --output_dir outputs/ss_dense_only_xyz_vae_v3_occ_cond \
  --data_dir /root/public-read/partgen_xl_data/part_renders \
  --num_gpus 8 \
  --auto_retry 1 \
  --occ_encoder_ckpt /root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_encoder.pt
