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


python train.py \
  --config configs/vae/ss_vae_conv3d_16l8_fp16.json \
  --output_dir outputs/ss_dense_xyz_vae_v7 \
  --data_dir /cuhk_sz/csz/sunwanhu/dataset/data_sample \
  --num_gpus 8 \
  --auto_retry 1 \
