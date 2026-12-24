MODEL=stable-diffusion-v1-5/stable-diffusion-v1-5
accelerate launch --mixed_precision=bf16 \
  diffusers/examples/text_to_image/train_text_to_image_lora.py \
  --pretrained_model_name_or_path=$MODEL --variant=fp16 \
  --train_data_dir=shop-photos --resolution=512 \
  --train_batch_size=1 --rank=4 --gradient_checkpointing \
  --max_train_steps=1500 --learning_rate=1e-4 \
  --output_dir=shop-style-lora --report_to=tensorboard
