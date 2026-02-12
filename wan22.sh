#!/bin/bash

# This script downloads Wan 2.2 models from Hugging Face and places them into the correct ComfyUI folders.
# It assumes it is executed from $HOME/ComfyUI/models

BASE_URL="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"

# Function to download a file if it doesn't exist
download_file() {
    local folder=$1
    local filename=$2
    local url="$BASE_URL/$folder/$filename"
    
    mkdir -p "$folder"
    if [ ! -f "$folder/$filename" ]; then
        echo "Downloading $filename to $folder..."
        wget -c "$url" -O "$folder/$filename"
    else
        echo "$filename already exists in $folder, skipping."
    fi
}

echo "Starting download of Wan 2.2 models..."

# 1. Diffusion Models -> diffusion_models
echo "Downloading Diffusion Models..."
DIFFUSION_FILES=(
    "chrono_edit_14B_fp16.safetensors"
    "wan2.2_animate_14B_bf16.safetensors"
    "wan2.2_fun_camera_high_noise_14B_bf16.safetensors"
    "wan2.2_fun_camera_high_noise_14B_fp8_scaled.safetensors"
    "wan2.2_fun_camera_low_noise_14B_bf16.safetensors"
    "wan2.2_fun_camera_low_noise_14B_fp8_scaled.safetensors"
    "wan2.2_fun_control_5B_bf16.safetensors"
    "wan2.2_fun_control_high_noise_14B_bf16.safetensors"
    "wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors"
    "wan2.2_fun_control_low_noise_14B_bf16.safetensors"
    "wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors"
    "wan2.2_fun_inpaint_5B_bf16.safetensors"
    "wan2.2_fun_inpaint_high_noise_14B_bf16.safetensors"
    "wan2.2_fun_inpaint_high_noise_14B_fp8_scaled.safetensors"
    "wan2.2_fun_inpaint_low_noise_14B_bf16.safetensors"
    "wan2.2_fun_inpaint_low_noise_14B_fp8_scaled.safetensors"
    "wan2.2_vace_high_noise_14B_bf16.safetensors"
    "wan2.2_vace_high_noise_14B_fp8_scaled.safetensors"
    "wan2.2_vace_low_noise_14B_bf16.safetensors"
    "wan2.2_vace_low_noise_14B_fp8_scaled.safetensors"
)
for file in "${DIFFUSION_FILES[@]}"; do
    download_file "diffusion_models" "$file"
done

# 2. Text Encoders -> clip (or text_encoders)
# Note: ComfyUI usually puts T5/CLIP in 'clip' or 'text_encoders'. 
# Repackaged structure uses 'text_encoders'.
echo "Downloading Text Encoders..."
TEXT_ENCODER_FILES=(
    "umt5_xxl_fp16.safetensors"
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
)
for file in "${TEXT_ENCODER_FILES[@]}"; do
    download_file "text_encoders" "$file"
done

# 3. VAE -> vae
echo "Downloading VAEs..."
VAE_FILES=(
    "wan2.2_vae.safetensors"
    "wan_2.1_vae.safetensors"
)
for file in "${VAE_FILES[@]}"; do
    download_file "vae" "$file"
done

# 4. Audio Encoders -> audio_encoders
echo "Downloading Audio Encoders..."
AUDIO_FILES=(
    "wav2vec2_large_english_fp16.safetensors"
)
for file in "${AUDIO_FILES[@]}"; do
    download_file "audio_encoders" "$file"
done

# 5. LoRAs -> loras
echo "Downloading LoRAs..."
LORA_FILES=(
    "chronoedit_distill_lora.safetensors"
    "wan2.2_animate_14B_relight_lora_bf16.safetensors"
    "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
    "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors"
)
for file in "${LORA_FILES[@]}"; do
    download_file "loras" "$file"
done

echo "All downloads completed!"

