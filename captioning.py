import os
import sys
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

MODEL_ID = "microsoft/florence-2-large"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = DEVICE == "cuda"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# ----------------------------
# Read prefix prompt from stdin
# ----------------------------
prefix = sys.stdin.readline().strip()
if not prefix:
    raise SystemExit("ERROR: stdin prompt is empty")

# ----------------------------
# Load Florence-2
# ----------------------------
print("Loading Florence-2...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
).to(DEVICE)

# Convert model to fp16 if GPU
if USE_FP16:
    model = model.half()

model.eval()

print("Loaded.\n")


# ----------------------------
# Caption function
# ----------------------------
def caption_image(path):
    image = Image.open(path).convert("RGB")

    inputs = processor(
        text="<CAPTION>",
        images=image,
        return_tensors="pt"
    )

    # Move inputs to device
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # ✅ Fix dtype mismatch
    if USE_FP16:
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].half()

    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=64
        )

    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    return text.strip()


# ----------------------------
# Process all images
# ----------------------------
for fn in os.listdir("."):
    ext = os.path.splitext(fn)[1].lower()
    if ext not in IMAGE_EXTS:
        continue

    print("Captioning:", fn)

    try:
        cap = caption_image(fn)

        final = f"{prefix}, {cap}"

        with open(fn + ".txt", "w", encoding="utf-8") as f:
            f.write(final)

        print("Saved:", fn + ".txt")

    except Exception as e:
        print("FAILED:", fn, e)

print("\nDone.")

