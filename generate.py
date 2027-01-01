"""Prepare what background augmentation needs. Run once, before training.

  python generate.py backgrounds --n 300     # Stable Diffusion -> generated/backgrounds/
  python generate.py masks                   # U2-Net feather masks -> generated/masks/

Both skip files that already exist, so they can be stopped and resumed.
"""
import argparse
import os

from PIL import Image

PROMPTS = [  # no wood or plain white/grey/black: those stay unseen for the robustness test
    "green grass lawn", "dry soil and small pebbles", "wet beach sand", "forest floor with dead leaves",
    "gravel path", "grey rock surface with lichen", "snow on the ground", "shallow water over mud",
    "moss covering the ground", "woven fabric cloth", "crumpled brown kraft paper",
    "concrete pavement", "patterned tablecloth", "open palm of a hand", "dry straw and hay",
]
SUFFIX = ", close-up photo taken from above, natural light, empty"
NEGATIVE = "feather, bird, animal, text, watermark"


def backgrounds(args):
    import torch
    from diffusers import StableDiffusionPipeline

    out = os.path.join(args.out, "backgrounds")
    os.makedirs(out, exist_ok=True)
    todo = [i for i in range(args.n) if not os.path.exists(os.path.join(out, f"bg_{i:04d}.jpg"))]
    if not todo:
        print("Nothing to do")
        return
    cuda = torch.cuda.is_available()
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16 if cuda else torch.float32)
    if cuda:  # fits a 4 GB card
        pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()
    for i in todo:
        result = pipe(PROMPTS[i % len(PROMPTS)] + SUFFIX, negative_prompt=NEGATIVE,
                      num_inference_steps=args.steps,
                      generator=torch.Generator("cpu").manual_seed(args.seed + i))
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            continue  # the safety filter returns a black image
        result.images[0].save(os.path.join(out, f"bg_{i:04d}.jpg"), quality=95)


def masks(args):
    import robustness
    from data import read_csv

    out = os.path.join(args.out, "masks")
    robustness.MASK_DIR = os.path.join(args.out, "mask_cache")
    os.makedirs(robustness.MASK_DIR, exist_ok=True)
    df = read_csv(args.train_csv, args.image_root, args.file_col, args.label_col)
    rejected = 0
    for n, path in enumerate(df["path"], 1):
        target = os.path.join(out, path + ".png")
        if not os.path.exists(target):
            with Image.open(os.path.join(args.image_root, path)) as opened:
                mask = robustness.foreground(opened.convert("RGB"))
            if mask is None:
                rejected += 1  # unusable mask: this image keeps its own background
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                mask.save(target)
        if n % 500 == 0:
            print(f"{n}/{len(df)}")
    print(f"Done. {rejected} images had no usable mask")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["backgrounds", "masks"])
    p.add_argument("--out", default="generated")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--train-csv", default="data/train_top_100_species.csv")
    p.add_argument("--image-root", default="images")
    p.add_argument("--file-col", default="filename")
    p.add_argument("--label-col", default="species")
    a = p.parse_args()
    backgrounds(a) if a.task == "backgrounds" else masks(a)
