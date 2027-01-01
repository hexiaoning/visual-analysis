"""Offline research probe for the Blur2Vid outsidephotos checkpoint, present interval only."""
import os
import sys
from pathlib import Path
import argparse
import time
def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("network disabled in offline inference")


import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file




def expand(block, args):
    block.float()


def release(block, args, output):
    block.to_empty(device="meta")


@torch.no_grad()
def cache():
    from transformers import T5Config, T5EncoderModel, T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained("tokenizer", local_files_only=True)
    ids = tokenizer("", max_length=226, truncation=True, padding="max_length", return_tensors="pt").input_ids
    if ids.tolist() != [[1] + [0] * 225]:
        raise ValueError("unexpected empty T5 input")
    cfg = T5Config.from_pretrained("text_encoder", local_files_only=True)
    with torch.device("meta"):
        net = T5EncoderModel(cfg)
    weights = {}
    for path in sorted(Path("text_encoder").glob("model-*.safetensors")):
        weights.update(load_file(str(path)))
    weights["encoder.embed_tokens.weight"] = weights["shared.weight"]
    net.load_state_dict(weights, assign=True, strict=True)
    del weights
    net.eval()
    net.encoder.embed_tokens.float()
    net.encoder.final_layer_norm.float()
    for block in net.encoder.block:
        block.register_forward_pre_hook(expand)
        block.register_forward_hook(release)
    embedding = net(ids).last_hidden_state
    if embedding.shape != (1, 226, 4096) or not torch.isfinite(embedding).all():
        raise ValueError("invalid T5 output")
    print(embedding.shape, embedding.std().item(), flush=True)
    np.save("empty.npy", embedding.numpy(), allow_pickle=False)


def build(cls, folder, weights):
    config = cls.load_config(folder, local_files_only=True)
    with torch.device("meta"):
        model = cls.from_config(config)
    model.load_state_dict(load_file(str(weights)), strict=True, assign=True)
    return model.eval().float()


@torch.no_grad()
def run(args):
    from cogvideo_transformer import CogVideoXTransformer3DModel
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler
    from helpers import get_conditioning, random_insert_latent_frame, transform_intervals
    start = time.monotonic()

    def log(label):
        print(round(time.monotonic() - start, 2), label, flush=True)

    size = args.size
    if size < 64 or size % 32 or args.steps < 1:
        raise ValueError("invalid size or steps")
    if args.smoke:
        prompt = torch.zeros(1, 226, 4096)
    else:
        prompt = torch.from_numpy(np.load("empty.npy", allow_pickle=False)).float()
        if prompt.shape != (1, 226, 4096) or not torch.isfinite(prompt).all() or not prompt.any():
            raise ValueError("invalid empty prompt")
    vae = build(AutoencoderKLCogVideoX, "vae", "vae/diffusion_pytorch_model.safetensors")
    log("vae")
    model = build(CogVideoXTransformer3DModel, "transformer", "blur.safetensors")
    log("transformer")
    inp, out, count = get_conditioning(in_start=0, in_end=16, out_start=0, out_end=16)
    for path in args.images:
        scheduler = CogVideoXDPMScheduler.from_pretrained("scheduler", local_files_only=True)
        scheduler.set_timesteps(args.steps)
        rng = torch.Generator().manual_seed(args.seed)
        noise = torch.randn(1, 5, 16, size // 8, size // 8, generator=rng) * scheduler.init_noise_sigma
        with Image.open(path) as im:
            if im.width != im.height:
                raise ValueError("expected a square observation crop")
            rgb = np.array(im.convert("RGB").resize((size, size)))
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1
        cond = vae.encode(x).latent_dist.sample(rng).transpose(1, 2)
        cond *= vae.config.scaling_factor ** (-1 if vae.config.invert_scale_latents else 1)
        initial, _, mask, intervals = random_insert_latent_frame(
            cond, noise, noise, transform_intervals(inp[None]), transform_intervals(out[None]), "just_one")
        z, prev = initial.clone(), None
        log(path.name)
        for i, t in enumerate(scheduler.timesteps):
            data = scheduler.scale_model_input(z, t)
            data[mask] = initial[mask]
            pred = model(hidden_states=data, encoder_hidden_states=prompt, timestep=t.expand(1),
                         intervals=intervals, condition_mask=mask, return_dict=False)[0]
            z, prev = scheduler.step(pred, prev, t, scheduler.timesteps[i-1] if i else None,
                                     z, generator=rng, return_dict=False)
            log(f"step {i+1} of {args.steps}")
        latents = z[~mask][None].transpose(1, 2) / vae.config.scaling_factor
        frames = vae.decode(latents).sample[0].permute(1, 2, 3, 0)[:count]
        if frames.shape != (16, size, size, 3) or not torch.isfinite(frames).all():
            raise ValueError("invalid model output")
        if not args.smoke:
            dest = args.output / f"{path.stem}-{args.seed}-{size}-{args.steps}"
            dest.mkdir(parents=True, exist_ok=False)
            for j, frame in enumerate(((frames + 1)*127.5).round().clamp(0, 255).byte().numpy()):
                Image.fromarray(frame).save(dest / f"{j:02}.png")
        log(f"decoded {frames.shape}, smoke={args.smoke}")


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.addaudithook(offline)
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--cache-empty", action="store_true")
    p.add_argument("--output", type=Path, default=Path("generated"))
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    options = p.parse_args()
    if options.cache_empty and not options.images and not options.smoke:
        cache()
    elif options.images and not options.cache_empty:
        run(options)
    else:
        p.error("provide square crops or --cache-empty separately")