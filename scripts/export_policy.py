"""
Step 4 — Export the trained BC policy for deployment.

Loads a training checkpoint (outputs/checkpoints/best.pt) and produces
three artefacts in outputs/exports/:

    policy_weights.pt  — raw PyTorch state-dict  (reload / fine-tune)
    policy_jit.pt      — TorchScript traced model (Isaac Lab)
    policy.onnx        — ONNX graph               (MuJoCo / onnxruntime / C++)

The TorchScript and ONNX artefacts are built from InferenceWrapper, which
embeds the normalisation buffers so no external pre-processing is required.

Usage:
    uv run bc-export
    uv run bc-export --checkpoint outputs/checkpoints/best.pt \\
                     --output-dir outputs/exports
"""
import argparse
from pathlib import Path

import torch

from src.model import BCPolicy, InferenceWrapper

DEFAULT_CHECKPOINT = "outputs/checkpoints/best.pt"
DEFAULT_OUTPUT_DIR = "outputs/exports"


def load_checkpoint(path: str | Path) -> dict:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    required = {"model_state_dict", "config", "norm_stats"}
    missing = required - set(ckpt.keys())
    if missing:
        raise KeyError(
            f"Checkpoint is missing keys: {missing}. "
            "Make sure the checkpoint was saved by bc-train."
        )
    return ckpt


def build_wrapper(ckpt: dict) -> InferenceWrapper:
    cfg = ckpt["config"]
    norm = ckpt["norm_stats"]

    policy = BCPolicy(
        obs_dim=cfg["obs_dim"],
        action_dim=cfg["action_dim"],
        img_latent_dim=cfg["img_latent_dim"],
        obs_latent_dim=cfg["obs_latent_dim"],
    )
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    wrapper = InferenceWrapper(
        policy=policy,
        state_mean=torch.tensor(norm["state_mean"]),
        state_std=torch.tensor(norm["state_std"]),
        action_mean=torch.tensor(norm["action_mean"]),
        action_std=torch.tensor(norm["action_std"]),
    )
    wrapper.eval()
    return wrapper


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export BC policy to TorchScript and ONNX."
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="Path to best.pt produced by bc-train")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory where exported artefacts are written")
    parser.add_argument("--image-h", type=int, default=None,
                        help="Image height for trace (read from checkpoint if omitted)")
    parser.add_argument("--image-w", type=int, default=None,
                        help="Image width for trace (read from checkpoint if omitted)")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version (default: 17)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run `uv run bc-train` first."
        )

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]

    print(
        f"  obs_dim      : {cfg['obs_dim']}\n"
        f"  action_dim   : {cfg['action_dim']}\n"
        f"  img_latent   : {cfg['img_latent_dim']}\n"
        f"  obs_latent   : {cfg['obs_latent_dim']}\n"
        f"  trained on epoch: {ckpt.get('epoch', '?')}  "
        f"val_loss={ckpt.get('val_loss', '?'):.4f}"
    )

    wrapper = build_wrapper(ckpt)

    # Determine spatial resolution for example inputs
    img_shape: list = cfg.get("image_shape", [3, 224, 224])
    h = args.image_h or img_shape[1]
    w = args.image_w or img_shape[2]
    obs_dim: int = cfg["obs_dim"]

    img_ex = torch.zeros(1, 3, h, w)
    state_ex = torch.zeros(1, obs_dim)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Raw PyTorch weights — for fine-tuning or reloading BCPolicy
    # ------------------------------------------------------------------ #
    weights_path = output_dir / "policy_weights.pt"
    torch.save(ckpt["model_state_dict"], weights_path)
    print(f"\n[1/3] Saved raw weights    → {weights_path}")

    # ------------------------------------------------------------------ #
    # 2. TorchScript (torch.jit.trace) — Isaac Lab native format
    # ------------------------------------------------------------------ #
    jit_path = output_dir / "policy_jit.pt"
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (img_ex, state_ex))
    traced.save(str(jit_path))
    print(f"[2/3] Saved TorchScript    → {jit_path}")

    # ------------------------------------------------------------------ #
    # 3. ONNX — MuJoCo / onnxruntime / C++ runtime
    # ------------------------------------------------------------------ #
    onnx_path = output_dir / "policy.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (img_ex, state_ex),
            str(onnx_path),
            input_names=["image", "state"],
            output_names=["action"],
            dynamic_axes={
                "image": {0: "batch"},
                "state": {0: "batch"},
                "action": {0: "batch"},
            },
            opset_version=args.opset,
        )
    print(f"[3/3] Saved ONNX           → {onnx_path}")

    # Optional: validate ONNX graph
    try:
        import onnx  # noqa: PLC0415
        onnx.checker.check_model(str(onnx_path))
        print("      ONNX graph check  : OK")
    except ImportError:
        pass

    print(
        f"\nExport complete. Artefacts in {output_dir.resolve()}/\n"
        f"\n  policy_weights.pt  — raw state-dict (fine-tune / reload BCPolicy)"
        f"\n  policy_jit.pt      — TorchScript; load with torch.jit.load()"
        f"\n  policy.onnx        — ONNX graph; load with onnxruntime"
        f"\n"
        f"\nIsaac Lab example:"
        f"\n  policy = torch.jit.load('{jit_path}').to(device).eval()"
        f"\n  action = policy(image_tensor, state_tensor)"
        f"\n"
        f"\nMuJoCo / onnxruntime example:"
        f"\n  import onnxruntime as ort"
        f"\n  sess = ort.InferenceSession('{onnx_path}')"
        f"\n  action = sess.run(['action'], {{'image': img_np, 'state': state_np}})[0]"
    )


if __name__ == "__main__":
    main()
