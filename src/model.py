"""
BC Policy architecture.

Three modules are exposed:

  ImageEncoder  — lightweight CNN: (B, 3, H, W) → (B, img_latent_dim)
  ObsEncoder    — two-layer MLP:   (B, obs_dim)  → (B, obs_latent_dim)
  PolicyHead    — two-layer MLP:   (B, img_latent_dim + obs_latent_dim) → (B, action_dim)

  BCPolicy      — composes the three modules for training.
                  forward(image, state) → normalised action prediction

  InferenceWrapper — TorchScript-compatible shell around BCPolicy.
                     Embeds normalisation buffers so that the exported
                     .pt / .onnx artefacts are self-contained.
                     Expects raw simulator observations (float [0,1] images,
                     raw joint values) and returns un-normalised actions.
"""
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ImageEncoder(nn.Module):
    """
    Shallow CNN that maps a single RGB frame to a fixed-size latent vector.

    Architecture:
        Conv2d(3 → 32,  k=3, p=1) + ReLU + MaxPool2d(2)
        Conv2d(32 → 64, k=3, p=1) + ReLU + MaxPool2d(2)
        Conv2d(64 → 128, k=3, p=1) + ReLU + AdaptiveAvgPool2d(4, 4)
        Flatten → Linear(128 * 16, latent_dim)

    The AdaptiveAvgPool makes the encoder resolution-agnostic (any H × W ≥ 8).
    """

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.cnn(x).flatten(1))


class ObsEncoder(nn.Module):
    """Two-layer MLP for proprioceptive state (joints / gripper)."""

    def __init__(self, obs_dim: int, latent_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PolicyHead(nn.Module):
    """Two-layer MLP that maps the fused embedding to an action."""

    def __init__(self, input_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Training module
# ---------------------------------------------------------------------------

class BCPolicy(nn.Module):
    """
    Behaviour Cloning policy used during training.

    Inputs are expected to be already normalised (BCDataset handles this):
        image : (B, 3, H, W) float32, pixel values in [0, 1]
        state : (B, obs_dim) float32, z-score normalised
    Output:
        action: (B, action_dim) float32, z-score normalised prediction
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        img_latent_dim: int = 256,
        obs_latent_dim: int = 128,
    ) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(img_latent_dim)
        self.obs_encoder = ObsEncoder(obs_dim, obs_latent_dim)
        self.policy_head = PolicyHead(img_latent_dim + obs_latent_dim, action_dim)

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        img_feat = self.image_encoder(image)
        obs_feat = self.obs_encoder(state)
        return self.policy_head(torch.cat([img_feat, obs_feat], dim=-1))


# ---------------------------------------------------------------------------
# Inference wrapper (TorchScript-compatible, exported to .pt and .onnx)
# ---------------------------------------------------------------------------

class InferenceWrapper(nn.Module):
    """
    Self-contained inference module that embeds normalisation parameters as
    registered buffers — no external pre-processing needed at deploy time.

    Input contract (must match the simulator output format):
        image : (B, 3, H, W) float32, pixel values in [0, 1]
                If your simulator provides uint8 [0, 255] images,
                divide by 255.0 before calling this wrapper.
        state : (B, obs_dim) float32, raw joint values (un-normalised)

    Output:
        action: (B, action_dim) float32, un-normalised (original action scale)

    The forward signature uses only tensor inputs — required for torch.jit.trace
    and ONNX export compatibility.
    """

    def __init__(
        self,
        policy: BCPolicy,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
    ) -> None:
        super().__init__()
        self.policy = policy
        # Registered as buffers so they are saved with the model state and
        # moved to the correct device automatically.
        self.register_buffer("state_mean", state_mean.float())
        self.register_buffer("state_std", state_std.float())
        self.register_buffer("action_mean", action_mean.float())
        self.register_buffer("action_std", action_std.float())

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        norm_state = (state.float() - self.state_mean) / self.state_std
        norm_action = self.policy(image.float(), norm_state)
        return norm_action * self.action_std + self.action_mean
