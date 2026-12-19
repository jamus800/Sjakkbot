"""AlphaZero-inspirert nevralt nettverk (ResNet) i PyTorch for sjakk.

Arkitekturen følger hovedideen fra DeepMinds AlphaZero-artikkel, skalert passe
for 5x5 Gardner-sjakk (men med parametre som gjør at samme klasse enkelt kan
skaleres opp til 8x8 senere):

    Input (B, 15, 5, 5)
           │
           ▼
    Inngangslag (Conv 3x3 + BatchNorm + ReLU)
           │
           ▼
    Residual Tower (N stk ResidualBlock med skip connections)
          ╱ ╲
         ╱   ╲
        ▼     ▼
  Policy-hode  Value-hode
  (B, 625)     (B,) i [-1, +1]

- **Policy-hodet** anslår hvilke trekk som ser mest lovende ut (intuisjon).
- **Value-hodet** anslår hvem som står best i stillingen (+1 = jeg vinner,
  0 = remis, -1 = jeg taper).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sjakkbot.encoding import NUM_INPUT_PLANES, encode_states
from sjakkbot.game import ACTION_SIZE, BOARD_SIZE, GardnerState


class ResidualBlock(nn.Module):
    """Én residual-blokk: to 3x3-konvolusjoner pluss en snarvei (skip connection).

    Snarveien (`out + x`) gjør at nettverket kan lære dypere sjakkmønstre uten at
    treningssignalene (gradientene) svekkes på vei bakover gjennom lagene.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class AlphaZeroNet(nn.Module):
    """To-hodet ResNet som predikerer både trekk-sannsynligheter og stillingsverdi."""

    def __init__(
        self,
        in_channels: int = NUM_INPUT_PLANES,
        board_size: int = BOARD_SIZE,
        action_size: int = ACTION_SIZE,
        num_res_blocks: int = 4,
        num_channels: int = 64,
        policy_channels: int = 32,
        value_channels: int = 8,
        value_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.board_size = board_size
        self.action_size = action_size
        self.num_res_blocks = num_res_blocks
        self.num_channels = num_channels

        # 1. Felles «stamme» (ser romlige mønstre på brettet)
        self.stem_conv = nn.Conv2d(in_channels, num_channels, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(num_channels)

        # 2. Residual-tårn (kombinerer brikker, trusler og taktiske mønstre)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_res_blocks)]
        )

        # 3. Policy-hode: produserer rå logits (score) for hvert av de 625 trekkene
        self.policy_conv = nn.Conv2d(num_channels, policy_channels, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(policy_channels)
        self.policy_fc = nn.Linear(policy_channels * board_size * board_size, action_size)

        # 4. Value-hode: produserer én vurdering i [-1, +1] for spilleren i trekket
        self.value_conv = nn.Conv2d(num_channels, value_channels, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_channels)
        self.value_fc1 = nn.Linear(value_channels * board_size * board_size, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Kjører en batch med brett-tensorer gjennom nettverket.

        Args:
            x: Tensor med form `(B, in_channels, board_size, board_size)`.

        Returns:
            policy_logits: Tensor med form `(B, action_size)` (rå score før softmax).
            value: Tensor med form `(B,)` med verdier i `(-1, +1)`.
        """
        h = F.relu(self.stem_bn(self.stem_conv(x)))
        h = self.res_blocks(h)

        # Policy-hode
        p = F.relu(self.policy_bn(self.policy_conv(h)))
        p = p.flatten(1)
        policy_logits = self.policy_fc(p)

        # Value-hode
        v = F.relu(self.value_bn(self.value_conv(h)))
        v = v.flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return policy_logits, value

    @torch.no_grad()
    def predict_batch(self, states: Sequence[GardnerState]) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluerer en liste med stillinger og returnerer maskerte sannsynligheter + verdier.

        Brukes av MCTS (Milepæl 3) for å evaluere mange stillinger samtidig på GPU.
        """
        if not states:
            return (
                np.zeros((0, self.action_size), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        device = next(self.parameters()).device
        was_training = self.training
        self.eval()
        try:
            x_np = encode_states(states)
            masks_np = np.asarray([s.get_legal_action_mask() for s in states], dtype=np.bool_)

            x = torch.from_numpy(x_np).to(device)
            masks = torch.from_numpy(masks_np).to(device)

            policy_logits, values = self(x)
            probs = masked_policy_probs(policy_logits, masks)

            return probs.cpu().numpy(), values.cpu().numpy()
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def predict(self, state: GardnerState) -> Tuple[np.ndarray, float]:
        """Evaluerer én stilling og returnerer `(policy_probs[625], value_float)`."""
        probs, values = self.predict_batch([state])
        return probs[0], float(values[0])

    def get_config(self) -> dict[str, int]:
        """Returnerer konfigurasjonen slik at modellen enkelt kan lagres og lastes inn senere."""
        return {
            "in_channels": self.in_channels,
            "board_size": self.board_size,
            "action_size": self.action_size,
            "num_res_blocks": self.num_res_blocks,
            "num_channels": self.num_channels,
            "policy_channels": self.policy_conv.out_channels,
            "value_channels": self.value_conv.out_channels,
            "value_hidden": self.value_fc1.out_features,
        }


def masked_policy_probs(policy_logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Konverterer rå policy-logits til sannsynligheter over kun lovlige trekk.

    Ulovlige trekk settes til -uendelig før softmax, slik at de får sannsynlighet 0.0
    og alle lovlige trekk summerer nøyaktig til 1.0.
    """
    mask = legal_mask > 0
    logits_f32 = policy_logits.float()
    masked_logits = logits_f32.masked_fill(~mask, float("-inf"))

    # Sikkerhet dersom en terminal stilling uten lovlige trekk sendes inn (unngår NaN)
    has_legal = mask.any(dim=-1, keepdim=True)
    safe_logits = torch.where(has_legal, masked_logits, torch.zeros_like(masked_logits))
    probs = F.softmax(safe_logits, dim=-1)
    return torch.where(has_legal, probs, torch.zeros_like(probs))


def compute_alphazero_loss(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Beregner AlphaZeros kombinerte tapsfunksjon (loss):

        total_loss = value_loss (MSE) + policy_loss (Cross-Entropy)

    - `value_loss` straffer feil i stillingsvurderingen `(v - z)^2`.
    - `policy_loss` straffer avvik mellom nettverkets trekkfordeling og MCTS-fordelingen `π`.

    Returns:
        (total_loss, value_loss, policy_loss)
    """
    value_loss = F.mse_loss(value_pred, target_value)
    log_probs = F.log_softmax(policy_logits, dim=-1)
    policy_loss = -(target_policy * log_probs).sum(dim=-1).mean()
    total_loss = value_loss + policy_loss
    return total_loss, value_loss, policy_loss


def count_parameters(model: nn.Module) -> int:
    """Teller antall trenbare vekter (parametere) i en PyTorch-modell."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
