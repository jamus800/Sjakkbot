"""Brettstørrelse-uavhengig AlphaZero ResNet (~2,56M parametere) i PyTorch.

Denne arkitekturen er bygget for **direkte overføring fra 5x5 til 8x8**:
100 % av vektene — stamme, alle 8 residual-blokker, konvolusjonelt Policy-hode
og Global-Pooled Value-hode — fungerer på både `(B, 20, 5, 5)` og `(B, 20, 8, 8)`
uten å endre eller kaste én eneste parameter!

    Input (B, 20, H, W)   [H=W=5 i 5x5, eller H=W=8 i 8x8]
           │
           ▼
    Inngangslag (Conv 3x3, 20 -> 128 + BatchNorm + ReLU)
           │
           ▼
    Residual Tower (8 stk ResidualBlock à 128 kanaler)  [~2,36M parametere]
          ╱ ╲
         ╱   ╲
        ▼     ▼
  Policy-hode (Conv)              Value-hode (Global Avg + Max Pool)
  Conv 3x3 (128->128)             Conv 1x1 (128->32) -> AvgPool + MaxPool (64)
  Conv 1x1 (128->73)              Linear(64->128) -> ReLU -> Linear(128->1) -> Tanh
  -> (B, 73*H*W)                  -> (B,) i (-1, +1)
     [1825 på 5x5, 4672 på 8x8]
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sjakkbot.encoding import NUM_INPUT_PLANES, encode_states
from sjakkbot.game import ACTION_SIZE, NUM_ACTION_PLANES, GardnerState


class ResidualBlock(nn.Module):
    """Én residual-blokk: to 3x3-konvolusjoner pluss snarvei (skip connection)."""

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
    """To-hodet, brettstørrelse-uavhengig AlphaZero ResNet (~2,56M parametere som standard)."""

    def __init__(
        self,
        in_channels: int = NUM_INPUT_PLANES,
        num_res_blocks: int = 8,
        num_channels: int = 128,
        action_planes: int = NUM_ACTION_PLANES,
        value_channels: int = 32,
        value_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_res_blocks = num_res_blocks
        self.num_channels = num_channels
        self.action_planes = action_planes
        self.value_channels = value_channels
        self.value_hidden = value_hidden

        # 1. Felles stamme
        self.stem_conv = nn.Conv2d(in_channels, num_channels, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(num_channels)

        # 2. Residual-tårn (hoveddelen av sjakkhjernen)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_res_blocks)]
        )

        # 3. Ekte AlphaZero konvolusjonelt Policy-hode: (B, C, H, W) -> (B, 73, H, W)
        #    Helt uavhengig av brettstørrelse og deler vektene over alle ruter!
        self.policy_conv1 = nn.Conv2d(
            num_channels, num_channels, kernel_size=3, padding=1, bias=False
        )
        self.policy_bn1 = nn.BatchNorm2d(num_channels)
        self.policy_conv2 = nn.Conv2d(num_channels, action_planes, kernel_size=1, bias=True)

        # 4. Brettstørrelse-uavhengig Value-hode (KataGo-stil Global Avg + Max Pooling):
        #    - AvgPool fanger opp samlet materiell og posisjonell balanse over brettet
        #    - MaxPool fanger opp lokale kritiske trusler (matt, gaffel, utsatte brikker)
        self.value_conv = nn.Conv2d(num_channels, value_channels, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_channels)
        self.value_fc1 = nn.Linear(value_channels * 2, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Kjører en batch med 5x5- eller 8x8-brett gjennom nettverket.

        Args:
            x: Tensor med form `(B, 20, H, W)` — fungerer for både `H=W=5` og `H=W=8`.

        Returns:
            policy_logits: Tensor med form `(B, 73 * H * W)` (`1825` på 5x5, `4672` på 8x8).
            value: Tensor med form `(B,)` med verdier i `(-1, +1)`.
        """
        h = F.relu(self.stem_bn(self.stem_conv(x)))
        h = self.res_blocks(h)

        # Policy-hode
        p = F.relu(self.policy_bn1(self.policy_conv1(h)))
        policy_logits = self.policy_conv2(p).flatten(1)

        # Value-hode (Global Avg + Max Pooling -> helt uavhengig av H og W)
        v = F.relu(self.value_bn(self.value_conv(h)))
        v_avg = F.adaptive_avg_pool2d(v, 1).flatten(1)
        v_max = F.adaptive_max_pool2d(v, 1).flatten(1)
        v_pooled = torch.cat([v_avg, v_max], dim=1)
        v_hidden = F.relu(self.value_fc1(v_pooled))
        value = torch.tanh(self.value_fc2(v_hidden)).squeeze(-1)

        return policy_logits, value

    @torch.no_grad()
    def predict_batch(
        self,
        states: Sequence[GardnerState],
        use_amp: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluerer en liste med 5x5-stillinger og returnerer maskerte sannsynligheter + verdier.

        Args:
            states: Stillinger som skal evalueres samlet i én GPU-batch.
            use_amp: Hvis True på CUDA-GPU, brukes FP16 Tensor Cores for ekstra hastighet.
        """
        if not states:
            return (
                np.zeros((0, ACTION_SIZE), dtype=np.float32),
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

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if (use_amp and device.type == "cuda")
                else nullcontext()
            )
            with amp_ctx:
                policy_logits, values = self(x)

            probs = masked_policy_probs(policy_logits, masks)
            return probs.cpu().numpy(), values.float().cpu().numpy()
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def predict(self, state: GardnerState, use_amp: bool = False) -> Tuple[np.ndarray, float]:
        """Evaluerer én stilling og returnerer `(policy_probs, value_float)`."""
        probs, values = self.predict_batch([state], use_amp=use_amp)
        return probs[0], float(values[0])

    def get_config(self) -> Dict[str, int]:
        """Returnerer arkitektur-konfigurasjonen for enkel lagring og lasting av checkpoints."""
        return {
            "in_channels": self.in_channels,
            "num_res_blocks": self.num_res_blocks,
            "num_channels": self.num_channels,
            "action_planes": self.action_planes,
            "value_channels": self.value_channels,
            "value_hidden": self.value_hidden,
        }


def masked_policy_probs(policy_logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Konverterer rå policy-logits til sannsynligheter over kun lovlige trekk."""
    mask = legal_mask > 0
    logits_f32 = policy_logits.float()
    masked_logits = logits_f32.masked_fill(~mask, float("-inf"))

    has_legal = mask.any(dim=-1, keepdim=True)
    safe_logits = torch.where(has_legal, masked_logits, torch.zeros_like(masked_logits))
    probs = F.softmax(safe_logits, dim=-1)
    return torch.where(has_legal, probs, torch.zeros_like(probs))


def compute_alphazero_loss(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
    policy_weights: Optional[torch.Tensor] = None,
    value_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Beregner AlphaZeros kombinerte tapsfunksjon i full float32-presisjon:

        total_loss = value_loss (vektet MSE) + policy_loss (vektet Cross-Entropy)

    Støtter per-eksempel vekter for:
    - Playout Cap Randomization (`policy_weights = 0` på raske trekk, `1` på dype søk)
    - Sluttspill-vekting av verdihodet (`value_weights` høyere mot slutten av partiet).
    """
    per_sample_val = (value_pred.float() - target_value.float()) ** 2
    if value_weights is not None:
        vw = value_weights.float()
        value_loss = (per_sample_val * vw).sum() / vw.sum().clamp_min(1e-8)
    else:
        value_loss = per_sample_val.mean()

    log_probs = F.log_softmax(policy_logits.float(), dim=-1)
    per_sample_pol = -(target_policy.float() * log_probs).sum(dim=-1)
    if policy_weights is not None:
        pw = policy_weights.float()
        pw_sum = pw.sum()
        policy_loss = torch.where(
            pw_sum > 1e-8,
            (per_sample_pol * pw).sum() / pw_sum.clamp_min(1e-8),
            torch.zeros((), dtype=per_sample_pol.dtype, device=per_sample_pol.device),
        )
    else:
        policy_loss = per_sample_pol.mean()

    total_loss = value_loss + policy_loss
    return total_loss, value_loss, policy_loss


def count_parameters(model: nn.Module) -> int:
    """Teller totalt antall trenbare vekter (parametere) i en PyTorch-modell."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: AlphaZeroNet) -> Dict[str, int]:
    """Viser hvor parameterne bor i nettverket (stamme, residual-tårn, policy- og value-hode)."""
    def _count(modules: Sequence[nn.Module]) -> int:
        return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)

    return {
        "stem": _count([model.stem_conv, model.stem_bn]),
        "res_tower": _count([model.res_blocks]),
        "policy_head": _count([model.policy_conv1, model.policy_bn1, model.policy_conv2]),
        "value_head": _count([model.value_conv, model.value_bn, model.value_fc1, model.value_fc2]),
        "total": count_parameters(model),
    }


def prepare_5x5_model_for_8x8(
    model: AlphaZeroNet,
    unseen_start_channel: int = 15,
    calibration_states: Optional[Sequence[object]] = None,
) -> AlphaZeroNet:
    """Klargjør en 5x5-trent modell for overføring til 8x8.

    Gjør to kirurgiske justeringer uten å ødelegge 5x5-kunnskapen:
    1. Nullstiller vektene til kanal 15..19 (rokade + en passant) i `stem_conv`,
       siden de var 0.0 under hele 5x5-treningen og ellers sprøyter tilfeldig støy.
    2. Hvis `calibration_states` (f.eks. symmetriske/balanserte 8x8-stillinger) gis inn,
       sentreres det ene bias-leddet `value_fc2.bias` slik at gjennomsnittlig 8x8-verdi
       starter på `0.0` (midt i det lineære området av `tanh` i stedet for klemt mot ±1).
    """
    if unseen_start_channel < model.in_channels:
        with torch.no_grad():
            model.stem_conv.weight[:, unseen_start_channel:, :, :].zero_()

    if calibration_states:
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                x = torch.from_numpy(encode_states(calibration_states)).to(device)
                _, values = model(x)
                # Beregn gjennomsnittlig pre-tanh-forskyvning og trekk den fra bias
                pre_tanh = torch.atanh(values.float().clamp(-0.9999, 0.9999))
                offset = float(pre_tanh.mean().item())
                model.value_fc2.bias.sub_(offset)
        finally:
            if was_training:
                model.train()

    return model
