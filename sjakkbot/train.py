"""Komplett AlphaZero-treningsløkke med automatisk Google Drive-lagring og resume.

Hver iterasjon gjør fire tydelige steg:
1. **Selvspill (`play_selfplay_games`):** Modellen spiller f.eks. 128 parallelle
   5x5-partier mot seg selv med Batched MCTS og lagrer alle trekkene i ReplayBuffer.
2. **Trening (`train_on_buffer`):** Vi trekker tilfeldige minibatches fra bufferet
   og oppdaterer de 2,56M vektene med `AdamW`, FP16 Tensor Cores og gradient clipping.
3. **Evaluering (hver N-te runde):** Måler ekte spillestyrke mot Random,
   Materiell-1ply og Materiell-2ply på faste parvise åpninger.
4. **Atomisk checkpointing:** Lagrer modell, optimizer, replay buffer og historikk
   til Google Drive etter HVER runde slik at treningen trygt kan gjenopptas senere.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from sjakkbot.encoding import NUM_INPUT_PLANES
from sjakkbot.evaluate import (
    GreedyMaterialAgent,
    MinimaxMaterialAgent,
    RandomAgent,
    play_match_vs_agent,
)
from sjakkbot.game import ACTION_SIZE, BOARD_SIZE
from sjakkbot.mcts import MCTSConfig
from sjakkbot.model import AlphaZeroNet, compute_alphazero_loss, count_parameters
from sjakkbot.replay_buffer import ReplayBuffer
from sjakkbot.selfplay import SelfPlayConfig, play_selfplay_games


@dataclass
class TrainConfig:
    """Alle treningsinnstillinger samlet på ett sted (lett å justere fra Colab)."""

    # Selvspill (optimalisert fra Celle 8-målingen på Tesla T4)
    games_per_iteration: int = 128
    parallel_games: int = 128
    num_simulations: int = 128
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.5
    dirichlet_epsilon: float = 0.25
    temp_threshold_ply: int = 12
    max_plies: int = 150
    max_halfmove_clock: int = 50

    # Replay buffer og gradient-oppdatering
    replay_buffer_capacity: int = 80_000
    batch_size: int = 256
    train_steps_per_iteration: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    use_amp: bool = True

    # Evaluering underveis
    eval_every: int = 2
    eval_games: int = 20
    eval_simulations: int = 64

    # Lagring og reproduserbarhet
    checkpoint_dir: str = "checkpoints/5x5_v1"
    snapshot_every: int = 5
    seed: int = 42


def load_model_from_checkpoint(
    filepath: str,
    device: Optional[torch.device] = None,
) -> AlphaZeroNet:
    """Laster inn en lagret `AlphaZeroNet` fra enten `latest.pt` eller en snapshot-fil."""
    target_device = device if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    payload = torch.load(filepath, map_location=target_device, weights_only=False)
    model_cfg = payload.get("model_config", {})
    model = AlphaZeroNet(**model_cfg).to(target_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


class Trainer:
    """Styrer hele AlphaZero-treningen med full støtte for lagring og gjenopptakelse."""

    def __init__(
        self,
        model: AlphaZeroNet,
        config: TrainConfig,
        device: Optional[torch.device] = None,
        buffer: Optional[ReplayBuffer] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        iteration: int = 0,
        total_games: int = 0,
        total_train_steps: int = 0,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.config = config
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.optimizer = optimizer if optimizer is not None else torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.buffer = buffer if buffer is not None else ReplayBuffer(
            capacity=config.replay_buffer_capacity,
            state_shape=(NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE),
            action_size=ACTION_SIZE,
        )
        self.iteration = iteration
        self.total_games = total_games
        self.total_train_steps = total_train_steps
        self.history: List[Dict[str, Any]] = list(history) if history is not None else []
        self.rng = np.random.default_rng(config.seed + iteration * 997)
        self._use_cuda_amp = bool(config.use_amp and self.device.type == "cuda")
        self._scaler: Optional[torch.amp.GradScaler] = (
            torch.amp.GradScaler("cuda") if self._use_cuda_amp else None
        )

    @classmethod
    def resume_or_create(
        cls,
        config: TrainConfig,
        model_kwargs: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> "Trainer":
        """Gjenopptar automatisk fra `latest.pt` hvis den finnes, ellers starter fra bunnen av."""
        target_device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        latest_path = os.path.join(config.checkpoint_dir, "latest.pt")
        buffer_path = os.path.join(config.checkpoint_dir, "replay_buffer.npz")

        if os.path.exists(latest_path):
            payload = torch.load(latest_path, map_location=target_device, weights_only=False)
            model_cfg = payload.get("model_config", {})
            model = AlphaZeroNet(**model_cfg).to(target_device)
            model.load_state_dict(payload["model_state_dict"])

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            if "optimizer_state_dict" in payload:
                optimizer.load_state_dict(payload["optimizer_state_dict"])
                # Bruk nyeste LR/weight_decay fra config hvis brukeren har justert dem
                for pg in optimizer.param_groups:
                    pg["lr"] = config.learning_rate
                    pg["weight_decay"] = config.weight_decay

            if os.path.exists(buffer_path):
                buffer = ReplayBuffer.load(buffer_path, capacity=config.replay_buffer_capacity)
            else:
                buffer = ReplayBuffer(
                    capacity=config.replay_buffer_capacity,
                    state_shape=(NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE),
                    action_size=ACTION_SIZE,
                )

            iteration = int(payload.get("iteration", 0))
            total_games = int(payload.get("total_games", 0))
            total_train_steps = int(payload.get("total_train_steps", 0))
            history = list(payload.get("history", []))

            print(
                f"[Resume] Gjenopptok fra iterasjon {iteration} "
                f"({total_games:,} partier, buffer={len(buffer):,} stillinger) "
                f"fra {latest_path}"
            )
            return cls(
                model=model,
                config=config,
                device=target_device,
                buffer=buffer,
                optimizer=optimizer,
                iteration=iteration,
                total_games=total_games,
                total_train_steps=total_train_steps,
                history=history,
            )

        kwargs = model_kwargs if model_kwargs is not None else {}
        torch.manual_seed(config.seed)
        model = AlphaZeroNet(**kwargs).to(target_device)
        print(
            f"[Ny trening] Opprettet AlphaZeroNet ({count_parameters(model):,} parametere) "
            f"på {target_device}. Lagrer checkpoints til: {config.checkpoint_dir}"
        )
        return cls(model=model, config=config, device=target_device)

    def train_on_buffer(self, num_steps: int) -> Dict[str, float]:
        """Kjører `num_steps` gradientsteg på tilfeldige minibatches fra ReplayBuffer."""
        t0 = time.perf_counter()
        self.model.train()

        total_loss_sum = 0.0
        value_loss_sum = 0.0
        policy_loss_sum = 0.0

        for _ in range(num_steps):
            states_np, policies_np, values_np = self.buffer.sample_batch(
                self.config.batch_size, rng=self.rng
            )
            x = torch.from_numpy(states_np).to(self.device, non_blocking=True)
            target_p = torch.from_numpy(policies_np).to(self.device, non_blocking=True)
            target_v = torch.from_numpy(values_np).to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            if self._use_cuda_amp and self._scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, values = self.model(x)
                    total_loss, value_loss, policy_loss = compute_alphazero_loss(
                        logits, values, target_p, target_v
                    )
                self._scaler.scale(total_loss).backward()
                self._scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.max_grad_norm
                )
                self._scaler.step(self.optimizer)
                self._scaler.update()
            else:
                logits, values = self.model(x)
                total_loss, value_loss, policy_loss = compute_alphazero_loss(
                    logits, values, target_p, target_v
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.max_grad_norm
                )
                self.optimizer.step()

            total_loss_sum += float(total_loss.item())
            value_loss_sum += float(value_loss.item())
            policy_loss_sum += float(policy_loss.item())

        steps = max(1, num_steps)
        return {
            "steps": num_steps,
            "total_loss": total_loss_sum / steps,
            "value_loss": value_loss_sum / steps,
            "policy_loss": policy_loss_sum / steps,
            "elapsed_sec": time.perf_counter() - t0,
        }

    def evaluate_model(self) -> Dict[str, Any]:
        """Evaluerer gjeldende modell mot Random, Materiell-1ply og Materiell-2ply."""
        eval_mcts_cfg = MCTSConfig(
            num_simulations=self.config.eval_simulations,
            c_puct=self.config.c_puct,
            use_amp=False,  # Evaluering har små batcher (<=20), der FP32 er raskest på T4
        )
        opponents = [RandomAgent(), GreedyMaterialAgent(), MinimaxMaterialAgent()]
        eval_summary: Dict[str, Any] = {}

        for opp in opponents:
            # Fast seed så alle iterasjoner måles på eksakt samme parvise åpninger
            res = play_match_vs_agent(
                model=self.model,
                opponent=opp,
                num_games=self.config.eval_games,
                mcts_config=eval_mcts_cfg,
                opening_plies=2,
                rng=np.random.default_rng(12345),
            )
            eval_summary[opp.name] = {
                "score": res.score,
                "wins": res.wins,
                "draws": res.draws,
                "losses": res.losses,
                "avg_ply": res.avg_ply,
                "elapsed_sec": res.elapsed_sec,
            }
        return eval_summary

    def save_checkpoint(self, save_snapshot: bool = False) -> str:
        """Lagrer full treningsstatus atomisk (trygt mot avbrudd i Google Drive)."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        latest_path = os.path.join(self.config.checkpoint_dir, "latest.pt")
        buffer_path = os.path.join(self.config.checkpoint_dir, "replay_buffer.npz")
        history_path = os.path.join(self.config.checkpoint_dir, "history.json")

        payload = {
            "iteration": self.iteration,
            "total_games": self.total_games,
            "total_train_steps": self.total_train_steps,
            "model_config": self.model.get_config(),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_config": asdict(self.config),
            "history": self.history,
        }
        tmp_latest = latest_path + ".tmp"
        torch.save(payload, tmp_latest)
        os.replace(tmp_latest, latest_path)

        # Lagre kompakt replay buffer (~10–15 MB ved 80k stillinger)
        self.buffer.save(buffer_path)

        # Lagre lesbar JSON-historikk
        tmp_hist = history_path + ".tmp"
        with open(tmp_hist, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        os.replace(tmp_hist, history_path)

        if save_snapshot:
            snap_path = os.path.join(
                self.config.checkpoint_dir, f"iter_{self.iteration:04d}.pt"
            )
            snap_payload = {
                "iteration": self.iteration,
                "total_games": self.total_games,
                "model_config": self.model.get_config(),
                "model_state_dict": self.model.state_dict(),
            }
            tmp_snap = snap_path + ".tmp"
            torch.save(snap_payload, tmp_snap)
            os.replace(tmp_snap, snap_path)

        return latest_path

    def run_iteration(self) -> Dict[str, Any]:
        """Kjører én komplett AlphaZero-iterasjon (selvspill -> trening -> evaluering -> lagring)."""
        iter_t0 = time.perf_counter()
        self.iteration += 1

        # 1. Parallelt selvspill på GPU
        sp_cfg = SelfPlayConfig(
            num_games=self.config.games_per_iteration,
            parallel_games=self.config.parallel_games,
            temp_threshold_ply=self.config.temp_threshold_ply,
            max_plies=self.config.max_plies,
            max_halfmove_clock=self.config.max_halfmove_clock,
        )
        # Bruk FP16 i selvspill når vi kjører store parallelle batcher (>= 64)
        mcts_cfg = MCTSConfig(
            num_simulations=self.config.num_simulations,
            c_puct=self.config.c_puct,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_epsilon=self.config.dirichlet_epsilon,
            use_amp=(self.config.use_amp and self.config.parallel_games >= 64),
        )
        samples, sp_stats = play_selfplay_games(
            model=self.model,
            mcts_config=mcts_cfg,
            selfplay_config=sp_cfg,
            rng=self.rng,
        )
        self.buffer.extend(samples)
        self.total_games += sp_stats.num_games

        # 2. Tren nettverket på tilfeldige batcher fra ReplayBuffer
        #    Skaler antall steg skånsomt helt i starten for å unngå overtilpasning på få partier
        max_healthy_steps = max(40, (len(self.buffer) // max(1, self.config.batch_size)) * 4)
        num_steps = min(self.config.train_steps_per_iteration, max_healthy_steps)
        train_metrics = self.train_on_buffer(num_steps)
        self.total_train_steps += num_steps

        # 3. Valgfri evaluering mot klassiske sjakkboter
        eval_metrics: Optional[Dict[str, Any]] = None
        should_eval = self.config.eval_every > 0 and (
            self.iteration == 1 or self.iteration % self.config.eval_every == 0
        )
        if should_eval:
            eval_metrics = self.evaluate_model()

        total_elapsed = time.perf_counter() - iter_t0
        record: Dict[str, Any] = {
            "iteration": self.iteration,
            "total_games": self.total_games,
            "buffer_size": len(self.buffer),
            "selfplay": {
                "num_games": sp_stats.num_games,
                "num_samples": sp_stats.num_samples,
                "white_wins": sp_stats.white_wins,
                "black_wins": sp_stats.black_wins,
                "draws": sp_stats.draws,
                "checkmate_rate": sp_stats.checkmate_rate,
                "avg_ply": sp_stats.avg_ply,
                "reasons": sp_stats.reasons,
                "elapsed_sec": sp_stats.elapsed_sec,
                "moves_per_sec": sp_stats.moves_per_sec,
            },
            "train": train_metrics,
            "eval": eval_metrics,
            "elapsed_sec": total_elapsed,
        }
        self.history.append(record)

        # 4. Lagre checkpoint til disk / Google Drive
        save_snap = self.config.snapshot_every > 0 and (
            self.iteration == 1 or self.iteration % self.config.snapshot_every == 0
        )
        self.save_checkpoint(save_snapshot=save_snap)

        # Ryddig loggutskrift
        print(
            f"Iter {self.iteration:3d} | "
            f"Selvspill: {sp_stats.num_games} partier ({sp_stats.white_wins}H/{sp_stats.black_wins}S/{sp_stats.draws}R, "
            f"matt={sp_stats.checkmate_rate * 100:4.1f}%, snitt={sp_stats.avg_ply:4.1f} ply, {sp_stats.elapsed_sec:5.1f}s) | "
            f"Loss: tot={train_metrics['total_loss']:.3f} "
            f"(val={train_metrics['value_loss']:.3f}, pol={train_metrics['policy_loss']:.3f}) | "
            f"Buf={len(self.buffer):,}"
        )
        if eval_metrics is not None:
            parts = [
                f"{name}={info['score'] * 100:5.1f}% (+{info['wins']} ={info['draws']} -{info['losses']})"
                for name, info in eval_metrics.items()
            ]
            print("         ↳ Eval: " + " | ".join(parts))

        return record

    def train(self, num_iterations: int) -> List[Dict[str, Any]]:
        """Kjører `num_iterations` ekstra treningsiterasjoner."""
        records: List[Dict[str, Any]] = []
        for _ in range(num_iterations):
            records.append(self.run_iteration())
        return records
