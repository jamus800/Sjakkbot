"""Komplett AlphaZero-treningsløkke for både 5x5 og full 8x8-sjakk (med 5x5 -> 8x8 overføring).

Hver iterasjon gjør fire tydelige steg:
1. **Selvspill (`play_selfplay_games`):** Modellen spiller f.eks. 64–256 parallelle
   partier mot seg selv med Batched MCTS (på 1 eller flere CPU-arbeidere mot GPU)
   og lagrer alle trekkene i ReplayBuffer.
2. **Trening (`train_on_buffer`):** Vi trekker tilfeldige minibatches fra bufferet
   og oppdaterer de 2,56M vektene med `AdamW`, FP16 Tensor Cores og gradient clipping.
3. **Evaluering (hver N-te runde):** Måler ekte spillestyrke mot Random,
   Materiell-1ply og (valgfritt) Materiell-2ply på faste parvise åpninger.
4. **Atomisk checkpointing:** Lagrer modell, optimizer, replay buffer og historikk
   etter HVER runde slik at treningen trygt kan gjenopptas senere.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from sjakkbot.encoding import NUM_INPUT_PLANES
from sjakkbot.evaluate import (
    Agent,
    GreedyMaterialAgent,
    MinimaxMaterialAgent,
    RandomAgent,
    play_match_vs_agent,
)
from sjakkbot.game import ACTION_SIZE, BOARD_SIZE
from sjakkbot.mcts import MCTSConfig
from sjakkbot.model import (
    AlphaZeroNet,
    compute_alphazero_loss,
    count_parameters,
    prepare_5x5_model_for_8x8,
)
from sjakkbot.replay_buffer import ReplayBuffer
from sjakkbot.selfplay import SelfPlayConfig, make_initial_state_fn, play_selfplay_games


def _board_geometry(board_mode: str) -> Tuple[int, int]:
    """Returnerer `(board_size, action_size)` for enten '5x5' eller '8x8'."""
    mode = board_mode.strip().lower()
    if mode == "5x5":
        return BOARD_SIZE, ACTION_SIZE
    if mode == "8x8":
        from sjakkbot.chess8x8 import ACTION_SIZE_8X8, BOARD_SIZE_8X8

        return BOARD_SIZE_8X8, ACTION_SIZE_8X8
    raise ValueError(f"Ugyldig board_mode={board_mode!r}. Velg '5x5' eller '8x8'.")


def _build_eval_opponents(names: Tuple[str, ...]) -> List[Agent]:
    registry = {
        "random": lambda: RandomAgent(),
        "material_1ply": lambda: GreedyMaterialAgent(),
        "material_2ply": lambda: MinimaxMaterialAgent(depth=2),
        "material_3ply": lambda: MinimaxMaterialAgent(depth=3),
        "material_4ply": lambda: MinimaxMaterialAgent(depth=4),
    }
    opponents: List[Agent] = []
    for raw_name in names:
        key = raw_name.strip().lower()
        if key not in registry:
            raise ValueError(
                f"Ukjent eval-motstander {raw_name!r}. Gyldige valg: {sorted(registry.keys())}"
            )
        opponents.append(registry[key]())
    return opponents


@dataclass
class TrainConfig:
    """Alle treningsinnstillinger samlet på ett sted (støtter både 5x5 og 8x8)."""

    # Brettmodus og valgfri overføring fra tidligere modell (f.eks. 5x5 -> 8x8)
    board_mode: str = "5x5"
    init_weights_path: Optional[str] = None
    prepare_5x5_transfer: bool = True

    # Selvspill
    games_per_iteration: int = 128
    parallel_games: int = 128
    num_workers: int = 1            # >1 bruker flere CPU-kjerner mot GPU (f.eks. 4–6 på L4)
    num_simulations: int = 128
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.5    # 0.5 på 5x5, 0.3 på 8x8
    dirichlet_epsilon: float = 0.25
    temp_threshold_ply: int = 12    # 12 på 5x5, 24 på 8x8
    max_plies: int = 150            # 150 på 5x5, 200 på 8x8
    max_halfmove_clock: int = 50    # 50 på 5x5, 100 på 8x8

    # KataGo-oppgraderinger (v2)
    use_tree_reuse: bool = False
    full_search_prob: float = 1.0   # 1.0 = fast søk; 0.25 = Playout Cap Randomization
    fast_simulations: int = 48      # Raskt søk på ikke-fulle trekk
    value_weight_early: float = 1.0 # Value-loss vekt i åpningen (f.eks. 0.5 i 8x8 v2)
    value_weight_late: float = 1.0  # Value-loss vekt i sluttspillet (f.eks. 1.5 i 8x8 v2)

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
    eval_max_plies: Optional[int] = None
    eval_opponents: Tuple[str, ...] = ("random", "material_1ply", "material_2ply")

    # Lagring og reproduserbarhet
    checkpoint_dir: str = "checkpoints/5x5_v1"
    snapshot_every: int = 5
    seed: int = 42

    @classmethod
    def for_8x8(
        cls,
        checkpoint_dir: str = "/content/checkpoints/8x8_v1",
        init_weights_path: Optional[str] = "anchors/5x5_v1_anchor_iter5.pt",
        **overrides: Any,
    ) -> "TrainConfig":
        """Anbefalte standardinnstillinger for 8x8-selvspilltrening (fra 5x5-ankeret)."""
        defaults: Dict[str, Any] = {
            "board_mode": "8x8",
            "init_weights_path": init_weights_path,
            "prepare_5x5_transfer": True,
            "games_per_iteration": 192,
            "parallel_games": 192,
            "num_workers": 6,
            "num_simulations": 350,         # Dype Playout-Cap-søk (25 % av trekk -> skarp policy!)
            "fast_simulations": 48,         # Raske søk (75 % av trekk -> høy fart & ferske partier!)
            "full_search_prob": 0.25,
            "use_tree_reuse": True,         # Gjenbruk søketreet mellom trekk (+25–40 % gratis dybde)
            "value_weight_early": 0.5,      # Lavere value-vekt i støyete åpning
            "value_weight_late": 1.5,       # 3x høyere value-vekt i avgjørende sluttspill!
            "c_puct": 1.5,
            "dirichlet_alpha": 0.3,
            "dirichlet_epsilon": 0.25,
            "temp_threshold_ply": 24,
            "max_plies": 200,
            "max_halfmove_clock": 100,
            "replay_buffer_capacity": 150_000,
            "batch_size": 256,
            "train_steps_per_iteration": 400,
            "learning_rate": 5e-4,  # Skånsom LR ved videreutvikling fra forankret modell
            "weight_decay": 1e-4,
            "max_grad_norm": 1.0,
            "use_amp": True,
            "eval_every": 2,
            "eval_games": 10,
            "eval_simulations": 64,
            "eval_max_plies": 160,
            "eval_opponents": ("material_1ply", "material_4ply"),
            "checkpoint_dir": checkpoint_dir,
            "snapshot_every": 4,
            "seed": 42,
        }
        defaults.update(overrides)
        return cls(**defaults)


def load_model_from_checkpoint(
    filepath: str,
    device: Optional[torch.device] = None,
) -> AlphaZeroNet:
    """Laster inn en lagret `AlphaZeroNet` fra enten `latest.pt`, snapshot eller ankerfil."""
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
    """Styrer hele AlphaZero-treningen med støtte for 5x5, 8x8, overføring og gjenopptakelse."""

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
        self.board_size, self.action_size = _board_geometry(config.board_mode)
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
            state_shape=(NUM_INPUT_PLANES, self.board_size, self.board_size),
            action_size=self.action_size,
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
        """Gjenopptar fra `latest.pt` hvis den finnes; ellers starter fra `init_weights_path` eller scratch."""
        board_size, action_size = _board_geometry(config.board_mode)
        expected_shape = (NUM_INPUT_PLANES, board_size, board_size)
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
                if buffer.state_shape != expected_shape or buffer.action_size != action_size:
                    raise ValueError(
                        f"ReplayBuffer i {buffer_path} har form {buffer.state_shape}/{buffer.action_size}, "
                        f"som ikke matcher board_mode={config.board_mode!r} ({expected_shape}/{action_size}). "
                        f"Bruk en egen checkpoint_dir for 8x8!"
                    )
            else:
                buffer = ReplayBuffer(
                    capacity=config.replay_buffer_capacity,
                    state_shape=expected_shape,
                    action_size=action_size,
                )

            iteration = int(payload.get("iteration", 0))
            total_games = int(payload.get("total_games", 0))
            total_train_steps = int(payload.get("total_train_steps", 0))
            history = list(payload.get("history", []))

            print(
                f"[Resume {config.board_mode}] Gjenopptok fra iterasjon {iteration} "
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

        # Ingen eksisterende latest.pt -> start fra forhåndstrent anker hvis oppgitt
        if config.init_weights_path:
            if not os.path.exists(config.init_weights_path):
                raise FileNotFoundError(
                    f"Fant ikke init_weights_path={config.init_weights_path!r}. "
                    f"Kjør Celle 2 (git pull) eller sjekk filstien!"
                )
            payload = torch.load(
                config.init_weights_path, map_location=target_device, weights_only=False
            )
            model_cfg = payload.get("model_config", {})
            model = AlphaZeroNet(**model_cfg).to(target_device)
            model.load_state_dict(payload["model_state_dict"])

            if config.board_mode.strip().lower() == "8x8" and config.prepare_5x5_transfer:
                from sjakkbot.chess8x8 import Chess8x8State

                prepare_5x5_model_for_8x8(
                    model,
                    calibration_states=[Chess8x8State.initial()],
                )
                print(
                    f"[Overføring 5x5 -> 8x8] Lastet forankrede vekter fra {config.init_weights_path} "
                    f"({count_parameters(model):,} param.), nullstilte rokadekanaler og kalibrerte "
                    f"8x8-verdihodet på {target_device}. Lagrer til: {config.checkpoint_dir}"
                )
            else:
                print(
                    f"[Init fra vekter ({config.board_mode})] Lastet {config.init_weights_path} "
                    f"({count_parameters(model):,} param.) på {target_device}. "
                    f"Lagrer til: {config.checkpoint_dir}"
                )
            return cls(model=model, config=config, device=target_device)

        kwargs = model_kwargs if model_kwargs is not None else {}
        torch.manual_seed(config.seed)
        model = AlphaZeroNet(**kwargs).to(target_device)
        print(
            f"[Ny trening ({config.board_mode})] Opprettet AlphaZeroNet "
            f"({count_parameters(model):,} parametere) på {target_device}. "
            f"Lagrer checkpoints til: {config.checkpoint_dir}"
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
            states_np, policies_np, values_np, p_weights_np, v_weights_np = self.buffer.sample_batch(
                self.config.batch_size, rng=self.rng, return_weights=True
            )
            x = torch.from_numpy(states_np).to(self.device, non_blocking=True)
            target_p = torch.from_numpy(policies_np).to(self.device, non_blocking=True)
            target_v = torch.from_numpy(values_np).to(self.device, non_blocking=True)
            pw = torch.from_numpy(p_weights_np).to(self.device, non_blocking=True)
            vw = torch.from_numpy(v_weights_np).to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            if self._use_cuda_amp and self._scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, values = self.model(x)
                    total_loss, value_loss, policy_loss = compute_alphazero_loss(
                        logits, values, target_p, target_v, policy_weights=pw, value_weights=vw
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
                    logits, values, target_p, target_v, policy_weights=pw, value_weights=vw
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
        """Evaluerer gjeldende modell mot valgte målestokk-boter på riktig brettstørrelse."""
        eval_mcts_cfg = MCTSConfig(
            num_simulations=self.config.eval_simulations,
            c_puct=self.config.c_puct,
            use_amp=False,  # Evaluering har små batcher (<=20), der FP32 er raskest
        )
        eval_max_plies = (
            self.config.eval_max_plies
            if self.config.eval_max_plies is not None
            else self.config.max_plies
        )
        init_fn = make_initial_state_fn(
            self.config.board_mode,
            max_plies=eval_max_plies,
            max_halfmove_clock=self.config.max_halfmove_clock,
        )
        opponents = _build_eval_opponents(self.config.eval_opponents)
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
                initial_state_fn=init_fn,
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
        """Lagrer full treningsstatus atomisk (trygt mot avbrudd)."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        latest_path = os.path.join(self.config.checkpoint_dir, "latest.pt")
        buffer_path = os.path.join(self.config.checkpoint_dir, "replay_buffer.npz")
        history_path = os.path.join(self.config.checkpoint_dir, "history.json")

        payload = {
            "iteration": self.iteration,
            "total_games": self.total_games,
            "total_train_steps": self.total_train_steps,
            "source_board_mode": self.config.board_mode,
            "model_config": self.model.get_config(),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_config": asdict(self.config),
            "history": self.history,
        }
        tmp_latest = latest_path + ".tmp"
        torch.save(payload, tmp_latest)
        os.replace(tmp_latest, latest_path)

        # Lagre kompakt replay buffer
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
                "source_board_mode": self.config.board_mode,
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

        # 1. Parallelt selvspill på GPU (1 eller flere CPU-arbeidere + KataGo v2)
        sp_cfg = SelfPlayConfig(
            board_mode=self.config.board_mode,
            num_games=self.config.games_per_iteration,
            parallel_games=self.config.parallel_games,
            num_workers=self.config.num_workers,
            temp_threshold_ply=self.config.temp_threshold_ply,
            max_plies=self.config.max_plies,
            max_halfmove_clock=self.config.max_halfmove_clock,
            use_tree_reuse=self.config.use_tree_reuse,
            full_search_prob=self.config.full_search_prob,
            fast_simulations=self.config.fast_simulations,
            value_weight_early=self.config.value_weight_early,
            value_weight_late=self.config.value_weight_late,
        )
        # På 8x8 lønner FP16 seg allerede fra batch >= 32 (på 5x5 fra >= 64)
        amp_batch_threshold = 32 if self.board_size == 8 else 64
        per_worker_batch = max(1, self.config.parallel_games // max(1, self.config.num_workers))
        mcts_cfg = MCTSConfig(
            num_simulations=self.config.num_simulations,
            c_puct=self.config.c_puct,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_epsilon=self.config.dirichlet_epsilon,
            use_amp=(self.config.use_amp and per_worker_batch >= amp_batch_threshold),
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
            "board_mode": self.config.board_mode,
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
                "full_search_moves": sp_stats.full_search_moves,
                "fast_search_moves": sp_stats.fast_search_moves,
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
            f"[{self.config.board_mode}] Iter {self.iteration:3d} | "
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
