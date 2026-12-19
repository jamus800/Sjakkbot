"""Parallell selvspill-motor (self-play) for både 5x5 og full 8x8-sjakk (1 eller flere CPU-kjerner).

Inkluderer moderne AlphaZero/KataGo-optimaliseringer (alle 100 % rent selvspill):
1. **Batched GPU-selvspill + fler-kjerne (`num_workers > 1`):** Flere CPU-arbeidere
   mater samme GPU med store FP16-batcher (~9 000 sim/s på L4).
2. **Playout Cap Randomization (`full_search_prob < 1.0`):**
   - Med sannsynlighet `full_search_prob` (f.eks. 25 %) kjøres et **dypt søk**
     (f.eks. 350 sims + Dirichlet-støy), og stillingen trener **både Policy og Value** (`policy_weight = 1.0`).
   - Ellers kjøres et **raskt søk** (f.eks. 48 sims uten støy), og stillingen trener
     **kun Value** (`policy_weight = 0.0`). Gir ~3,5× sterkere policy-lærer til samme tid!
3. **MCTS Tree Reuse (`use_tree_reuse=True`):**
   - Beholder under-treet til det valgte trekket til neste tur, så allerede utførte
     simuleringer ikke kastes (25–40 % gratis ekstra søkedybde!).
4. **Tidsvektet Value-loss (`value_weight_early` → `value_weight_late`):**
   - Gir f.eks. vekt `0.5` i åpningen og `1.5` mot slutten av partiet – beholder
     kalibrering i åpningen mens verdihodet fokuserer 3× sterkere på avgjørende,
     mindre støyete sluttspillsstillinger!
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from sjakkbot.encoding import encode_state
from sjakkbot.game import BLACK, WHITE, GardnerState
from sjakkbot.mcts import MCTS, MCTSConfig, MCTSNode
from sjakkbot.model import AlphaZeroNet
from sjakkbot.replay_buffer import TrainingSample


@dataclass
class SelfPlayConfig:
    """Innstillinger for generering av selvspill-partier (5x5 og 8x8)."""

    board_mode: str = "5x5"        # "5x5" eller "8x8"
    num_games: int = 128
    parallel_games: int = 128
    num_workers: int = 1           # >1 bruker flere CPU-kjerner parallelt mot GPU (supert på L4!)
    temp_threshold_ply: int = 12   # 5x5: ~12 (6 trekk), 8x8: ~24 (12 trekk)
    temperature: float = 1.0
    max_plies: int = 150           # 5x5: 150, 8x8: 200
    max_halfmove_clock: int = 50   # 5x5: 50, 8x8: 100

    # KataGo-oppgraderinger (v2)
    use_tree_reuse: bool = False
    full_search_prob: float = 1.0  # 1.0 = klassisk fast søk; 0.25 = Playout Cap Randomization
    fast_simulations: int = 48     # Simuleringer på raske trekk når full_search_prob < 1.0
    value_weight_early: float = 1.0  # Vekt ved trekk 0 (f.eks. 0.5 i 8x8 v2)
    value_weight_late: float = 1.0   # Vekt ved siste trekk (f.eks. 1.5 i 8x8 v2)


@dataclass
class SelfPlayStats:
    """Oppsummering av én runde med selvspill."""

    num_games: int
    num_samples: int
    white_wins: int
    black_wins: int
    draws: int
    avg_ply: float
    min_ply: int
    max_ply: int
    reasons: Dict[str, int]
    elapsed_sec: float
    moves_per_sec: float
    full_search_moves: int = 0
    fast_search_moves: int = 0

    @property
    def checkmate_rate(self) -> float:
        return self.reasons.get("checkmate", 0) / max(1, self.num_games)


@dataclass
class _ActiveGame:
    state: Any
    mcts_root: Optional[MCTSNode] = None
    history: List[Tuple[np.ndarray, np.ndarray, int, float]] = field(default_factory=list)


def make_initial_state_fn(
    board_mode: str,
    max_plies: int,
    max_halfmove_clock: int,
) -> Callable[[], Any]:
    """Lager en startstillings-fabrikk for enten '5x5' eller '8x8'."""
    mode = board_mode.strip().lower()
    if mode == "5x5":
        return lambda: GardnerState.initial(
            max_plies=max_plies,
            max_halfmove_clock=max_halfmove_clock,
        )
    if mode == "8x8":
        from sjakkbot.chess8x8 import Chess8x8State

        return lambda: Chess8x8State.initial(
            max_plies=max_plies,
            max_halfmove_clock=max_halfmove_clock,
        )
    raise ValueError(f"Ugyldig board_mode={board_mode!r}. Velg '5x5' eller '8x8'.")


def play_selfplay_games_with_mcts(
    mcts: MCTS,
    config: Optional[SelfPlayConfig] = None,
    rng: Optional[np.random.Generator] = None,
    initial_state_fn: Optional[Callable[[], Any]] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Spiller `config.num_games` partier parallelt med en ferdig konfigurert `MCTS`."""
    cfg = config if config is not None else SelfPlayConfig()
    gen = rng if rng is not None else np.random.default_rng()
    state_factory = (
        initial_state_fn
        if initial_state_fn is not None
        else make_initial_state_fn(cfg.board_mode, cfg.max_plies, cfg.max_halfmove_clock)
    )

    if cfg.num_games <= 0:
        empty_stats = SelfPlayStats(
            num_games=0,
            num_samples=0,
            white_wins=0,
            black_wins=0,
            draws=0,
            avg_ply=0.0,
            min_ply=0,
            max_ply=0,
            reasons={},
            elapsed_sec=0.0,
            moves_per_sec=0.0,
            full_search_moves=0,
            fast_search_moves=0,
        )
        return [], empty_stats

    t0 = time.perf_counter()

    # Start en aktiv pool av parallelle partier; etterfyll straks et parti avsluttes
    initial_slots = min(cfg.num_games, max(1, cfg.parallel_games))
    active_games: List[_ActiveGame] = [_ActiveGame(state=state_factory()) for _ in range(initial_slots)]
    games_started = len(active_games)

    samples: List[TrainingSample] = []
    white_wins = 0
    black_wins = 0
    draws = 0
    lengths: List[int] = []
    reasons: Counter[str] = Counter()
    total_moves = 0
    full_search_moves = 0
    fast_search_moves = 0

    while active_games:
        states = [g.state for g in active_games]

        # Playout Cap Randomization per batch-steg (beholder 100 % fulle GPU-batcher!)
        if cfg.full_search_prob >= 1.0:
            is_full_search = True
            step_sims = mcts.config.num_simulations
        else:
            is_full_search = bool(gen.random() < cfg.full_search_prob)
            step_sims = mcts.config.num_simulations if is_full_search else cfg.fast_simulations

        reuse_roots = [g.mcts_root for g in active_games] if cfg.use_tree_reuse else None
        results = mcts.search_batch(
            states,
            add_noise=is_full_search,  # Kun Dirichlet-støy på dype søk (KataGo-praksis)
            num_simulations=step_sims,
            reuse_roots=reuse_roots,
        )
        policy_w = 1.0 if is_full_search else 0.0

        next_active: List[_ActiveGame] = []
        for game, res in zip(active_games, results):
            # 1. Lagre treningsdata før trekket utføres
            game.history.append((encode_state(game.state), res.visit_probs, game.state.turn, policy_w))

            # 2. Velg trekk med høy temperatur i åpningen, deretter beste trekk (temp=0)
            temp = cfg.temperature if game.state.ply < cfg.temp_threshold_ply else 0.0
            action = res.select_action(temperature=temp, rng=gen)
            game.state = game.state.step(action)
            total_moves += 1
            if is_full_search:
                full_search_moves += 1
            else:
                fast_search_moves += 1

            # 3. Hvis partiet er ferdig: fyll inn utfall z + sluttspillvekt for alle trekk
            if game.state.is_terminal():
                game.mcts_root = None
                winner = game.state.get_winner()
                assert winner is not None
                reason = game.state.get_termination_reason()
                reasons[reason] += 1
                lengths.append(game.state.ply)

                if winner == WHITE:
                    white_wins += 1
                elif winner == BLACK:
                    black_wins += 1
                else:
                    draws += 1

                game_len = len(game.history)
                denom = max(1, game_len - 1)
                for move_idx, (state_tensor, visit_probs, turn, p_weight) in enumerate(game.history):
                    progress = (move_idx / denom) if game_len > 1 else 1.0
                    v_weight = (
                        cfg.value_weight_early
                        + (cfg.value_weight_late - cfg.value_weight_early) * progress
                    )
                    if winner == 0:
                        z = 0.0
                    elif winner == turn:
                        z = 1.0
                    else:
                        z = -1.0
                    samples.append(
                        TrainingSample(
                            state_tensor=state_tensor,
                            policy=visit_probs,
                            value=z,
                            policy_weight=p_weight,
                            value_weight=float(v_weight),
                        )
                    )

                # Hold GPU-batchen full ved å starte et nytt parti i den ledige plassen
                if games_started < cfg.num_games:
                    next_active.append(_ActiveGame(state=state_factory()))
                    games_started += 1
            else:
                # MCTS Tree Reuse: ta vare på under-treet til det valgte trekket!
                if cfg.use_tree_reuse and res.root_node is not None:
                    child = res.root_node.children.get(action)
                    if child is not None:
                        child.parent = None
                        child.parent_action = None
                        child.state = game.state
                    game.mcts_root = child
                else:
                    game.mcts_root = None
                next_active.append(game)

        active_games = next_active

    elapsed = time.perf_counter() - t0
    stats = SelfPlayStats(
        num_games=cfg.num_games,
        num_samples=len(samples),
        white_wins=white_wins,
        black_wins=black_wins,
        draws=draws,
        avg_ply=sum(lengths) / max(1, len(lengths)),
        min_ply=min(lengths) if lengths else 0,
        max_ply=max(lengths) if lengths else 0,
        reasons=dict(reasons),
        elapsed_sec=elapsed,
        moves_per_sec=total_moves / max(elapsed, 1e-6),
        full_search_moves=full_search_moves,
        fast_search_moves=fast_search_moves,
    )
    return samples, stats


def _pack_samples_sparse(samples: List[TrainingSample]) -> Dict[str, Any]:
    """Pakker treningseksempler kompakt (float16 + sparsom policy + vekter) for rask IPC."""
    n = len(samples)
    if n == 0:
        return {"empty": True}

    action_size = int(samples[0].policy.shape[0])
    states = np.stack([s.state_tensor.astype(np.float16, copy=False) for s in samples], axis=0)
    values = np.array([s.value for s in samples], dtype=np.float32)
    policy_weights = np.array([s.policy_weight for s in samples], dtype=np.float32)
    value_weights = np.array([s.value_weight for s in samples], dtype=np.float32)

    offsets = np.zeros(n + 1, dtype=np.int64)
    idx_chunks: List[np.ndarray] = []
    prob_chunks: List[np.ndarray] = []
    cursor = 0
    for i, s in enumerate(samples):
        nz = np.flatnonzero(s.policy > 0.0).astype(np.int32)
        if len(nz) > 0:
            idx_chunks.append(nz)
            prob_chunks.append(s.policy[nz].astype(np.float32, copy=False))
            cursor += len(nz)
        offsets[i + 1] = cursor

    return {
        "empty": False,
        "action_size": action_size,
        "states": states,
        "values": values,
        "policy_weights": policy_weights,
        "value_weights": value_weights,
        "flat_indices": np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32),
        "flat_probs": np.concatenate(prob_chunks) if prob_chunks else np.zeros(0, dtype=np.float32),
        "offsets": offsets,
    }


def _unpack_samples_sparse(packed: Dict[str, Any]) -> List[TrainingSample]:
    """Pakker ut kompakte IPC-eksempler tilbake til vanlige `TrainingSample`-objekter."""
    if packed.get("empty", True):
        return []

    states = packed["states"]
    values = packed["values"]
    policy_weights = packed["policy_weights"]
    value_weights = packed["value_weights"]
    flat_indices = packed["flat_indices"]
    flat_probs = packed["flat_probs"]
    offsets = packed["offsets"]
    action_size = int(packed["action_size"])

    out: List[TrainingSample] = []
    for i in range(len(values)):
        pol = np.zeros(action_size, dtype=np.float32)
        s0 = int(offsets[i])
        s1 = int(offsets[i + 1])
        if s1 > s0:
            pol[flat_indices[s0:s1]] = flat_probs[s0:s1]
        out.append(
            TrainingSample(
                state_tensor=states[i].astype(np.float32),
                policy=pol,
                value=float(values[i]),
                policy_weight=float(policy_weights[i]),
                value_weight=float(value_weights[i]),
            )
        )
    return out


def _selfplay_worker(args: Dict[str, Any]) -> Tuple[Dict[str, Any], SelfPlayStats]:
    """Toppnivå arbeiderfunksjon for `spawn`-multiprocessing (1 CPU-kjerne + delt GPU)."""
    torch.set_num_threads(1)

    device = torch.device(args["device_str"])
    model = AlphaZeroNet(**args["model_config"]).to(device)
    state_dict = {k: torch.from_numpy(v) for k, v in args["state_dict_np"].items()}
    model.load_state_dict(state_dict)
    model.eval()

    worker_rng = np.random.default_rng(int(args["seed"]))
    mcts = MCTS.from_model(model, config=args["mcts_config"], rng=worker_rng)
    samples, stats = play_selfplay_games_with_mcts(
        mcts=mcts,
        config=args["selfplay_config"],
        rng=worker_rng,
    )
    return _pack_samples_sparse(samples), stats


def _play_selfplay_multiprocess(
    model: AlphaZeroNet,
    mcts_config: MCTSConfig,
    selfplay_config: SelfPlayConfig,
    rng: np.random.Generator,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Kjører selvspill fordelt på flere `spawn`-prosesser som deler samme GPU."""
    t0 = time.perf_counter()
    num_workers = min(selfplay_config.num_workers, selfplay_config.num_games)

    state_dict_np = {
        k: v.detach().cpu().numpy() for k, v in model.state_dict().items()
    }
    model_config = model.get_config()
    device_str = str(next(model.parameters()).device)

    base_games, remainder = divmod(selfplay_config.num_games, num_workers)
    per_worker_parallel = max(1, (selfplay_config.parallel_games + num_workers - 1) // num_workers)
    worker_seeds = rng.integers(0, 2**31 - 1, size=num_workers)

    tasks: List[Dict[str, Any]] = []
    for w_idx in range(num_workers):
        w_games = base_games + (1 if w_idx < remainder else 0)
        w_sp_cfg = SelfPlayConfig(
            board_mode=selfplay_config.board_mode,
            num_games=w_games,
            parallel_games=min(w_games, per_worker_parallel),
            num_workers=1,
            temp_threshold_ply=selfplay_config.temp_threshold_ply,
            temperature=selfplay_config.temperature,
            max_plies=selfplay_config.max_plies,
            max_halfmove_clock=selfplay_config.max_halfmove_clock,
            use_tree_reuse=selfplay_config.use_tree_reuse,
            full_search_prob=selfplay_config.full_search_prob,
            fast_simulations=selfplay_config.fast_simulations,
            value_weight_early=selfplay_config.value_weight_early,
            value_weight_late=selfplay_config.value_weight_late,
        )
        tasks.append(
            {
                "device_str": device_str,
                "model_config": model_config,
                "state_dict_np": state_dict_np,
                "mcts_config": mcts_config,
                "selfplay_config": w_sp_cfg,
                "seed": int(worker_seeds[w_idx]),
            }
        )

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=num_workers) as pool:
        worker_outputs = pool.map(_selfplay_worker, tasks)

    all_samples: List[TrainingSample] = []
    total_games = 0
    white_wins = 0
    black_wins = 0
    draws = 0
    total_plies = 0.0
    min_ply: Optional[int] = None
    max_ply = 0
    merged_reasons: Counter[str] = Counter()
    full_moves = 0
    fast_moves = 0

    for packed, st in worker_outputs:
        all_samples.extend(_unpack_samples_sparse(packed))
        total_games += st.num_games
        white_wins += st.white_wins
        black_wins += st.black_wins
        draws += st.draws
        total_plies += st.avg_ply * st.num_games
        full_moves += st.full_search_moves
        fast_moves += st.fast_search_moves
        if st.num_games > 0:
            min_ply = st.min_ply if min_ply is None else min(min_ply, st.min_ply)
            max_ply = max(max_ply, st.max_ply)
        merged_reasons.update(st.reasons)

    elapsed = time.perf_counter() - t0
    agg_stats = SelfPlayStats(
        num_games=total_games,
        num_samples=len(all_samples),
        white_wins=white_wins,
        black_wins=black_wins,
        draws=draws,
        avg_ply=total_plies / max(1, total_games),
        min_ply=min_ply if min_ply is not None else 0,
        max_ply=max_ply,
        reasons=dict(merged_reasons),
        elapsed_sec=elapsed,
        moves_per_sec=len(all_samples) / max(elapsed, 1e-6),
        full_search_moves=full_moves,
        fast_search_moves=fast_moves,
    )
    return all_samples, agg_stats


def play_selfplay_games(
    model: AlphaZeroNet,
    mcts_config: Optional[MCTSConfig] = None,
    selfplay_config: Optional[SelfPlayConfig] = None,
    rng: Optional[np.random.Generator] = None,
    initial_state_fn: Optional[Callable[[], Any]] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Spiller en hel runde parallelle selvspill-partier direkte med en `AlphaZeroNet`."""
    gen = rng if rng is not None else np.random.default_rng()
    sp_cfg = selfplay_config if selfplay_config is not None else SelfPlayConfig()
    m_cfg = mcts_config if mcts_config is not None else MCTSConfig()

    if sp_cfg.num_workers > 1 and initial_state_fn is None and sp_cfg.num_games > 1:
        return _play_selfplay_multiprocess(
            model=model,
            mcts_config=m_cfg,
            selfplay_config=sp_cfg,
            rng=gen,
        )

    mcts = MCTS.from_model(model, config=m_cfg, rng=gen)
    return play_selfplay_games_with_mcts(
        mcts=mcts,
        config=sp_cfg,
        rng=gen,
        initial_state_fn=initial_state_fn,
    )
