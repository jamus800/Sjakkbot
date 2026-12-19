"""Parallell selvspill-motor (self-play) som genererer treningsdata til AlphaZero.

Hvordan selvspill skaper treningsdata uten menneskelig fasit:
1. Vi spiller mange (f.eks. 128) partier samtidig i parallell med `MCTS.search_batch`,
   slik at Tesla T4 GPU får store, effektive batcher hvert eneste trekk.
2. Underveis i hvert parti lagrer vi `(stilling, MCTS-besøksfordeling π, hvem sin tur)`.
   - I åpningen (`ply < temp_threshold_ply`) velger vi trekk med temperatur `1.0`
     pluss Dirichlet-støy i roten for å utforske mange ulike åpninger.
   - Senere i partiet bruker vi temperatur `0.0` (alltid sterkeste trekk) slik at
     boten konverterer fordeler til ekte sjakkmatt!
3. Så snart et parti er ferdig, fyller vi inn det faktiske utfallet `z` på hvert
   trekk sett fra spilleren som var i trekket akkurat da:
   - `z = +1.0` hvis spilleren i trekket endte opp med å vinne partiet
   - `z = -1.0` hvis spilleren i trekket endte opp med å tape partiet
   - `z =  0.0` ved remis
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from sjakkbot.encoding import encode_state
from sjakkbot.game import BLACK, WHITE, GardnerState
from sjakkbot.mcts import MCTS, MCTSConfig
from sjakkbot.model import AlphaZeroNet
from sjakkbot.replay_buffer import TrainingSample


@dataclass
class SelfPlayConfig:
    """Innstillinger for generering av selvspill-partier."""

    num_games: int = 128
    parallel_games: int = 128
    temp_threshold_ply: int = 12   # 6 hele trekk med variasjon, deretter grådig spill
    temperature: float = 1.0
    max_plies: int = 150
    max_halfmove_clock: int = 50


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

    @property
    def checkmate_rate(self) -> float:
        return self.reasons.get("checkmate", 0) / max(1, self.num_games)


@dataclass
class _ActiveGame:
    state: GardnerState
    history: List[Tuple[np.ndarray, np.ndarray, int]] = field(default_factory=list)


def play_selfplay_games_with_mcts(
    mcts: MCTS,
    config: Optional[SelfPlayConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Spiller `config.num_games` partier parallelt med en ferdig konfigurert `MCTS`."""
    cfg = config if config is not None else SelfPlayConfig()
    gen = rng if rng is not None else np.random.default_rng()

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
        )
        return [], empty_stats

    t0 = time.perf_counter()

    # Start en aktiv pool av parallelle partier; etterfyll straks et parti avsluttes
    initial_slots = min(cfg.num_games, max(1, cfg.parallel_games))
    active_games: List[_ActiveGame] = [
        _ActiveGame(
            state=GardnerState.initial(
                max_plies=cfg.max_plies,
                max_halfmove_clock=cfg.max_halfmove_clock,
            )
        )
        for _ in range(initial_slots)
    ]
    games_started = len(active_games)

    samples: List[TrainingSample] = []
    white_wins = 0
    black_wins = 0
    draws = 0
    lengths: List[int] = []
    reasons: Counter[str] = Counter()
    total_moves = 0

    while active_games:
        states = [g.state for g in active_games]
        results = mcts.search_batch(states, add_noise=True)

        next_active: List[_ActiveGame] = []
        for game, res in zip(active_games, results):
            # 1. Lagre treningsdata før trekket utføres (policy π er alltid rå besøksfordeling)
            game.history.append((encode_state(game.state), res.visit_probs, game.state.turn))

            # 2. Velg trekk med høy temperatur i åpningen, deretter beste trekk (temp=0)
            temp = cfg.temperature if game.state.ply < cfg.temp_threshold_ply else 0.0
            action = res.select_action(temperature=temp, rng=gen)
            game.state = game.state.step(action)
            total_moves += 1

            # 3. Hvis partiet er ferdig: fyll inn faktisk utfall z for alle trekk i partiet
            if game.state.is_terminal():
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

                for state_tensor, visit_probs, turn in game.history:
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
                        )
                    )

                # Hold GPU-batchen full ved å starte et nytt parti i den ledige plassen
                if games_started < cfg.num_games:
                    next_active.append(
                        _ActiveGame(
                            state=GardnerState.initial(
                                max_plies=cfg.max_plies,
                                max_halfmove_clock=cfg.max_halfmove_clock,
                            )
                        )
                    )
                    games_started += 1
            else:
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
    )
    return samples, stats


def play_selfplay_games(
    model: AlphaZeroNet,
    mcts_config: Optional[MCTSConfig] = None,
    selfplay_config: Optional[SelfPlayConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Spiller en hel runde parallelle selvspill-partier direkte med en `AlphaZeroNet`."""
    gen = rng if rng is not None else np.random.default_rng()
    mcts = MCTS.from_model(model, config=mcts_config, rng=gen)
    return play_selfplay_games_with_mcts(mcts=mcts, config=selfplay_config, rng=gen)
