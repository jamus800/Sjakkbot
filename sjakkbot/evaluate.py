"""Evaluering av sjakkboten mot klassiske motstandere og eldre modellversjoner.

For å vite at AlphaZero-modellen faktisk blir sterkere (og ikke bare går i ring),
måler vi fremgangen objektivt på fire nivåer:
1. `RandomAgent`          — spiller tilfeldige lovlige trekk.
2. `GreedyMaterialAgent`  — 1-ply materiell-bot (tar brikker og matt i 1).
3. `MinimaxMaterialAgent` — 2-ply minimax-bot (tar brikker, unngår å miste brikker
                            i 1 trekk, ser matt i 1 og unngår matt i 1!).
4. `play_model_arena`     — kamp mellom ny modell og tidligere generasjon av seg selv.

Alle evalueringspartier spilles med **parvise åpninger** (begge sider spiller både
Hvit og Sort fra eksakt samme 2-trekkers åpning) og batchet MCTS på GPU!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from sjakkbot.game import (
    BISHOP,
    BLACK,
    BOARD_SIZE,
    EMPTY,
    KING,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    WHITE,
    GardnerState,
)
from sjakkbot.mcts import MCTS, MCTSConfig
from sjakkbot.model import AlphaZeroNet

PIECE_VALUES: Dict[int, float] = {
    EMPTY: 0.0,
    PAWN: 1.0,
    KNIGHT: 3.0,
    BISHOP: 3.2,
    ROOK: 5.0,
    QUEEN: 9.0,
    KING: 0.0,
}


def material_score(state: Any, perspective: int) -> float:
    """Klassisk sjakkvurdering for 5x5 og 8x8 (kun brukt av baseline-botene — ALDRI av AlphaZero!)."""
    if hasattr(state, "material_score"):
        return float(state.material_score(perspective))

    if state.is_terminal():
        winner = state.get_winner()
        if winner == 0 or winner is None:
            return 0.0
        return 1000.0 if winner == perspective else -1000.0

    score = 0.0
    for sq, piece in enumerate(state.board):
        if piece == EMPTY:
            continue
        piece_type = abs(piece)
        val = PIECE_VALUES[piece_type]
        # Liten bonus for avanserte bønder (nærmere forvandling)
        if piece_type == PAWN:
            row = sq // BOARD_SIZE
            advance = row if piece > 0 else (BOARD_SIZE - 1 - row)
            val += 0.05 * advance
        if (piece > 0 and perspective == WHITE) or (piece < 0 and perspective == BLACK):
            score += val
        else:
            score -= val
    return score


class Agent(Protocol):
    """Felles grensesnitt for enkle baseline-motstandere."""

    name: str

    def select_action(self, state: GardnerState, rng: np.random.Generator) -> int: ...


class RandomAgent:
    """Spiller et helt tilfeldig lovlig trekk."""

    name = "Random"

    def select_action(self, state: GardnerState, rng: np.random.Generator) -> int:
        legal = state.get_legal_actions()
        return int(legal[int(rng.integers(len(legal)))])


class GreedyMaterialAgent:
    """1-ply materiell-bot: tar alltid matt i 1 eller høyeste umiddelbare materielle gevinst."""

    name = "Materiell-1ply"

    def select_action(self, state: GardnerState, rng: np.random.Generator) -> int:
        legal = state.get_legal_actions()
        best_score = -float("inf")
        best_actions: List[int] = []

        for action in legal:
            next_state = state.step(action)
            score = material_score(next_state, state.turn)
            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        return int(best_actions[int(rng.integers(len(best_actions)))])


class MinimaxMaterialAgent:
    """2-ply alpha-beta materiell-bot: tar frie brikker, beskytter egne og ser matt/trusler i 1."""

    name = "Materiell-2ply"

    def select_action(self, state: GardnerState, rng: np.random.Generator) -> int:
        legal = state.get_legal_actions()
        best_score = -float("inf")
        best_actions: List[int] = []

        for action in legal:
            child = state.step(action)
            if child.is_terminal():
                score = material_score(child, state.turn)
            else:
                worst_reply = float("inf")
                for reply in child.get_legal_actions():
                    grandchild = child.step(reply)
                    val = material_score(grandchild, state.turn)
                    if val < worst_reply:
                        worst_reply = val
                        # Alpha-beta cutoff: hvis motstanderen allerede har et bedre svar
                        # enn vår beste linje så langt, trenger vi ikke sjekke resten
                        if worst_reply < best_score - 1e-9:
                            break
                score = worst_reply

            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        return int(best_actions[int(rng.integers(len(best_actions)))])


@dataclass
class MatchResult:
    """Resultatet av en evalueringsmatch sett fra vår modells ståsted."""

    opponent_name: str
    wins: int
    draws: int
    losses: int
    avg_ply: float
    elapsed_sec: float

    @property
    def total_games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        """Sjakk-score i [0.0, 1.0]: seier = 1.0, remis = 0.5, tap = 0.0."""
        return (self.wins + 0.5 * self.draws) / max(1, self.total_games)

    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.total_games)

    def summary(self) -> str:
        return (
            f"mot {self.opponent_name}: {self.score * 100:5.1f}% score "
            f"(+{self.wins} ={self.draws} -{self.losses}, {self.elapsed_sec:.1f}s)"
        )


def _generate_paired_openings(
    num_games: int,
    opening_plies: int,
    rng: np.random.Generator,
    initial_state_fn: Callable[[], Any] = GardnerState.initial,
) -> List[Tuple[Any, int]]:
    """Lager `num_games` startoppsett (parvise åpninger der modellen spiller både Hvit og Sort)."""
    setups: List[Tuple[Any, int]] = []
    num_pairs = (num_games + 1) // 2

    for _ in range(num_pairs):
        state = initial_state_fn()
        for _ in range(opening_plies):
            if state.is_terminal():
                break
            legal = state.get_legal_actions()
            state = state.step(int(legal[int(rng.integers(len(legal)))]))
        setups.append((state, WHITE))
        if len(setups) < num_games:
            setups.append((state, BLACK))

    return setups


def play_match_vs_agent(
    model: AlphaZeroNet,
    opponent: Agent,
    num_games: int = 20,
    mcts_config: Optional[MCTSConfig] = None,
    opening_plies: int = 2,
    rng: Optional[np.random.Generator] = None,
    initial_state_fn: Callable[[], Any] = GardnerState.initial,
) -> MatchResult:
    """Spiller `num_games` parallelle evalueringspartier mellom vår modell og en baseline-bot."""
    gen = rng if rng is not None else np.random.default_rng(12345)
    cfg = mcts_config if mcts_config is not None else MCTSConfig(num_simulations=64, use_amp=False)
    mcts = MCTS.from_model(model, config=cfg, rng=gen)

    t0 = time.perf_counter()
    setups = _generate_paired_openings(num_games, opening_plies, gen, initial_state_fn=initial_state_fn)
    # Hvert element er [current_state, model_color]
    active: List[List[object]] = [[st, color] for st, color in setups]

    wins = 0
    draws = 0
    losses = 0
    lengths: List[int] = []

    while active:
        # 1. Kjør alle partier der det er VÅR MODELL sin tur i én samlet GPU-batch
        model_turn_items = [
            item for item in active
            if not item[0].is_terminal() and item[0].turn == item[1]  # type: ignore[union-attr]
        ]
        if model_turn_items:
            states = [item[0] for item in model_turn_items]  # type: ignore[misc]
            results = mcts.search_batch(states, add_noise=False)  # type: ignore[arg-type]
            for item, res in zip(model_turn_items, results):
                action = res.select_action(temperature=0.0, rng=gen)
                item[0] = item[0].step(action)  # type: ignore[union-attr]

        # 2. Kjør alle partier der det er MOTSTANDEREN sin tur
        for item in active:
            st: GardnerState = item[0]  # type: ignore[assignment]
            model_color: int = item[1]  # type: ignore[assignment]
            if not st.is_terminal() and st.turn != model_color:
                action = opponent.select_action(st, gen)
                item[0] = st.step(action)

        # 3. Samle resultater for avsluttede partier
        still_active: List[List[object]] = []
        for item in active:
            st = item[0]  # type: ignore[assignment]
            model_color = item[1]  # type: ignore[assignment]
            if st.is_terminal():
                winner = st.get_winner()
                lengths.append(st.ply)
                if winner == 0 or winner is None:
                    draws += 1
                elif winner == model_color:
                    wins += 1
                else:
                    losses += 1
            else:
                still_active.append(item)
        active = still_active

    return MatchResult(
        opponent_name=opponent.name,
        wins=wins,
        draws=draws,
        losses=losses,
        avg_ply=sum(lengths) / max(1, len(lengths)),
        elapsed_sec=time.perf_counter() - t0,
    )


def play_model_arena(
    challenger: AlphaZeroNet,
    baseline: AlphaZeroNet,
    baseline_name: str = "Baseline",
    num_games: int = 20,
    mcts_config: Optional[MCTSConfig] = None,
    opening_plies: int = 2,
    rng: Optional[np.random.Generator] = None,
    initial_state_fn: Callable[[], Any] = GardnerState.initial,
) -> MatchResult:
    """Spiller `num_games` parallelle kamper mellom to `AlphaZeroNet`-versjoner."""
    gen = rng if rng is not None else np.random.default_rng(54321)
    cfg = mcts_config if mcts_config is not None else MCTSConfig(num_simulations=64, use_amp=False)
    mcts_challenger = MCTS.from_model(challenger, config=cfg, rng=gen)
    mcts_baseline = MCTS.from_model(baseline, config=cfg, rng=gen)

    t0 = time.perf_counter()
    setups = _generate_paired_openings(num_games, opening_plies, gen, initial_state_fn=initial_state_fn)
    active: List[List[object]] = [[st, color] for st, color in setups]

    wins = 0
    draws = 0
    losses = 0
    lengths: List[int] = []

    while active:
        # Challenger sine trekk i én GPU-batch
        chall_items = [
            item for item in active
            if not item[0].is_terminal() and item[0].turn == item[1]  # type: ignore[union-attr]
        ]
        if chall_items:
            results = mcts_challenger.search_batch(
                [item[0] for item in chall_items], add_noise=False  # type: ignore[misc]
            )
            for item, res in zip(chall_items, results):
                item[0] = item[0].step(res.select_action(temperature=0.0, rng=gen))  # type: ignore[union-attr]

        # Baseline sine trekk i én GPU-batch
        base_items = [
            item for item in active
            if not item[0].is_terminal() and item[0].turn != item[1]  # type: ignore[union-attr]
        ]
        if base_items:
            results = mcts_baseline.search_batch(
                [item[0] for item in base_items], add_noise=False  # type: ignore[misc]
            )
            for item, res in zip(base_items, results):
                item[0] = item[0].step(res.select_action(temperature=0.0, rng=gen))  # type: ignore[union-attr]

        still_active: List[List[object]] = []
        for item in active:
            st: GardnerState = item[0]  # type: ignore[assignment]
            chall_color: int = item[1]  # type: ignore[assignment]
            if st.is_terminal():
                winner = st.get_winner()
                lengths.append(st.ply)
                if winner == 0 or winner is None:
                    draws += 1
                elif winner == chall_color:
                    wins += 1
                else:
                    losses += 1
            else:
                still_active.append(item)
        active = still_active

    return MatchResult(
        opponent_name=baseline_name,
        wins=wins,
        draws=draws,
        losses=losses,
        avg_ply=sum(lengths) / max(1, len(lengths)),
        elapsed_sec=time.perf_counter() - t0,
    )
