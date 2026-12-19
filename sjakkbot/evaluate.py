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


_PT_VALUES_8X8: Tuple[float, ...] = (0.0, 1.0, 3.0, 3.2, 5.0, 9.0, 0.0)


class _SearchTimeout(Exception):
    """Avbryter iterativ utdyping ryddig hvis tidsgrensen nås på en svært kompleks stilling."""


def _fast_material_8x8(board: Any) -> float:
    """Lynrask bitboard-basert materiellscore sett fra spilleren i trekket (`board.turn`)."""
    import chess

    w = board.occupied_co[chess.WHITE]
    b = board.occupied_co[chess.BLACK]
    diff = (
        ((board.pawns & w).bit_count() - (board.pawns & b).bit_count()) * 1.0
        + ((board.knights & w).bit_count() - (board.knights & b).bit_count()) * 3.0
        + ((board.bishops & w).bit_count() - (board.bishops & b).bit_count()) * 3.2
        + ((board.rooks & w).bit_count() - (board.rooks & b).bit_count()) * 5.0
        + ((board.queens & w).bit_count() - (board.queens & b).bit_count()) * 9.0
    )
    return diff if board.turn == chess.WHITE else -diff


def _order_moves_8x8(board: Any, moves: List[Any], pv_move: Optional[Any] = None) -> List[Any]:
    """Sorterer trekk etter MVV-LVA (beste slag/forvandlinger først) for kraftig alpha-beta-kutting."""
    opp_occ = board.occupied_co[not board.turn]

    def _key(m: Any) -> float:
        if pv_move is not None and m == pv_move:
            return 1000.0
        score = 0.0
        if opp_occ & (1 << m.to_square):
            victim = board.piece_type_at(m.to_square)
            attacker = board.piece_type_at(m.from_square)
            v_val = _PT_VALUES_8X8[victim] if victim is not None else 1.0
            a_val = _PT_VALUES_8X8[attacker] if attacker is not None else 1.0
            score += 100.0 + 10.0 * v_val - a_val
        elif board.is_en_passant(m):
            score += 109.0
        if m.promotion is not None:
            score += 80.0 + _PT_VALUES_8X8[m.promotion]
        return score

    moves.sort(key=_key, reverse=True)
    return moves


def _negamax_8x8(
    board: Any,
    depth: int,
    alpha: float,
    beta: float,
    ply: int,
    deadline: Optional[float],
    nodes: List[int],
) -> float:
    """Rask in-place Negamax Alpha-Beta for 8x8 `chess.Board` med eksakt depth-1 materiell-snarvei."""
    nodes[0] += 1
    if deadline is not None and (nodes[0] & 1023) == 0 and time.perf_counter() >= deadline:
        raise _SearchTimeout()

    if ply > 0 and (board.halfmove_clock >= 100 or board.is_insufficient_material()):
        return 0.0

    moves = list(board.generate_legal_moves())
    if not moves:
        return (-1000.0 + ply) if board.is_check() else 0.0

    if depth <= 1:
        stand_pat = _fast_material_8x8(board)
        if stand_pat >= beta:
            return stand_pat
        best = stand_pat
        opp_occ = board.occupied_co[not board.turn]

        # Pass 1: Slag og forvandlinger uten push/pop
        for m in moves:
            gain = 0.0
            if opp_occ & (1 << m.to_square):
                pt = board.piece_type_at(m.to_square)
                if pt is not None:
                    gain += _PT_VALUES_8X8[pt]
            elif board.is_en_passant(m):
                gain += 1.0
            if m.promotion is not None:
                gain += _PT_VALUES_8X8[m.promotion] - 1.0
            if gain > 0.0:
                val = stand_pat + gain
                if val > best:
                    best = val
                    if best >= beta:
                        return best

        # Pass 2: Sjakkmatt i 1 (kun hvis ingen beta-cutoff allerede skjedde)
        for m in moves:
            if board.gives_check(m):
                board.push(m)
                is_mate = not any(board.generate_legal_moves())
                board.pop()
                if is_mate:
                    return 1000.0 - (ply + 1)
        return best

    _order_moves_8x8(board, moves)
    best = -float("inf")
    for m in moves:
        board.push(m)
        val = -_negamax_8x8(board, depth - 1, -beta, -alpha, ply + 1, deadline, nodes)
        board.pop()
        if val > best:
            best = val
            if val > alpha:
                alpha = val
                if alpha >= beta:
                    break
    return best


def _negamax_generic(
    state: Any,
    depth: int,
    alpha: float,
    beta: float,
) -> float:
    """Generell Negamax Alpha-Beta for 5x5 GardnerState (støtter vilkårlig dybde)."""
    if state.is_terminal() or depth <= 0:
        return material_score(state, state.turn)

    best = -float("inf")
    for action in state.get_legal_actions():
        child = state.step(action)
        val = -_negamax_generic(child, depth - 1, -beta, -alpha)
        if val > best:
            best = val
            if val > alpha:
                alpha = val
                if alpha >= beta:
                    break
    return best


class MinimaxMaterialAgent:
    """Alpha-beta materiell-bot med valgfri søkedybde (f.eks. 2-ply eller 4-ply på 8x8)."""

    def __init__(self, depth: int = 2, time_limit_sec: Optional[float] = None) -> None:
        if depth < 1:
            raise ValueError(f"depth må være >= 1, fikk {depth}")
        self.depth = int(depth)
        self.name = f"Materiell-{self.depth}ply"
        # Sikkerhetsgrense per trekk ved dyp 8x8-evaluering så ingen sjelden stilling henger
        self.time_limit_sec = (
            time_limit_sec if time_limit_sec is not None else (0.75 if self.depth >= 4 else None)
        )

    def _select_action_8x8(self, state: Any, rng: np.random.Generator) -> int:
        board = state.board.copy(stack=False)
        root_moves = list(board.generate_legal_moves())
        if len(root_moves) == 1:
            return state.uci_to_action(root_moves[0].uci())

        deadline = (
            time.perf_counter() + self.time_limit_sec
            if self.time_limit_sec is not None
            else None
        )
        nodes = [0]
        pv_move: Optional[Any] = None
        best_moves_completed: List[Any] = [root_moves[0]]

        # Iterativ utdyping (1 .. depth): gir sterk PV-trekksortering og trygg tidsgrense
        for cur_depth in range(1, self.depth + 1):
            try:
                ordered = _order_moves_8x8(board, list(root_moves), pv_move=pv_move)
                best_score = -float("inf")
                cur_best: List[Any] = []

                for m in ordered:
                    board.push(m)
                    if cur_depth == 1:
                        if not any(board.generate_legal_moves()):
                            score = 1000.0 if board.is_check() else 0.0
                        else:
                            score = -_fast_material_8x8(board)
                    else:
                        # Beholder bittelitt slakk (-1e-4) så nøyaktig like gode trekk ikke kuttes
                        alpha_bound = best_score - 1e-4 if best_score > -1e9 else -float("inf")
                        score = -_negamax_8x8(
                            board,
                            cur_depth - 1,
                            -float("inf"),
                            -alpha_bound,
                            1,
                            deadline if cur_depth > 2 else None,
                            nodes,
                        )
                    board.pop()

                    if score > best_score + 1e-6:
                        best_score = score
                        cur_best = [m]
                    elif abs(score - best_score) <= 1e-6:
                        cur_best.append(m)

                best_moves_completed = cur_best
                pv_move = cur_best[0]
                if best_score >= 900.0:
                    break  # Fant tvungen sjakkmatt!
            except _SearchTimeout:
                # Rydd opp board hvis timeout skjedde dypt nede i treet
                while board.move_stack:
                    board.pop()
                break

        chosen = best_moves_completed[int(rng.integers(len(best_moves_completed)))]
        return state.uci_to_action(chosen.uci())

    def select_action(self, state: Any, rng: np.random.Generator) -> int:
        if hasattr(state, "board") and hasattr(state.board, "generate_legal_moves"):
            return self._select_action_8x8(state, rng)

        legal = state.get_legal_actions()
        best_score = -float("inf")
        best_actions: List[int] = []

        for action in legal:
            child = state.step(action)
            if child.is_terminal():
                score = material_score(child, state.turn)
            else:
                alpha_bound = best_score - 1e-6 if best_score > -1e9 else -float("inf")
                score = -_negamax_generic(child, self.depth - 1, -float("inf"), -alpha_bound)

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
