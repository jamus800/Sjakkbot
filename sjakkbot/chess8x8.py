"""Full 8x8-sjakk (via `python-chess`) med 100 % felles 20-kanals & 73-plans format.

Hver eneste kanal og trekk-retning matcher nøyaktig 5x5-motoren (`sjakkbot/game.py`
og `sjakkbot/encoding.py`), slik at det 2,56M-nettverket du trente på 5x5 kan
spille og videreutvikles direkte på full 8x8-sjakk uten å kaste én eneste vekt!

- Input-tensor: `(20, 8, 8)` (kanal 0..14 er identisk med 5x5; kanal 15..19
  aktiverer rokaderettigheter og en passant-rute).
- Action space: `73 * 64 = 4672` (eksakt samme 73 trekk-plan per startrute).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np

from sjakkbot.encoding import NUM_INPUT_PLANES
from sjakkbot.game import (
    BLACK,
    KNIGHT_OFFSET_TO_INDEX,
    KNIGHT_OFFSETS,
    NUM_ACTION_PLANES,
    QUEEN_DIR_TO_INDEX,
    QUEEN_DIRS,
    WHITE,
)

BOARD_SIZE_8X8 = 8
NUM_SQUARES_8X8 = BOARD_SIZE_8X8 * BOARD_SIZE_8X8  # 64
ACTION_SIZE_8X8 = NUM_ACTION_PLANES * NUM_SQUARES_8X8  # 73 * 64 = 4672

_UNDERPROMO_TO_INDEX: Dict[int, int] = {
    chess.KNIGHT: 0,
    chess.BISHOP: 1,
    chess.ROOK: 2,
}
_INDEX_TO_UNDERPROMO: Tuple[int, ...] = (chess.KNIGHT, chess.BISHOP, chess.ROOK)

_PIECE_VALUES_8X8: Dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.2,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

PositionKey = Tuple[int, int, int, int, int, int, int, int, bool, int, Optional[int]]


def _position_key(board: chess.Board) -> PositionKey:
    """Rask, entydig stillingsnøkkel for repetisjonstelling (uten å lagre full trekkstack)."""
    ep_sq = board.ep_square if board.has_legal_en_passant() else None
    return (
        board.occupied_co[chess.WHITE],
        board.occupied_co[chess.BLACK],
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.turn,
        board.castling_rights,
        ep_sq,
    )


def encode_chess_move(move: chess.Move, turn: bool) -> int:
    """Koder et `chess.Move` til en kanonisk AlphaZero 73-plans action (0..4671)."""
    from_sq = move.from_square
    to_sq = move.to_square
    if turn == chess.BLACK:
        from_sq = chess.square_mirror(from_sq)
        to_sq = chess.square_mirror(to_sq)

    from_row, from_col = divmod(from_sq, BOARD_SIZE_8X8)
    to_row, to_col = divmod(to_sq, BOARD_SIZE_8X8)
    dr = to_row - from_row
    dc = to_col - from_col

    if move.promotion in _UNDERPROMO_TO_INDEX:
        if dr != 1 or dc not in (-1, 0, 1):
            raise ValueError(f"Ugyldig underforvandling: {move.uci()}")
        plane = 64 + (dc + 1) * 3 + _UNDERPROMO_TO_INDEX[move.promotion]
    elif (dr, dc) in KNIGHT_OFFSET_TO_INDEX:
        plane = 56 + KNIGHT_OFFSET_TO_INDEX[(dr, dc)]
    elif (dr != 0 or dc != 0) and (dr == 0 or dc == 0 or abs(dr) == abs(dc)):
        dist = max(abs(dr), abs(dc))
        step_dir = (
            0 if dr == 0 else (1 if dr > 0 else -1),
            0 if dc == 0 else (1 if dc > 0 else -1),
        )
        plane = QUEEN_DIR_TO_INDEX[step_dir] * 7 + (dist - 1)
    else:
        raise ValueError(f"Trekket {move.uci()} passer ikke i 73-plans koding.")

    return plane * NUM_SQUARES_8X8 + from_sq


def decode_chess_action(action: int, board: chess.Board) -> chess.Move:
    """Dekoder en kanonisk AlphaZero-action (0..4671) tilbake til et `chess.Move`."""
    if not (0 <= action < ACTION_SIZE_8X8):
        raise ValueError(f"Action utenfor gyldig område (0..{ACTION_SIZE_8X8 - 1}): {action}")

    plane, c_from = divmod(action, NUM_SQUARES_8X8)
    from_row, from_col = divmod(c_from, BOARD_SIZE_8X8)
    promotion: Optional[int] = None

    if plane < 56:
        dir_idx, dist_minus_1 = divmod(plane, 7)
        sr, sc = QUEEN_DIRS[dir_idx]
        dist = dist_minus_1 + 1
        to_row = from_row + sr * dist
        to_col = from_col + sc * dist
    elif plane < 64:
        dr, dc = KNIGHT_OFFSETS[plane - 56]
        to_row = from_row + dr
        to_col = from_col + dc
    else:
        dir_offset, promo_idx = divmod(plane - 64, 3)
        to_row = from_row + 1
        to_col = from_col + (dir_offset - 1)
        promotion = _INDEX_TO_UNDERPROMO[promo_idx]

    if not (0 <= to_row < BOARD_SIZE_8X8 and 0 <= to_col < BOARD_SIZE_8X8):
        raise ValueError(f"Action {action} peker utenfor 8x8-brettet til ({to_row}, {to_col}).")

    c_to = to_row * BOARD_SIZE_8X8 + to_col
    if board.turn == chess.BLACK:
        real_from = chess.square_mirror(c_from)
        real_to = chess.square_mirror(c_to)
    else:
        real_from = c_from
        real_to = c_to

    # Bondeforvandling til dronning bruker vanlige dronning-plan (0..55)
    if promotion is None:
        piece = board.piece_at(real_from)
        if piece is not None and piece.piece_type == chess.PAWN and chess.square_rank(real_to) in (0, 7):
            promotion = chess.QUEEN

    return chess.Move(real_from, real_to, promotion=promotion)


@dataclass
class Chess8x8State:
    """Full 8x8-sjakktilstand med samme grensesnitt som `GardnerState` (5x5)."""

    board: chess.Board = field(default_factory=chess.Board)
    ply: int = 0
    max_plies: int = 200
    max_halfmove_clock: int = 100
    position_counts: Dict[PositionKey, int] = field(default_factory=dict)

    board_size: int = field(default=BOARD_SIZE_8X8, init=False, repr=False, compare=False)
    action_size: int = field(default=ACTION_SIZE_8X8, init=False, repr=False, compare=False)

    _action_to_move: Optional[Dict[int, chess.Move]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _legal_actions: Optional[List[int]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _terminal_info: Optional[Tuple[bool, Optional[float], str]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.position_counts:
            self.position_counts = {_position_key(self.board): 1}

    @classmethod
    def initial(cls, max_plies: int = 200, max_halfmove_clock: int = 100) -> "Chess8x8State":
        """Oppretter vanlig 8x8 sjakk-startstilling."""
        return cls(
            board=chess.Board(),
            ply=0,
            max_plies=max_plies,
            max_halfmove_clock=max_halfmove_clock,
        )

    @classmethod
    def from_fen(
        cls,
        fen: str,
        ply: int = 0,
        max_plies: int = 200,
        max_halfmove_clock: int = 100,
    ) -> "Chess8x8State":
        """Oppretter en 8x8-stilling fra en standard FEN-streng."""
        return cls(
            board=chess.Board(fen),
            ply=ply,
            max_plies=max_plies,
            max_halfmove_clock=max_halfmove_clock,
        )

    @property
    def turn(self) -> int:
        return WHITE if self.board.turn == chess.WHITE else BLACK

    def _ensure_legal_moves(self) -> Dict[int, chess.Move]:
        if self._action_to_move is None:
            mapping: Dict[int, chess.Move] = {}
            turn_bool = self.board.turn
            for move in self.board.legal_moves:
                action = encode_chess_move(move, turn_bool)
                mapping[action] = move
            self._action_to_move = mapping
            self._legal_actions = sorted(mapping.keys())
        return self._action_to_move

    def get_legal_actions(self) -> List[int]:
        self._ensure_legal_moves()
        assert self._legal_actions is not None
        return self._legal_actions

    def get_legal_action_mask(self) -> List[int]:
        mask = [0] * ACTION_SIZE_8X8
        for action in self.get_legal_actions():
            mask[action] = 1
        return mask

    def action_to_uci(self, action: int) -> str:
        mapping = self._ensure_legal_moves()
        if action in mapping:
            return mapping[action].uci()
        return decode_chess_action(action, self.board).uci()

    def uci_to_action(self, uci: str) -> int:
        move = chess.Move.from_uci(uci.strip().lower())
        return encode_chess_move(move, self.board.turn)

    def step(self, action: int) -> "Chess8x8State":
        mapping = self._ensure_legal_moves()
        if action not in mapping:
            raise ValueError(f"Ulovlig 8x8-trekk (action={action}) i stilling {self.board.fen()}")

        move = mapping[action]
        next_board = self.board.copy(stack=False)
        next_board.push(move)

        next_counts = dict(self.position_counts)
        key = _position_key(next_board)
        next_counts[key] = next_counts.get(key, 0) + 1

        return Chess8x8State(
            board=next_board,
            ply=self.ply + 1,
            max_plies=self.max_plies,
            max_halfmove_clock=self.max_halfmove_clock,
            position_counts=next_counts,
        )

    def _compute_terminal_info(self) -> Tuple[bool, Optional[float], str]:
        if self._terminal_info is not None:
            return self._terminal_info

        # 1. Sjakkmatt eller patt (høyest prioritet)
        if not self.get_legal_actions():
            if self.board.is_check():
                self._terminal_info = (True, -1.0, "checkmate")
            else:
                self._terminal_info = (True, 0.0, "stalemate")
            return self._terminal_info

        # 2. Remis-regler
        if self.position_counts.get(_position_key(self.board), 0) >= 3:
            self._terminal_info = (True, 0.0, "threefold_repetition")
            return self._terminal_info

        if self.board.is_insufficient_material():
            self._terminal_info = (True, 0.0, "insufficient_material")
            return self._terminal_info

        if self.board.halfmove_clock >= self.max_halfmove_clock:
            self._terminal_info = (True, 0.0, "fifty_move_draw")
            return self._terminal_info

        if self.ply >= self.max_plies:
            self._terminal_info = (True, 0.0, "max_plies_draw")
            return self._terminal_info

        self._terminal_info = (False, None, "ongoing")
        return self._terminal_info

    def is_terminal(self) -> bool:
        return self._compute_terminal_info()[0]

    def get_outcome_for_current_player(self) -> Optional[float]:
        return self._compute_terminal_info()[1]

    def get_winner(self) -> Optional[int]:
        is_done, outcome, _ = self._compute_terminal_info()
        if not is_done or outcome is None:
            return None
        if outcome == 0.0:
            return 0
        return self.turn if outcome > 0 else -self.turn

    def get_termination_reason(self) -> str:
        return self._compute_terminal_info()[2]

    def to_tensor(self) -> np.ndarray:
        """Koder 8x8-stillingen til `(20, 8, 8)` i eksakt samme kanal-rekkefølge som 5x5."""
        planes = np.zeros((NUM_INPUT_PLANES, BOARD_SIZE_8X8, BOARD_SIZE_8X8), dtype=np.float32)

        my_color = self.board.turn
        opp_color = not my_color
        flip = my_color == chess.BLACK

        # Kanal 0..5: Mine brikker (P, N, B, R, Q, K)
        # Kanal 6..11: Motstanderens brikker (p, n, b, r, q, k)
        # Bitboard-skanning unngår å allokere 32 chess.Piece-objekter per MCTS-bladnode!
        b = self.board
        piece_bbs = (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings)
        for base, color_bb in ((0, b.occupied_co[my_color]), (6, b.occupied_co[opp_color])):
            for p_idx, p_bb in enumerate(piece_bbs):
                bb = color_bb & p_bb
                while bb:
                    lsb = bb & -bb
                    sq = lsb.bit_length() - 1
                    c_sq = (sq ^ 56) if flip else sq
                    planes[base + p_idx, c_sq >> 3, c_sq & 7] = 1.0
                    bb ^= lsb

        # Kanal 12: Repetisjon (>= 2 ganger)
        if self.position_counts.get(_position_key(self.board), 0) >= 2:
            planes[12, :, :] = 1.0

        # Kanal 13: 50-trekks-klokke
        if self.max_halfmove_clock > 0:
            planes[13, :, :] = min(self.board.halfmove_clock / self.max_halfmove_clock, 1.0)

        # Kanal 14: Spillfremdrift
        if self.max_plies > 0:
            planes[14, :, :] = min(self.ply / self.max_plies, 1.0)

        # Kanal 15..18: Rokaderettigheter (min kort, min lang, motst. kort, motst. lang)
        if self.board.has_kingside_castling_rights(my_color):
            planes[15, :, :] = 1.0
        if self.board.has_queenside_castling_rights(my_color):
            planes[16, :, :] = 1.0
        if self.board.has_kingside_castling_rights(opp_color):
            planes[17, :, :] = 1.0
        if self.board.has_queenside_castling_rights(opp_color):
            planes[18, :, :] = 1.0

        # Kanal 19: En passant-mål (hvis lovlig en passant finnes akkurat nå)
        if self.board.ep_square is not None and self.board.has_legal_en_passant():
            ep_sq = chess.square_mirror(self.board.ep_square) if flip else self.board.ep_square
            ep_r, ep_c = divmod(ep_sq, BOARD_SIZE_8X8)
            planes[19, ep_r, ep_c] = 1.0

        return planes

    def material_score(self, perspective: int) -> float:
        """Klassisk 8x8 brikkevurdering (brukes KUN av baseline-botene i evaluate.py)."""
        if self.is_terminal():
            winner = self.get_winner()
            if winner == 0 or winner is None:
                return 0.0
            return 1000.0 if winner == perspective else -1000.0

        target_color = chess.WHITE if perspective == WHITE else chess.BLACK
        score = 0.0
        for sq, piece in self.board.piece_map().items():
            val = _PIECE_VALUES_8X8[piece.piece_type]
            if piece.piece_type == chess.PAWN:
                rank = chess.square_rank(sq)
                advance = rank if piece.color == chess.WHITE else (7 - rank)
                val += 0.03 * advance
            if piece.color == target_color:
                score += val
            else:
                score -= val
        return score

    def render(self, use_unicode: bool = True) -> str:
        """Fin tekstvisning av 8x8-brettet."""
        board_str = self.board.unicode(empty_square="·") if use_unicode else str(self.board)
        turn_label = "Hvit" if self.turn == WHITE else "Sort"
        return (
            f"{board_str}\n"
            f"Tur: {turn_label} | Halvtrekk: {self.ply} | Status: {self.get_termination_reason()}"
        )
