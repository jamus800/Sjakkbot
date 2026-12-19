"""5x5-sjakk (Gardner's Minichess) med AlphaZeros 73-plans trekk-koding.

Hvorfor 5x5 først?
- Det er ekte sjakk med alle seks brikketyper (konge, dronning, tårn, løper,
  springer og bonde), sjakk, sjakkmatt og patt.
- Partiene er kortere og avgjøres raskere enn i 8x8, noe som gjør at AI-ens
  verdifunksjon får tydelige vinn/tap-signaler mye tidligere i treningen.

Koordinatsystem:
- Brettet er 5x5 = 25 ruter, indeksert 0..24 som `sq = row * 5 + col`.
- `row = 0` er rad 1 (nederst, hvits bakrad), `row = 4` er rad 5 (øverst, sorts bakrad).
- `col = 0` er fil 'a', `col = 4` er fil 'e'.

Startstilling (Gardner's Minichess):
    5 | r n b q k
    4 | p p p p p
    3 | . . . . .
    2 | P P P P P
    1 | R N B Q K
      +----------
        a b c d e

AlphaZero 73-plans trekk-koding (100 % kompatibel med 8x8!):
- Hvert trekk kodes relativt fra startruten `(from_row, from_col)` i kanonisk
  perspektiv (der egne brikker alltid er nederst og går oppover):
  - Plan  0..55: Dronning-lignende trekk (8 retninger × 1..7 steg; inkluderer
                 tårn, løper, konge, bonde og bondeforvandling til dronning)
  - Plan 56..63: 8 springertrekk
  - Plan 64..72: 9 underforvandlinger (3 retninger × {springer, løper, tårn};
                 ubrukt/maskert i 5x5, klart for 8x8)
- Action-ID er `plane * NUM_SQUARES + from_sq`, som matcher direkte med
  PyTorch-output `(73, H, W).flatten(1)`:
  - På 5x5: `73 * 25 = 1825` actions
  - På 8x8: `73 * 64 = 4672` actions — med EKSAKT samme nevrale nettverk!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BOARD_SIZE = 5
NUM_SQUARES = BOARD_SIZE * BOARD_SIZE  # 25
NUM_ACTION_PLANES = 73
ACTION_SIZE = NUM_ACTION_PLANES * NUM_SQUARES  # 73 * 25 = 1825

# Farger
WHITE = 1
BLACK = -1

# Brikketyper (positive tall = Hvit, negative tall = Sort)
EMPTY = 0
PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6

# Startbrett (row 0 = rad 1 nederst, row 4 = rad 5 øverst)
INITIAL_BOARD: Tuple[int, ...] = (
    ROOK, KNIGHT, BISHOP, QUEEN, KING,         # Rad 1 (a1..e1): Hvit bakrad
    PAWN, PAWN, PAWN, PAWN, PAWN,              # Rad 2 (a2..e2): Hvite bønder
    EMPTY, EMPTY, EMPTY, EMPTY, EMPTY,         # Rad 3 (a3..e3): Tomt
    -PAWN, -PAWN, -PAWN, -PAWN, -PAWN,         # Rad 4 (a4..e4): Sorte bønder
    -ROOK, -KNIGHT, -BISHOP, -QUEEN, -KING,    # Rad 5 (a5..e5): Sort bakrad
)

PIECE_TO_CHAR: Dict[int, str] = {
    EMPTY: ".",
    PAWN: "P",
    KNIGHT: "N",
    BISHOP: "B",
    ROOK: "R",
    QUEEN: "Q",
    KING: "K",
    -PAWN: "p",
    -KNIGHT: "n",
    -BISHOP: "b",
    -ROOK: "r",
    -QUEEN: "q",
    -KING: "k",
}

PIECE_TO_UNICODE: Dict[int, str] = {
    EMPTY: "·",
    PAWN: "♙",
    KNIGHT: "♘",
    BISHOP: "♗",
    ROOK: "♖",
    QUEEN: "♕",
    KING: "♔",
    -PAWN: "♟",
    -KNIGHT: "♞",
    -BISHOP: "♝",
    -ROOK: "♜",
    -QUEEN: "♛",
    -KING: "♚",
}

# Fast rekkefølge på retninger for AlphaZero 73-plans trekk-koding (identisk for 5x5 og 8x8)
QUEEN_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0),    # 0: Nord (fremover)
    (1, 1),    # 1: Nordøst
    (0, 1),    # 2: Øst
    (-1, 1),   # 3: Sørøst
    (-1, 0),   # 4: Sør (bakover)
    (-1, -1),  # 5: Sørvest
    (0, -1),   # 6: Vest
    (1, -1),   # 7: Nordvest
)
QUEEN_DIR_TO_INDEX: Dict[Tuple[int, int], int] = {d: i for i, d in enumerate(QUEEN_DIRS)}

KNIGHT_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (2, 1), (1, 2), (-1, 2), (-2, 1),
    (-2, -1), (-1, -2), (1, -2), (2, -1),
)
KNIGHT_OFFSET_TO_INDEX: Dict[Tuple[int, int], int] = {
    d: i for i, d in enumerate(KNIGHT_OFFSETS)
}

UNDERPROMOTION_PIECES: Tuple[int, ...] = (KNIGHT, BISHOP, ROOK)
UNDERPROMOTION_TO_INDEX: Dict[int, int] = {p: i for i, p in enumerate(UNDERPROMOTION_PIECES)}

BISHOP_DIRS: Tuple[Tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
ROOK_DIRS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
KING_DIRS: Tuple[Tuple[int, int], ...] = QUEEN_DIRS


def flip_square(sq: int) -> int:
    """Speiler en rute vertikalt (rad 1 <-> rad 5, rad 2 <-> rad 4, rad 3 uendret)."""
    row, col = divmod(sq, BOARD_SIZE)
    return (BOARD_SIZE - 1 - row) * BOARD_SIZE + col


def square_to_str(sq: int) -> str:
    """Konverterer ruteindeks (0..24) til sjakknotasjon (f.eks. 0 -> 'a1', 24 -> 'e5')."""
    row, col = divmod(sq, BOARD_SIZE)
    return f"{chr(ord('a') + col)}{row + 1}"


def str_to_square(text: str) -> int:
    """Konverterer sjakknotasjon (f.eks. 'b2') til ruteindeks (0..24)."""
    if len(text) != 2:
        raise ValueError(f"Ugyldig rutenavn: {text!r}")
    col = ord(text[0].lower()) - ord("a")
    row = int(text[1]) - 1
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"Rute utenfor 5x5-brettet: {text!r}")
    return row * BOARD_SIZE + col


def encode_move(
    from_sq: int,
    to_sq: int,
    turn: int,
    promotion: Optional[int] = None,
) -> int:
    """Koder et reelt trekk `(from_sq, to_sq)` til en kanonisk AlphaZero-action (0..1824)."""
    if turn == BLACK:
        from_sq = flip_square(from_sq)
        to_sq = flip_square(to_sq)

    from_row, from_col = divmod(from_sq, BOARD_SIZE)
    to_row, to_col = divmod(to_sq, BOARD_SIZE)
    dr = to_row - from_row
    dc = to_col - from_col

    if promotion is not None and promotion in UNDERPROMOTION_TO_INDEX:
        if dr != 1 or dc not in (-1, 0, 1):
            raise ValueError(f"Ugyldig underforvandlingsretning: dr={dr}, dc={dc}")
        plane = 64 + (dc + 1) * 3 + UNDERPROMOTION_TO_INDEX[promotion]
    elif (dr, dc) in KNIGHT_OFFSET_TO_INDEX:
        plane = 56 + KNIGHT_OFFSET_TO_INDEX[(dr, dc)]
    elif (dr != 0 or dc != 0) and (dr == 0 or dc == 0 or abs(dr) == abs(dc)):
        dist = max(abs(dr), abs(dc))
        if not (1 <= dist <= 7):
            raise ValueError(f"Ugyldig steglengde: {dist}")
        step_dir = (0 if dr == 0 else (1 if dr > 0 else -1), 0 if dc == 0 else (1 if dc > 0 else -1))
        dir_idx = QUEEN_DIR_TO_INDEX[step_dir]
        plane = dir_idx * 7 + (dist - 1)
    else:
        raise ValueError(
            f"Trekket ({from_row},{from_col})->({to_row},{to_col}) passer ikke i 73-plans koding."
        )

    return plane * NUM_SQUARES + from_sq


def decode_action(action: int, turn: int) -> Tuple[int, int]:
    """Dekoder en kanonisk AlphaZero-action (0..1824) tilbake til reelle ruter `(from_sq, to_sq)`."""
    if not (0 <= action < ACTION_SIZE):
        raise ValueError(f"Action utenfor gyldig område (0..{ACTION_SIZE - 1}): {action}")

    plane, c_from = divmod(action, NUM_SQUARES)
    from_row, from_col = divmod(c_from, BOARD_SIZE)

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
        dir_offset, _ = divmod(plane - 64, 3)
        to_row = from_row + 1
        to_col = from_col + (dir_offset - 1)

    if not (0 <= to_row < BOARD_SIZE and 0 <= to_col < BOARD_SIZE):
        raise ValueError(
            f"Action {action} (plane={plane}, from={square_to_str(c_from)}) "
            f"peker utenfor 5x5-brettet til ({to_row}, {to_col})."
        )

    c_to = to_row * BOARD_SIZE + to_col
    if turn == BLACK:
        return flip_square(c_from), flip_square(c_to)
    return c_from, c_to


def action_to_uci(action: int, turn: int) -> str:
    """Gjør en kanonisk action lesbar for mennesker, f.eks. 'b2b3'."""
    from_sq, to_sq = decode_action(action, turn)
    return f"{square_to_str(from_sq)}{square_to_str(to_sq)}"


def uci_to_action(uci: str, turn: int) -> int:
    """Konverterer menneskelig trekk (f.eks. 'b2b3') til kanonisk action."""
    text = uci.strip().lower()
    if len(text) != 4:
        raise ValueError(f"Forventet 4 tegn som 'b2b3', fikk: {uci!r}")
    from_sq = str_to_square(text[:2])
    to_sq = str_to_square(text[2:])
    return encode_move(from_sq, to_sq, turn)


def is_square_attacked(board: List[int], sq: int, by_color: int) -> bool:
    """Returnerer True dersom ruten `sq` angripes av minst én brikke med farge `by_color`."""
    row, col = divmod(sq, BOARD_SIZE)

    # 1. Bondeangrep (hvit bonde angriper oppover fra row-1; sort nedover fra row+1)
    pawn_row = row - by_color
    if 0 <= pawn_row < BOARD_SIZE:
        enemy_pawn = PAWN * by_color
        if col > 0 and board[pawn_row * BOARD_SIZE + (col - 1)] == enemy_pawn:
            return True
        if col < BOARD_SIZE - 1 and board[pawn_row * BOARD_SIZE + (col + 1)] == enemy_pawn:
            return True

    # 2. Springerangrep
    enemy_knight = KNIGHT * by_color
    for dr, dc in KNIGHT_OFFSETS:
        nr, nc = row + dr, col + dc
        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            if board[nr * BOARD_SIZE + nc] == enemy_knight:
                return True

    # 3. Kongeangrep (nabo-ruter)
    enemy_king = KING * by_color
    for dr, dc in KING_DIRS:
        nr, nc = row + dr, col + dc
        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            if board[nr * BOARD_SIZE + nc] == enemy_king:
                return True

    # 4. Diagonale linjer (løper eller dronning)
    enemy_bishop = BISHOP * by_color
    enemy_queen = QUEEN * by_color
    for dr, dc in BISHOP_DIRS:
        nr, nc = row + dr, col + dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            piece = board[nr * BOARD_SIZE + nc]
            if piece != EMPTY:
                if piece == enemy_bishop or piece == enemy_queen:
                    return True
                break
            nr += dr
            nc += dc

    # 5. Rette linjer (tårn eller dronning)
    enemy_rook = ROOK * by_color
    for dr, dc in ROOK_DIRS:
        nr, nc = row + dr, col + dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            piece = board[nr * BOARD_SIZE + nc]
            if piece != EMPTY:
                if piece == enemy_rook or piece == enemy_queen:
                    return True
                break
            nr += dr
            nc += dc

    return False


def _find_king(board: List[int], color: int) -> int:
    """Finner ruteindeksen til kongen med farge `color`."""
    target = KING * color
    for sq, piece in enumerate(board):
        if piece == target:
            return sq
    raise ValueError(f"Fant ikke kongen for farge {color} på brettet!")


def _generate_pseudo_legal_moves(board: List[int], color: int) -> List[Tuple[int, int]]:
    """Genererer alle brikke-trekk uten å sjekke om egen konge settes i sjakk."""
    moves: List[Tuple[int, int]] = []

    for sq, piece in enumerate(board):
        if piece * color <= 0:
            continue

        piece_type = abs(piece)
        row, col = divmod(sq, BOARD_SIZE)

        if piece_type == PAWN:
            nr = row + color
            if 0 <= nr < BOARD_SIZE:
                forward_sq = nr * BOARD_SIZE + col
                if board[forward_sq] == EMPTY:
                    moves.append((sq, forward_sq))
                for dc in (-1, 1):
                    nc = col + dc
                    if 0 <= nc < BOARD_SIZE:
                        capture_sq = nr * BOARD_SIZE + nc
                        if board[capture_sq] * color < 0:
                            moves.append((sq, capture_sq))

        elif piece_type == KNIGHT:
            for dr, dc in KNIGHT_OFFSETS:
                nr, nc = row + dr, col + dc
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    target_sq = nr * BOARD_SIZE + nc
                    if board[target_sq] * color <= 0:
                        moves.append((sq, target_sq))

        elif piece_type == KING:
            for dr, dc in KING_DIRS:
                nr, nc = row + dr, col + dc
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    target_sq = nr * BOARD_SIZE + nc
                    if board[target_sq] * color <= 0:
                        moves.append((sq, target_sq))

        else:
            if piece_type == BISHOP:
                dirs = BISHOP_DIRS
            elif piece_type == ROOK:
                dirs = ROOK_DIRS
            else:  # QUEEN
                dirs = QUEEN_DIRS

            for dr, dc in dirs:
                nr, nc = row + dr, col + dc
                while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    target_sq = nr * BOARD_SIZE + nc
                    target_piece = board[target_sq]
                    if target_piece == EMPTY:
                        moves.append((sq, target_sq))
                    else:
                        if target_piece * color < 0:
                            moves.append((sq, target_sq))
                        break
                    nr += dr
                    nc += dc

    return moves


def _apply_raw_move(board: List[int], from_sq: int, to_sq: int) -> Tuple[int, int]:
    """Utfører et trekk direkte i `board` og returnerer (flyttet_brikke, slått_brikke)."""
    moved = board[from_sq]
    captured = board[to_sq]
    board[from_sq] = EMPTY

    # Bondeforvandling til dronning når bonden når motsatt bakrad
    to_row = to_sq // BOARD_SIZE
    if abs(moved) == PAWN and (to_row == BOARD_SIZE - 1 or to_row == 0):
        board[to_sq] = QUEEN if moved > 0 else -QUEEN
    else:
        board[to_sq] = moved

    return moved, captured


def is_insufficient_material(board: Tuple[int, ...] | List[int]) -> bool:
    """Sjekker om det er umulig for noen av sidene å sette sjakkmatt."""
    minors: List[Tuple[int, int]] = []  # (piece_type, square_color)

    for sq, piece in enumerate(board):
        if piece == EMPTY:
            continue
        piece_type = abs(piece)
        if piece_type in (PAWN, ROOK, QUEEN):
            return False
        if piece_type in (BISHOP, KNIGHT):
            row, col = divmod(sq, BOARD_SIZE)
            minors.append((piece_type, (row + col) % 2))

    # K vs K, eller K + (B eller N) vs K
    if len(minors) <= 1:
        return True

    # K + B vs K + B på løpere av samme rutefarge
    if len(minors) == 2:
        (t1, c1), (t2, c2) = minors
        if t1 == BISHOP and t2 == BISHOP and c1 == c2:
            return True

    return False


@dataclass
class GardnerState:
    """En fullstendig spilltilstand for 5x5 Gardner-sjakk.

    Tilstanden endres ikke direkte ved trekk: `step(action)` returnerer alltid
    en NY `GardnerState`. Det gjør MCTS-søket trygt og enkelt å feilsøke.
    """

    board: Tuple[int, ...] = INITIAL_BOARD
    turn: int = WHITE
    ply: int = 0
    halfmove_clock: int = 0
    max_plies: int = 150
    max_halfmove_clock: int = 50
    position_counts: Dict[Tuple[Tuple[int, ...], int], int] = field(default_factory=dict)

    board_size: int = field(default=BOARD_SIZE, init=False, repr=False, compare=False)
    action_size: int = field(default=ACTION_SIZE, init=False, repr=False, compare=False)

    # Interne cacher (beregnes kun ved behov)
    _legal_actions: Optional[List[int]] = field(default=None, init=False, repr=False, compare=False)
    _terminal_info: Optional[Tuple[bool, Optional[float], str]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.position_counts:
            key = (self.board, self.turn)
            self.position_counts = {key: 1}

    @classmethod
    def initial(cls, max_plies: int = 150, max_halfmove_clock: int = 50) -> "GardnerState":
        """Oppretter startstillingen i 5x5 Gardner-sjakk."""
        return cls(
            board=INITIAL_BOARD,
            turn=WHITE,
            ply=0,
            halfmove_clock=0,
            max_plies=max_plies,
            max_halfmove_clock=max_halfmove_clock,
        )

    def is_in_check(self, color: Optional[int] = None) -> bool:
        """Returnerer True dersom kongen til `color` (standard: spilleren i trekket) står i sjakk."""
        target_color = self.turn if color is None else color
        board_list = list(self.board)
        king_sq = _find_king(board_list, target_color)
        return is_square_attacked(board_list, king_sq, -target_color)

    def get_legal_moves(self) -> List[Tuple[int, int]]:
        """Returnerer alle lovlige trekk som reelle (from_sq, to_sq)-par."""
        board_list = list(self.board)
        legal: List[Tuple[int, int]] = []

        for from_sq, to_sq in _generate_pseudo_legal_moves(board_list, self.turn):
            moved, captured = _apply_raw_move(board_list, from_sq, to_sq)
            king_sq = _find_king(board_list, self.turn)
            if not is_square_attacked(board_list, king_sq, -self.turn):
                legal.append((from_sq, to_sq))
            board_list[from_sq] = moved
            board_list[to_sq] = captured

        return legal

    def get_legal_actions(self) -> List[int]:
        """Returnerer alle lovlige kanoniske actions (0..1824) sortert stigende."""
        if self._legal_actions is None:
            actions = [
                encode_move(from_sq, to_sq, self.turn)
                for from_sq, to_sq in self.get_legal_moves()
            ]
            actions.sort()
            self._legal_actions = actions
        return self._legal_actions

    def get_legal_action_mask(self) -> List[int]:
        """Returnerer en liste av lengde 1825 med 1 for lovlige actions og 0 ellers."""
        mask = [0] * ACTION_SIZE
        for action in self.get_legal_actions():
            mask[action] = 1
        return mask

    def step(self, action: int) -> "GardnerState":
        """Utfører en kanonisk action og returnerer en ny `GardnerState`."""
        legal_actions = self.get_legal_actions()
        if action not in legal_actions:
            raise ValueError(
                f"Ulovlig trekk (action={action}) for {'Hvit' if self.turn == WHITE else 'Sort'}."
            )

        from_sq, to_sq = decode_action(action, self.turn)
        next_board = list(self.board)
        moved, captured = _apply_raw_move(next_board, from_sq, to_sq)
        next_board_tuple = tuple(next_board)
        next_turn = -self.turn

        if abs(moved) == PAWN or captured != EMPTY:
            next_halfmove_clock = 0
        else:
            next_halfmove_clock = self.halfmove_clock + 1

        next_counts = dict(self.position_counts)
        pos_key = (next_board_tuple, next_turn)
        next_counts[pos_key] = next_counts.get(pos_key, 0) + 1

        return GardnerState(
            board=next_board_tuple,
            turn=next_turn,
            ply=self.ply + 1,
            halfmove_clock=next_halfmove_clock,
            max_plies=self.max_plies,
            max_halfmove_clock=self.max_halfmove_clock,
            position_counts=next_counts,
        )

    def _compute_terminal_info(self) -> Tuple[bool, Optional[float], str]:
        """Beregner om partiet er ferdig, resultatet sett fra spilleren i trekket, og årsak."""
        if self._terminal_info is not None:
            return self._terminal_info

        if not self.get_legal_actions():
            if self.is_in_check():
                self._terminal_info = (True, -1.0, "checkmate")
            else:
                self._terminal_info = (True, 0.0, "stalemate")
            return self._terminal_info

        pos_key = (self.board, self.turn)
        if self.position_counts.get(pos_key, 0) >= 3:
            self._terminal_info = (True, 0.0, "threefold_repetition")
            return self._terminal_info

        if is_insufficient_material(self.board):
            self._terminal_info = (True, 0.0, "insufficient_material")
            return self._terminal_info

        if self.halfmove_clock >= self.max_halfmove_clock:
            self._terminal_info = (True, 0.0, "no_progress_draw")
            return self._terminal_info

        if self.ply >= self.max_plies:
            self._terminal_info = (True, 0.0, "max_plies_draw")
            return self._terminal_info

        self._terminal_info = (False, None, "ongoing")
        return self._terminal_info

    def is_terminal(self) -> bool:
        """Returnerer True dersom partiet er avsluttet."""
        return self._compute_terminal_info()[0]

    def get_outcome_for_current_player(self) -> Optional[float]:
        """Resultat sett fra spilleren i trekket: +1 (seier), 0 (remis), -1 (tap), None (pågår)."""
        return self._compute_terminal_info()[1]

    def get_winner(self) -> Optional[int]:
        """Returnerer WHITE (+1), BLACK (-1), 0 (remis), eller None hvis partiet pågår."""
        is_done, outcome, _ = self._compute_terminal_info()
        if not is_done or outcome is None:
            return None
        if outcome == 0.0:
            return 0
        return self.turn if outcome > 0 else -self.turn

    def get_termination_reason(self) -> str:
        """Returnerer årsak til avslutning (f.eks. 'checkmate', 'stalemate', 'ongoing')."""
        return self._compute_terminal_info()[2]

    def get_canonical_board(self) -> Tuple[int, ...]:
        """Returnerer brettet sett fra spilleren i trekket (mine brikker > 0, nederst)."""
        if self.turn == WHITE:
            return self.board
        canonical = [EMPTY] * NUM_SQUARES
        for sq, piece in enumerate(self.board):
            canonical[flip_square(sq)] = -piece
        return tuple(canonical)

    def render(self, use_unicode: bool = True) -> str:
        """Lager en pen tekstvisning av 5x5-brettet."""
        symbols = PIECE_TO_UNICODE if use_unicode else PIECE_TO_CHAR
        lines: List[str] = []
        for row in range(BOARD_SIZE - 1, -1, -1):
            row_pieces = [symbols[self.board[row * BOARD_SIZE + col]] for col in range(BOARD_SIZE)]
            lines.append(f"{row + 1} | " + " ".join(row_pieces))
        lines.append("  +----------")
        lines.append("    a b c d e")
        turn_label = "Hvit" if self.turn == WHITE else "Sort"
        status = self.get_termination_reason()
        lines.append(f"Tur: {turn_label} | Halvtrekk: {self.ply} | Status: {status}")
        return "\n".join(lines)
