"""Oversetter en sjakktilstand til 20-kanals tallmatriser (tensorer) for PyTorch.

Kanaloppsettet er designet slik at **nøyaktig samme 20 inngangskanaler** brukes
både på 5x5 Gardner-sjakk `(20, 5, 5)` og senere på full 8x8-sjakk `(20, 8, 8)`:

- Kanal  0..5 : Mine brikker        (P, N, B, R, Q, K) — 1.0 der brikken står
- Kanal  6..11: Motstanders brikker (P, N, B, R, Q, K) — 1.0 der brikken står
- Kanal 12    : Repetisjonsvarsel   (1.0 hvis stillingen er sett >= 2 ganger)
- Kanal 13    : Fremdriftsklokke    (halfmove_clock / max_halfmove_clock)
- Kanal 14    : Spillfremdrift      (ply / max_plies)
- Kanal 15    : Min kort rokade     (0.0 i 5x5, brukes i 8x8)
- Kanal 16    : Min lang rokade     (0.0 i 5x5, brukes i 8x8)
- Kanal 17    : Motst. kort rokade  (0.0 i 5x5, brukes i 8x8)
- Kanal 18    : Motst. lang rokade  (0.0 i 5x5, brukes i 8x8)
- Kanal 19    : En passant-rute     (0.0 i 5x5, brukes i 8x8)

Fordi vi bruker kanonisk perspektiv (egne brikker nederst, alltid samme 20 kanaler),
kan hele det nevrale nettverket som trenes på 5x5 lastes rett inn i 8x8 uten at én
eneste vekt må forkastes.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sjakkbot.game import (
    BISHOP,
    BOARD_SIZE,
    KING,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    GardnerState,
)

NUM_INPUT_PLANES = 20

PIECE_PLANES = (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING)

PLANE_NAMES = (
    "Mine bønder (P)",
    "Mine springere (N)",
    "Mine løpere (B)",
    "Mine tårn (R)",
    "Mine dronninger (Q)",
    "Min konge (K)",
    "Motstanders bønder (p)",
    "Motstanders springere (n)",
    "Motstanders løpere (b)",
    "Motstanders tårn (r)",
    "Motstanders dronninger (q)",
    "Motstanders konge (k)",
    "Repetisjon (>= 2 ganger)",
    "Fremdriftsklokke (no-progress)",
    "Spillfremdrift (ply / max_plies)",
    "Min kort rokade (8x8)",
    "Min lang rokade (8x8)",
    "Motstanders kort rokade (8x8)",
    "Motstanders lang rokade (8x8)",
    "En passant-rute (8x8)",
)


def encode_state(state: Any) -> np.ndarray:
    """Koder en 5x5 (`GardnerState`) eller 8x8 (`Chess8x8State`) til `(20, H, W)` float32."""
    if hasattr(state, "to_tensor"):
        return state.to_tensor()

    planes = np.zeros((NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # 1. Brikkekanaler (0..11) i kanonisk perspektiv
    canonical_board = state.get_canonical_board()
    for sq, piece in enumerate(canonical_board):
        if piece == 0:
            continue
        row, col = divmod(sq, BOARD_SIZE)
        if piece > 0:
            planes[piece - 1, row, col] = 1.0
        else:
            planes[6 + (-piece) - 1, row, col] = 1.0

    # 2. Repetisjonskanal (12)
    pos_key = (state.board, state.turn)
    if state.position_counts.get(pos_key, 0) >= 2:
        planes[12, :, :] = 1.0

    # 3. Normalisert no-progress-klokke (13)
    if state.max_halfmove_clock > 0:
        planes[13, :, :] = min(state.halfmove_clock / state.max_halfmove_clock, 1.0)

    # 4. Normalisert total trekk-teller (14)
    if state.max_plies > 0:
        planes[14, :, :] = min(state.ply / state.max_plies, 1.0)

    # Kanal 15..19 (rokade + en passant) forblir 0.0 i 5x5 Gardner-sjakk
    return planes


def encode_states(states: Sequence[Any]) -> np.ndarray:
    """Koder en liste med 5x5- eller 8x8-stillinger til en batch `(B, 20, H, W)`."""
    if not states:
        return np.zeros((0, NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    return np.stack([encode_state(s) for s in states], axis=0)
