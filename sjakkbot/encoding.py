"""Oversetter en 5x5 Gardner-sjakktilstand til tallmatriser (tensorer) for PyTorch.

Et nevralt konvolusjonsnettverk (CNN/ResNet) forstår ikke tekst eller Python-objekter,
men det er kjempeflinkt til å se romlige mønstre i «bilder» med flere kanaler (lag).

Vi gjør derfor hvert 5x5-sjakkbrett om til en tensor med form `(15, 5, 5)`:
- Kanal  0..5 : Mine brikker      (P, N, B, R, Q, K) — 1.0 der brikken står, ellers 0.0
- Kanal  6..11: Motstanders brikker (P, N, B, R, Q, K) — 1.0 der brikken står, ellers 0.0
- Kanal 12    : Repetisjonsvarsel (1.0 på hele brettet hvis stillingen er sett >= 2 ganger)
- Kanal 13    : Fremdriftsklokke  (halfmove_clock / max_halfmove_clock, mellom 0.0 og 1.0)
- Kanal 14    : Spillfremdrift    (ply / max_plies, mellom 0.0 og 1.0)

Fordi vi bruker `state.get_canonical_board()`, ligger «mine» brikker ALLTID nederst
(rad 0) og motstanderens brikker øverst (rad 4) — uansett om det er Hvit eller Sort
som er i trekket! Det gir oss gratis 2x bedre datageneralisering.
"""

from __future__ import annotations

from typing import Sequence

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

NUM_INPUT_PLANES = 15

# Rekkefølge på de 6 brikketypene i kanal 0..5 (mine) og kanal 6..11 (motstander)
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
)


def encode_state(state: GardnerState) -> np.ndarray:
    """Koder én `GardnerState` til en float32 NumPy-array med form `(15, 5, 5)`."""
    planes = np.zeros((NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # 1. Brikkekanaler (0..11) i kanonisk perspektiv
    canonical_board = state.get_canonical_board()
    for sq, piece in enumerate(canonical_board):
        if piece == 0:
            continue
        row, col = divmod(sq, BOARD_SIZE)
        if piece > 0:
            # Mine brikker: piece er 1..6 -> kanal 0..5
            planes[piece - 1, row, col] = 1.0
        else:
            # Motstanderens brikker: -piece er 1..6 -> kanal 6..11
            planes[6 + (-piece) - 1, row, col] = 1.0

    # 2. Repetisjonskanal (12): hjelper AI-en å unngå eller oppsøke trefoldig gjentakelse
    pos_key = (state.board, state.turn)
    if state.position_counts.get(pos_key, 0) >= 2:
        planes[12, :, :] = 1.0

    # 3. Normalisert 50-trekks-klokke (13)
    if state.max_halfmove_clock > 0:
        planes[13, :, :] = min(state.halfmove_clock / state.max_halfmove_clock, 1.0)

    # 4. Normalisert total trekk-teller (14)
    if state.max_plies > 0:
        planes[14, :, :] = min(state.ply / state.max_plies, 1.0)

    return planes


def encode_states(states: Sequence[GardnerState]) -> np.ndarray:
    """Koder en liste med stillinger til en batch med form `(B, 15, 5, 5)`."""
    if not states:
        return np.zeros((0, NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    return np.stack([encode_state(s) for s in states], axis=0)
