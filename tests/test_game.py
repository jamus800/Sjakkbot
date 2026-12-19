"""Automatiske enhetstester for 5x5 Gardner-sjakk (sjakkbot/game.py)."""

import random

from sjakkbot.game import (
    ACTION_SIZE,
    BISHOP,
    BLACK,
    EMPTY,
    KING,
    KNIGHT,
    NUM_SQUARES,
    PAWN,
    QUEEN,
    ROOK,
    WHITE,
    GardnerState,
    action_to_uci,
    decode_action,
    encode_move,
    flip_square,
    str_to_square,
    uci_to_action,
)


def _make_board(placements: dict[str, int]) -> tuple[int, ...]:
    """Hjelpefunksjon for å sette opp egne teststillinger på 5x5-brettet."""
    board = [EMPTY] * NUM_SQUARES
    for sq_name, piece in placements.items():
        board[str_to_square(sq_name)] = piece
    return tuple(board)


def test_initial_position_and_opening_moves() -> None:
    state = GardnerState.initial()
    assert state.turn == WHITE
    assert not state.is_terminal()
    assert not state.is_in_check()

    # I Gardner's Minichess har Hvit nøyaktig 7 åpningstrekk:
    # 5 bønder (a2a3..e2e3) + springer fra b1 til a3 og c3.
    legal_ucis = {action_to_uci(a, state.turn) for a in state.get_legal_actions()}
    expected_ucis = {"a2a3", "b2b3", "c2c3", "d2d3", "e2e3", "b1a3", "b1c3"}
    assert legal_ucis == expected_ucis

    mask = state.get_legal_action_mask()
    assert len(mask) == ACTION_SIZE
    assert sum(mask) == 7


def test_canonical_symmetry_between_white_and_black() -> None:
    """Sort sin startstilling i kanonisk form skal være identisk med Hvit sin."""
    white_start = GardnerState.initial()
    black_start = GardnerState(board=white_start.board, turn=BLACK)

    assert black_start.get_canonical_board() == white_start.get_canonical_board()
    assert black_start.get_legal_actions() == white_start.get_legal_actions()

    # Trekk b2->b3 for Hvit og b4->b3 for Sort skal gi samme kanoniske action-ID
    white_action = uci_to_action("b2b3", WHITE)
    black_action = uci_to_action("b4b3", BLACK)
    assert white_action == black_action
    assert action_to_uci(white_action, WHITE) == "b2b3"
    assert action_to_uci(black_action, BLACK) == "b4b3"


def test_encode_decode_roundtrip() -> None:
    """Alle gyldige sjakkvektorer (dronninglinjer + springerhopp) skal kode/dekode tapfritt."""
    knight_deltas = {
        (2, 1), (1, 2), (-1, 2), (-2, 1),
        (-2, -1), (-1, -2), (1, -2), (2, -1),
    }
    for turn in (WHITE, BLACK):
        seen_actions: set[int] = set()
        for from_sq in range(NUM_SQUARES):
            assert flip_square(flip_square(from_sq)) == from_sq
            fr, fc = divmod(from_sq, 5)
            for to_sq in range(NUM_SQUARES):
                if from_sq == to_sq:
                    continue
                tr, tc = divmod(to_sq, 5)
                dr, dc = tr - fr, tc - fc
                is_queen_move = dr == 0 or dc == 0 or abs(dr) == abs(dc)
                is_knight_move = (dr, dc) in knight_deltas
                if not (is_queen_move or is_knight_move):
                    continue
                action = encode_move(from_sq, to_sq, turn)
                assert 0 <= action < ACTION_SIZE
                assert action not in seen_actions
                seen_actions.add(action)
                assert decode_action(action, turn) == (from_sq, to_sq)


def test_pinned_piece_cannot_expose_king() -> None:
    """Et tårn som beskytter egen konge mot motstanderens tårn kan ikke flytte vekk fra linjen."""
    board = _make_board({
        "a1": KING,
        "a3": ROOK,
        "a5": -ROOK,
        "e5": -KING,
    })
    state = GardnerState(board=board, turn=WHITE)
    legal_ucis = {action_to_uci(a, WHITE) for a in state.get_legal_actions()}

    # Tårnet på a3 kan bare gå langs a-filen (a2, a4, a5), IKKE til b3..e3
    assert "a3b3" not in legal_ucis
    assert "a3c3" not in legal_ucis
    assert "a3a2" in legal_ucis
    assert "a3a4" in legal_ucis
    assert "a3a5" in legal_ucis


def test_pawn_promotion_to_queen() -> None:
    board = _make_board({
        "a4": PAWN,
        "e1": KING,
        "e5": -KING,
    })
    state = GardnerState(board=board, turn=WHITE)
    action = uci_to_action("a4a5", WHITE)
    next_state = state.step(action)

    assert next_state.board[str_to_square("a5")] == QUEEN
    assert next_state.board[str_to_square("a4")] == EMPTY
    # Dronningen på a5 gir sjakk mot sort konge på e5!
    assert next_state.is_in_check(BLACK)


def test_checkmate_detection() -> None:
    """Sort konge i hjørnet på e5 er satt sjakkmatt av hvit dronning på d4 + hvit konge på c4?
    Enklere sikker matt: sort konge på e5, hvit dronning på d5 beskyttet av hvit konge på c4 -> nei,
    hvit dronning på e4 beskyttet av hvit konge på d3, men d5 er ledig!
    Sikreste matt: sort konge e5, hvit tårn a5, hvit tårn a4 -> back-rank/ladder mate!
    """
    board = _make_board({
        "e5": -KING,
        "a5": ROOK,
        "a4": ROOK,
        "e1": KING,
    })
    state = GardnerState(board=board, turn=BLACK)
    assert state.is_in_check(BLACK)
    assert state.get_legal_actions() == []
    assert state.is_terminal()
    assert state.get_termination_reason() == "checkmate"
    assert state.get_outcome_for_current_player() == -1.0
    assert state.get_winner() == WHITE


def test_stalemate_detection() -> None:
    """Sort konge på e5 uten lovlige trekk og ikke i sjakk -> patt (remis)."""
    board = _make_board({
        "e5": -KING,
        "c4": QUEEN,  # Kontrollerer d5, d4, e4 uten å sjakke e5
        "a1": KING,
    })
    state = GardnerState(board=board, turn=BLACK)
    assert not state.is_in_check(BLACK)
    assert state.get_legal_actions() == []
    assert state.is_terminal()
    assert state.get_termination_reason() == "stalemate"
    assert state.get_outcome_for_current_player() == 0.0
    assert state.get_winner() == 0


def test_insufficient_material_draw() -> None:
    board = _make_board({
        "a1": KING,
        "c3": KNIGHT,
        "e5": -KING,
    })
    state = GardnerState(board=board, turn=WHITE)
    assert state.is_terminal()
    assert state.get_termination_reason() == "insufficient_material"
    assert state.get_winner() == 0


def test_threefold_repetition_draw() -> None:
    board = _make_board({
        "a1": KING,
        "a2": ROOK,
        "e5": -KING,
        "e4": -ROOK,
    })
    state = GardnerState(board=board, turn=WHITE)

    # Gjenta samme stilling 3 ganger (start=1, etter runde 1=2, etter runde 2=3)
    for _ in range(2):
        assert not state.is_terminal()
        state = state.step(uci_to_action("a1b1", state.turn))
        state = state.step(uci_to_action("e5d5", state.turn))
        state = state.step(uci_to_action("b1a1", state.turn))
        state = state.step(uci_to_action("d5e5", state.turn))

    assert state.is_terminal()
    assert state.get_termination_reason() == "threefold_repetition"
    assert state.get_winner() == 0


def test_random_games_always_terminate_cleanly() -> None:
    """Spiller 20 tilfeldige partier for å bekrefte at motoren ikke krasjer og alltid avsluttes."""
    rng = random.Random(42)
    for _ in range(20):
        state = GardnerState.initial()
        while not state.is_terminal():
            actions = state.get_legal_actions()
            assert len(actions) > 0
            action = rng.choice(actions)
            state = state.step(action)
        assert state.get_winner() in (WHITE, BLACK, 0)
        assert state.get_outcome_for_current_player() in (-1.0, 0.0, 1.0)
