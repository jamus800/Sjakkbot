"""Tester for det klikkbare ipywidgets-sjakkbrettet i sjakkbot/play.py."""

import pytest
import torch

from sjakkbot.game import WHITE, GardnerState
from sjakkbot.model import AlphaZeroNet
from sjakkbot.play import (
    InteractiveChessBoard,
    format_action,
    parse_human_move,
    render_5x5_svg,
    render_state_svg,
)


def test_render_5x5_svg_and_parse_moves() -> None:
    state = GardnerState.initial()
    svg = render_5x5_svg(state)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "a" in svg and "e" in svg

    action = parse_human_move(state, "b2b3")
    assert format_action(state, action) == "b2b3"

    with pytest.raises(ValueError):
        parse_human_move(state, "a1a5")


def test_render_8x8_svg_and_san_or_uci_parsing() -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import Chess8x8State

    state = Chess8x8State.initial()
    svg = render_state_svg(state, human_color=WHITE)
    assert "<svg" in svg and "</svg>" in svg
    assert parse_human_move(state, "e2e4") == parse_human_move(state, "e4")
    assert parse_human_move(state, "g1f3") == parse_human_move(state, "Nf3")


def test_interactive_ipywidgets_board_click_move_hint_undo() -> None:
    pytest.importorskip("ipywidgets")
    pytest.importorskip("chess")

    torch.manual_seed(0)
    small_model = AlphaZeroNet(num_res_blocks=1, num_channels=16)

    # Test 8x8 klikk-for-å-flytte: klikk e2 (12), deretter e4 (28)
    b8 = InteractiveChessBoard(small_model, board_mode="8x8", human_side="white", num_simulations=4)
    assert b8.board_size == 8
    b8.click_square(12)
    assert b8.selected_sq == 12
    b8.click_square(28)
    assert len(b8.move_history) == 2
    assert b8.move_history[0] == "e2e4"
    assert b8.white_eval is not None

    b8.do_hint()
    assert len(b8.hint_squares) == 2

    b8.do_undo()
    assert len(b8.move_history) == 0

    # Test 5x5 klikk-for-å-flytte: klikk b2 (6), deretter b3 (11)
    b5 = InteractiveChessBoard(small_model, board_mode="5x5", human_side="white", num_simulations=4)
    assert b5.board_size == 5
    b5.click_square(6)
    b5.click_square(11)
    assert len(b5.move_history) == 2
    assert b5.move_history[0] == "b2b3"
