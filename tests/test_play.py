"""Tester for dra-og-slipp-sjakkbrettet og hjelpefunksjoner i sjakkbot/play.py."""

import pytest
import torch

from sjakkbot.game import WHITE, GardnerState
from sjakkbot.model import AlphaZeroNet
from sjakkbot.play import (
    create_chess_widget,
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


def test_chess_widget_drag_move_hint_undo_and_reset() -> None:
    pytest.importorskip("anywidget")
    pytest.importorskip("chess")

    torch.manual_seed(0)
    small_model = AlphaZeroNet(num_res_blocks=1, num_channels=16)

    # Test 8x8 dra-og-slipp widget: e2 (12) -> e4 (28)
    w8 = create_chess_widget(small_model, board_mode="8x8", human_side="white", num_simulations=4)
    assert w8.board_size == 8
    assert len(w8.pieces) == 64
    assert 28 in w8.legal_moves["12"]

    # Simuler at brukeren drar e2 -> e4 -> boten svarer umiddelbart (2 trekk totalt)
    w8._handle_frontend_msg(w8, {"type": "move", "from": 12, "to": 28}, None)
    assert len(w8.move_history) == 2
    assert w8.move_history[0] == "e2e4"
    assert w8.has_eval is True
    assert len(w8.top_moves) >= 1

    # Test hint, undo og reset
    w8._handle_frontend_msg(w8, {"type": "hint"}, None)
    assert len(w8.hint_move) == 2

    w8._handle_frontend_msg(w8, {"type": "undo"}, None)
    assert len(w8.move_history) == 0

    # Test 5x5 widget også: b2 (6) -> b3 (11)
    w5 = create_chess_widget(small_model, board_mode="5x5", human_side="white", num_simulations=4)
    assert w5.board_size == 5
    assert len(w5.pieces) == 25
    assert 11 in w5.legal_moves["6"]
    w5._handle_frontend_msg(w5, {"type": "move", "from": 6, "to": 11}, None)
    assert len(w5.move_history) == 2
    assert w5.move_history[0] == "b2b3"
