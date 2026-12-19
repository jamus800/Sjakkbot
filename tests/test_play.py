"""Tester for grafisk brettvisning og trekk-parsing i sjakkbot/play.py."""

import pytest

from sjakkbot.game import WHITE, GardnerState
from sjakkbot.play import format_action, parse_human_move, render_5x5_svg, render_state_svg


def test_render_5x5_svg_and_parse_moves() -> None:
    state = GardnerState.initial()
    svg = render_5x5_svg(state)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "a" in svg and "e" in svg

    action = parse_human_move(state, "b2b3")
    assert format_action(state, action) == "b2b3"

    with pytest.raises(ValueError):
        parse_human_move(state, "a1a5")  # Ulovlig i startstillingen


def test_render_8x8_svg_and_san_or_uci_parsing() -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import Chess8x8State

    state = Chess8x8State.initial()
    svg = render_state_svg(state, human_color=WHITE)
    assert "<svg" in svg and "</svg>" in svg

    # Skal støtte både UCI ('e2e4') og standard sjakknotasjon ('e4', 'Nf3')
    assert parse_human_move(state, "e2e4") == parse_human_move(state, "e4")
    assert parse_human_move(state, "g1f3") == parse_human_move(state, "Nf3")
