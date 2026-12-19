"""Tester for det nettleser-baserte drag-and-drop sjakkbrettet i sjakkbot/play.py."""

import json
import urllib.request

import pytest
import torch

from sjakkbot.game import WHITE, GardnerState
from sjakkbot.model import AlphaZeroNet
from sjakkbot.play import (
    ChessGameSession,
    ChessWebApp,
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


def test_chess_game_session_and_http_api() -> None:
    pytest.importorskip("chess")

    torch.manual_seed(0)
    small_model = AlphaZeroNet(num_res_blocks=1, num_channels=16)

    session = ChessGameSession(
        model=small_model,
        board_mode="8x8",
        human_side="white",
        num_simulations=4,
        calibrate_8x8=True,
    )
    app = ChessWebApp(session=session, use_tunnel=False)
    try:
        # 1. Hent HTML-siden
        with urllib.request.urlopen(f"{app.local_url}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "AlphaZero Sjakkbot" in html

        # 2. Hent startstilling (8x8)
        with urllib.request.urlopen(f"{app.local_url}/api/state") as resp:
            snap = json.loads(resp.read().decode("utf-8"))
        assert snap["board_size"] == 8
        assert len(snap["pieces"]) == 64
        assert snap["bot_turn"] is False
        assert "12" in snap["legal_moves"]  # e2

        def post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{app.local_url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode("utf-8"))

        # 3. Spill e2 -> e4 (12 -> 28), deretter la boten svare
        snap = post("/api/move", {"from_sq": 12, "to_sq": 28})
        assert snap["moves"] == ["e2e4"]
        assert snap["bot_turn"] is True

        snap = post("/api/bot_move", {})
        assert len(snap["moves"]) == 2
        assert snap["bot_turn"] is False
        assert snap["eval"] is not None
        assert len(snap["top_moves"]) >= 1

        # 4. Tips og Angre
        snap = post("/api/hint", {})
        assert len(snap["hint"]) == 2

        snap = post("/api/undo", {})
        assert snap["moves"] == []

        # 5. Bytt direkte til 5x5 og spill b2 -> b3 (6 -> 11)
        snap = post("/api/reset", {"mode": "5x5"})
        assert snap["board_size"] == 5
        assert len(snap["pieces"]) == 25
        snap = post("/api/move", {"from_sq": 6, "to_sq": 11})
        assert snap["moves"] == ["b2b3"]
    finally:
        app.stop()
