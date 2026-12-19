"""Automatiske enhetstester for 8x8-sjakk (`sjakkbot/chess8x8.py`) og 5x5->8x8 overføring."""

import numpy as np
import pytest
import torch

chess = pytest.importorskip("chess")

from sjakkbot.chess8x8 import (  # noqa: E402
    ACTION_SIZE_8X8,
    Chess8x8State,
    decode_chess_action,
    encode_chess_move,
)
from sjakkbot.evaluate import GreedyMaterialAgent, RandomAgent, play_match_vs_agent  # noqa: E402
from sjakkbot.game import BLACK, WHITE  # noqa: E402
from sjakkbot.mcts import MCTS, MCTSConfig  # noqa: E402
from sjakkbot.model import AlphaZeroNet, prepare_5x5_model_for_8x8  # noqa: E402


def test_initial_8x8_position_and_symmetry() -> None:
    state = Chess8x8State.initial()
    assert state.turn == WHITE
    assert len(state.get_legal_actions()) == 20
    assert len(state.get_legal_action_mask()) == ACTION_SIZE_8X8
    assert sum(state.get_legal_action_mask()) == 20

    tensor = state.to_tensor()
    assert tensor.shape == (20, 8, 8)
    assert tensor[:12].sum() == 32.0   # 16 hvite + 16 sorte brikker
    assert tensor[12:15].sum() == 0.0  # repetisjon og klokker = 0 ved start
    assert np.all(tensor[15:19] == 1.0)  # alle 4 rokaderettigheter på ved start
    assert tensor[19].sum() == 0.0       # ingen en passant ved start

    # Speilsymmetri: startstilling med Sort i trekket skal ha identisk tensor og actions!
    black_board = chess.Board()
    black_board.turn = chess.BLACK
    black_state = Chess8x8State(board=black_board)
    assert np.array_equal(state.to_tensor(), black_state.to_tensor())
    assert state.get_legal_actions() == black_state.get_legal_actions()
    assert state.uci_to_action("e2e4") == black_state.uci_to_action("e7e5")


def test_castling_en_passant_and_all_promotions() -> None:
    # 1. Rokade (kort og lang) for Hvit og Sort
    castle_state = Chess8x8State.from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    oo_action = castle_state.uci_to_action("e1g1")
    ooo_action = castle_state.uci_to_action("e1c1")
    assert oo_action in castle_state.get_legal_actions()
    assert ooo_action in castle_state.get_legal_actions()
    after_oo = castle_state.step(oo_action)
    assert after_oo.board.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
    assert after_oo.board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)
    # Etter rokade skal Hvit sine egne rokaderettigheter være borte (nå motstander for Sort -> kanal 17, 18)
    t_after = after_oo.to_tensor()
    assert np.all(t_after[15:17] == 1.0)  # Sort kan fortsatt rokere
    assert np.all(t_after[17:19] == 0.0)  # Hvit kan ikke lenger rokere

    # 2. En passant (både kanal 19 og selve trekket)
    ep_state = Chess8x8State.from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    ep_state = ep_state.step(ep_state.uci_to_action("e2e4"))
    # Nå er det Sort sin tur, og d4xe3 er lovlig en passant!
    ep_tensor = ep_state.to_tensor()
    assert ep_tensor[19].sum() == 1.0
    ep_action = ep_state.uci_to_action("d4e3")
    assert ep_action in ep_state.get_legal_actions()
    after_ep = ep_state.step(ep_action)
    assert after_ep.board.piece_at(chess.E4) is None  # Slått bonde borte!
    assert after_ep.board.piece_at(chess.E3) == chess.Piece(chess.PAWN, chess.BLACK)

    # 3. Alle 4 forvandlinger (Q, R, B, N) kodes og dekodes unikt
    promo_state = Chess8x8State.from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    for move in promo_state.board.legal_moves:
        action = encode_chess_move(move, promo_state.board.turn)
        decoded = decode_chess_action(action, promo_state.board)
        assert decoded == move
    for suffix in ("q", "r", "b", "n"):
        assert promo_state.uci_to_action(f"a7a8{suffix}") in promo_state.get_legal_actions()
        assert promo_state.uci_to_action(f"a7b8{suffix}") in promo_state.get_legal_actions()


def test_fools_mate_checkmate_detection() -> None:
    state = Chess8x8State.initial()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        state = state.step(state.uci_to_action(uci))
    assert state.is_terminal()
    assert state.get_termination_reason() == "checkmate"
    assert state.get_outcome_for_current_player() == -1.0
    assert state.get_winner() == BLACK


def test_mcts_and_alphazero_net_on_8x8() -> None:
    """Beviser at AlphaZeroNet + Batched MCTS + Evaluering fungerer sømløst på 8x8."""
    torch.manual_seed(0)
    model = AlphaZeroNet(num_res_blocks=1, num_channels=16)

    # Sentrering av value-bias på lik 8x8-startstilling skal gi verdi ~0.0
    prepare_5x5_model_for_8x8(model, calibration_states=[Chess8x8State.initial()])
    _, calibrated_val = model.predict(Chess8x8State.initial())
    assert abs(calibrated_val) < 1e-4

    # 8x8 matt i 1 (Hvit dronning på f7# eller tårn på a8#)
    mate_state = Chess8x8State.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    mcts = MCTS.from_model(
        model,
        config=MCTSConfig(num_simulations=80, c_puct=1.5, use_amp=False),
        rng=np.random.default_rng(0),
    )
    res = mcts.search(mate_state, add_noise=False)
    assert res.visit_probs.shape == (ACTION_SIZE_8X8,)
    assert np.isclose(res.visit_probs.sum(), 1.0, atol=1e-5)
    assert res.select_action(temperature=0.0) == mate_state.uci_to_action("a1a8")

    # Rask 2-partiers evaluering mot Random og Materiell-1ply på 8x8
    for opp in (RandomAgent(), GreedyMaterialAgent()):
        match_res = play_match_vs_agent(
            model=model,
            opponent=opp,
            num_games=2,
            mcts_config=MCTSConfig(num_simulations=4, use_amp=False),
            initial_state_fn=lambda: Chess8x8State.initial(max_plies=30),
            rng=np.random.default_rng(42),
        )
        assert match_res.total_games == 2
        assert 0.0 <= match_res.score <= 1.0
