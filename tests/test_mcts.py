"""Automatiske tester for Batched MCTS (sjakkbot/mcts.py).

Taktikktestene bruker en «blind» dummy-evaluator (som alltid svarer 0.0 i verdi
og lik sannsynlighet på alle lovlige trekk). Hvis MCTS likevel finner «matt i 1»
og unngår «matt i 1», beviser det at tre-søket, PUCT og fortegnsskiftet i
backpropagation er 100 % riktig!
"""

from typing import Sequence, Tuple

import numpy as np
import torch

from sjakkbot.game import (
    ACTION_SIZE,
    EMPTY,
    KING,
    NUM_SQUARES,
    PAWN,
    ROOK,
    WHITE,
    GardnerState,
    action_to_uci,
    str_to_square,
    uci_to_action,
)
from sjakkbot.mcts import MCTS, MCTSConfig
from sjakkbot.model import AlphaZeroNet


def _make_board(placements: dict[str, int]) -> tuple[int, ...]:
    board = [EMPTY] * NUM_SQUARES
    for sq_name, piece in placements.items():
        board[str_to_square(sq_name)] = piece
    return tuple(board)


def _uniform_evaluator(states: Sequence[GardnerState]) -> Tuple[np.ndarray, np.ndarray]:
    """Blind evaluator: gir uniform sannsynlighet til lovlige trekk og alltid verdi 0.0."""
    probs = np.zeros((len(states), ACTION_SIZE), dtype=np.float32)
    values = np.zeros((len(states),), dtype=np.float32)
    for i, st in enumerate(states):
        legal = st.get_legal_actions()
        if legal:
            probs[i, legal] = 1.0 / len(legal)
    return probs, values


def test_mcts_finds_mate_in_one() -> None:
    """Med blind evaluator må MCTS likevel oppdage unik sjakkmatt i 1 (b1b5#)."""
    board = _make_board({
        "e5": -KING,
        "a4": ROOK,
        "b1": ROOK,
        "e1": KING,
    })
    state = GardnerState(board=board, turn=WHITE)
    mate_action = uci_to_action("b1b5", WHITE)
    assert state.step(mate_action).get_termination_reason() == "checkmate"

    mcts = MCTS(
        evaluator=_uniform_evaluator,
        config=MCTSConfig(num_simulations=150, c_puct=1.5),
        rng=np.random.default_rng(0),
    )
    result = mcts.search(state, add_noise=False)

    best_action = result.select_action(temperature=0.0, rng=np.random.default_rng(0))
    assert best_action == mate_action
    assert result.root_value > 0.5
    assert result.visit_probs[mate_action] > 0.5


def test_mcts_avoids_blundering_mate_in_one() -> None:
    """Beviser at fortegnsskiftet over 2 halvtrekk fungerer: unngå a3a4 (som taper til b5b1#)."""
    board = _make_board({
        "e1": KING,
        "e2": PAWN,
        "a3": PAWN,
        "c2": -KING,
        "b5": -ROOK,
    })
    state = GardnerState(board=board, turn=WHITE)

    # Hvit har nøyaktig to lovlige trekk: a3a4 (blunder -> b5b1#) og e2e3 (redder kongen)
    legal_ucis = {action_to_uci(a, WHITE) for a in state.get_legal_actions()}
    assert legal_ucis == {"a3a4", "e2e3"}

    blunder_action = uci_to_action("a3a4", WHITE)
    safe_action = uci_to_action("e2e3", WHITE)
    after_blunder = state.step(blunder_action)
    assert after_blunder.step(uci_to_action("b5b1", after_blunder.turn)).get_termination_reason() == "checkmate"

    mcts = MCTS(
        evaluator=_uniform_evaluator,
        config=MCTSConfig(num_simulations=200, c_puct=1.5),
        rng=np.random.default_rng(1),
    )
    result = mcts.search(state, add_noise=False)

    best_action = result.select_action(temperature=0.0, rng=np.random.default_rng(1))
    assert best_action == safe_action
    assert result.visit_counts[safe_action] > result.visit_counts[blunder_action]


def test_batched_search_matches_single_search() -> None:
    """Parallelt batch-søk over flere stillinger skal gi eksakt samme resultat som enkelt-søk."""
    s0 = GardnerState.initial()
    s1 = s0.step(uci_to_action("c2c3", s0.turn))
    s2 = s1.step(uci_to_action("b4c3", s1.turn))
    s3 = s2.step(uci_to_action("b2c3", s2.turn))
    states = [s0, s1, s2, s3]

    cfg = MCTSConfig(num_simulations=40, c_puct=1.5)
    mcts_single = MCTS(evaluator=_uniform_evaluator, config=cfg)
    mcts_batch = MCTS(evaluator=_uniform_evaluator, config=cfg)

    single_results = [mcts_single.search(st, add_noise=False) for st in states]
    batch_results = mcts_batch.search_batch(states, add_noise=False)

    assert len(batch_results) == len(single_results)
    for res_s, res_b in zip(single_results, batch_results):
        assert res_b.visit_counts == res_s.visit_counts
        assert np.allclose(res_b.visit_probs, res_s.visit_probs)
        assert np.isclose(res_b.root_value, res_s.root_value)


def test_dirichlet_noise_and_temperature_selection() -> None:
    state = GardnerState.initial()
    cfg = MCTSConfig(num_simulations=50, dirichlet_alpha=0.5, dirichlet_epsilon=0.25)
    rng = np.random.default_rng(42)
    mcts = MCTS(evaluator=_uniform_evaluator, config=cfg, rng=rng)

    result = mcts.search(state, add_noise=True)
    legal_actions = set(state.get_legal_actions())

    assert sum(result.visit_counts.values()) == 50
    assert np.isclose(result.visit_probs.sum(), 1.0, atol=1e-5)
    assert set(result.visit_counts.keys()) == legal_actions

    # Temperatur 0 skal alltid velge et trekk med maks besøk
    greedy = result.select_action(temperature=0.0, rng=rng)
    assert greedy in legal_actions
    assert result.visit_counts[greedy] == max(result.visit_counts.values())

    # Temperatur 1 skal alltid trekke et gyldig trekk
    for _ in range(20):
        sampled = result.select_action(temperature=1.0, rng=rng)
        assert sampled in legal_actions


def test_mcts_integrates_with_alphazero_net() -> None:
    torch.manual_seed(0)
    model = AlphaZeroNet(num_res_blocks=2, num_channels=32)
    mcts = MCTS.from_model(
        model,
        config=MCTSConfig(num_simulations=25, c_puct=1.5, use_amp=False),
        rng=np.random.default_rng(7),
    )

    s0 = GardnerState.initial()
    s1 = s0.step(uci_to_action("d2d3", s0.turn))
    results = mcts.search_batch([s0, s1], add_noise=True)

    for st, res in zip([s0, s1], results):
        legal = set(st.get_legal_actions())
        assert np.isclose(res.visit_probs.sum(), 1.0, atol=1e-5)
        assert -1.0 <= res.root_value <= 1.0
        for a, p in enumerate(res.visit_probs):
            if a not in legal:
                assert p == 0.0
