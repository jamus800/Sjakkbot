"""Ende-til-ende tester for Milepæl 4 (ReplayBuffer, Self-Play, Evaluering og Trainer)."""

import os
from pathlib import Path

import numpy as np
import torch

from sjakkbot.encoding import NUM_INPUT_PLANES
from sjakkbot.evaluate import (
    GreedyMaterialAgent,
    MinimaxMaterialAgent,
    RandomAgent,
    play_match_vs_agent,
    play_model_arena,
)
from sjakkbot.game import (
    ACTION_SIZE,
    BOARD_SIZE,
    EMPTY,
    KING,
    NUM_SQUARES,
    PAWN,
    ROOK,
    WHITE,
    GardnerState,
    str_to_square,
    uci_to_action,
)
from sjakkbot.mcts import MCTSConfig
from sjakkbot.model import AlphaZeroNet
from sjakkbot.replay_buffer import ReplayBuffer, TrainingSample
from sjakkbot.selfplay import SelfPlayConfig, play_selfplay_games
from sjakkbot.train import TrainConfig, Trainer, load_model_from_checkpoint


def _make_board(placements: dict[str, int]) -> tuple[int, ...]:
    b = [EMPTY] * NUM_SQUARES
    for sq, piece in placements.items():
        b[str_to_square(sq)] = piece
    return tuple(b)


def test_replay_buffer_add_sample_wrap_and_save_load(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=5, state_shape=(NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), action_size=ACTION_SIZE)
    rng = np.random.default_rng(0)

    # Legg inn 8 prøver i et buffer med plass til 5 (skal overskrive de 3 eldste)
    for i in range(8):
        st = np.full((NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), float(i), dtype=np.float32)
        pol = np.zeros(ACTION_SIZE, dtype=np.float32)
        pol[i] = 0.7
        pol[i + 10] = 0.3
        buf.add(TrainingSample(state_tensor=st, policy=pol, value=1.0 if i % 2 == 0 else -1.0))

    assert len(buf) == 5

    states, policies, values = buf.sample_batch(4, rng=rng)
    assert states.shape == (4, NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert policies.shape == (4, ACTION_SIZE)
    assert values.shape == (4,)
    assert np.allclose(policies.sum(axis=1), 1.0, atol=1e-5)

    # Lagre og last inn fra disk -> skal være identisk
    save_path = str(tmp_path / "buffer.npz")
    buf.save(save_path)
    assert os.path.exists(save_path)

    loaded = ReplayBuffer.load(save_path)
    assert len(loaded) == 5
    s1, p1, v1 = buf.sample_batch(5, rng=np.random.default_rng(99))
    s2, p2, v2 = loaded.sample_batch(5, rng=np.random.default_rng(99))
    assert np.array_equal(s1, s2)
    assert np.allclose(p1, p2)
    assert np.array_equal(v1, v2)

    # Test nedskalering av kapasitet ved lasting
    shrunk = ReplayBuffer.load(save_path, capacity=3)
    assert len(shrunk) == 3


def test_selfplay_generates_valid_samples_and_stats() -> None:
    torch.manual_seed(0)
    model = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    mcts_cfg = MCTSConfig(num_simulations=6, use_amp=False)
    sp_cfg = SelfPlayConfig(num_games=4, parallel_games=2, temp_threshold_ply=4, max_plies=30)

    samples, stats = play_selfplay_games(
        model=model,
        mcts_config=mcts_cfg,
        selfplay_config=sp_cfg,
        rng=np.random.default_rng(7),
    )

    assert stats.num_games == 4
    assert stats.white_wins + stats.black_wins + stats.draws == 4
    assert stats.num_samples == len(samples)
    assert len(samples) >= 4

    for sample in samples[:20]:
        assert sample.state_tensor.shape == (NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE)
        assert sample.policy.shape == (ACTION_SIZE,)
        assert np.isclose(sample.policy.sum(), 1.0, atol=1e-5)
        assert sample.value in (-1.0, 0.0, 1.0)


def test_material_agents_tactical_sanity() -> None:
    rng = np.random.default_rng(0)

    # 1. Begge materiell-boter skal finne unik sjakkmatt i 1 (b1b5#)
    mate_state = GardnerState(
        board=_make_board({"e5": -KING, "a4": ROOK, "b1": ROOK, "e1": KING}),
        turn=WHITE,
    )
    mate_action = uci_to_action("b1b5", WHITE)
    assert GreedyMaterialAgent().select_action(mate_state, rng) == mate_action
    assert MinimaxMaterialAgent().select_action(mate_state, rng) == mate_action

    # 2. 2-ply Minimax-boten skal unngå å la seg bli satt matt i 1 (velg e2e3, IKKE a3a4)
    save_state = GardnerState(
        board=_make_board({"e1": KING, "e2": PAWN, "a3": PAWN, "c2": -KING, "b5": -ROOK}),
        turn=WHITE,
    )
    assert MinimaxMaterialAgent().select_action(save_state, rng) == uci_to_action("e2e3", WHITE)


def test_evaluate_match_and_model_arena() -> None:
    torch.manual_seed(1)
    model_a = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    model_b = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    cfg = MCTSConfig(num_simulations=4, use_amp=False)

    res_random = play_match_vs_agent(
        model=model_a,
        opponent=RandomAgent(),
        num_games=4,
        mcts_config=cfg,
        rng=np.random.default_rng(11),
    )
    assert res_random.total_games == 4
    assert 0.0 <= res_random.score <= 1.0

    res_arena = play_model_arena(
        challenger=model_a,
        baseline=model_b,
        num_games=4,
        mcts_config=cfg,
        rng=np.random.default_rng(22),
    )
    assert res_arena.total_games == 4
    assert 0.0 <= res_arena.score <= 1.0


def test_trainer_iteration_checkpoint_and_resume(tmp_path: Path) -> None:
    ckpt_dir = str(tmp_path / "run_test")
    cfg = TrainConfig(
        games_per_iteration=4,
        parallel_games=2,
        num_simulations=4,
        temp_threshold_ply=4,
        max_plies=24,
        replay_buffer_capacity=500,
        batch_size=8,
        train_steps_per_iteration=3,
        learning_rate=1e-3,
        use_amp=False,
        eval_every=1,
        eval_games=2,
        eval_simulations=4,
        checkpoint_dir=ckpt_dir,
        snapshot_every=1,
        seed=123,
    )
    small_model_kwargs = {"num_res_blocks": 1, "num_channels": 16}

    # Iterasjon 1 fra scratch
    trainer = Trainer.resume_or_create(cfg, model_kwargs=small_model_kwargs, device=torch.device("cpu"))
    rec1 = trainer.run_iteration()
    assert trainer.iteration == 1
    assert rec1["eval"] is not None
    assert "Random" in rec1["eval"]
    assert "Materiell-1ply" in rec1["eval"]
    assert "Materiell-2ply" in rec1["eval"]

    assert os.path.exists(os.path.join(ckpt_dir, "latest.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "iter_0001.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "replay_buffer.npz"))
    assert os.path.exists(os.path.join(ckpt_dir, "history.json"))

    buf_size_after_1 = len(trainer.buffer)
    assert buf_size_after_1 > 0

    # Gjenoppta fra disk og kjør iterasjon 2
    resumed = Trainer.resume_or_create(cfg, device=torch.device("cpu"))
    assert resumed.iteration == 1
    assert len(resumed.buffer) == buf_size_after_1
    assert len(resumed.history) == 1

    resumed.train(num_iterations=1)
    assert resumed.iteration == 2
    assert len(resumed.history) == 2
    assert len(resumed.buffer) >= buf_size_after_1

    # Verifiser at enkeltmodell kan lastes rett fra snapshot for spilling/Arena
    loaded_model = load_model_from_checkpoint(os.path.join(ckpt_dir, "latest.pt"), device=torch.device("cpu"))
    probs, val = loaded_model.predict(GardnerState.initial())
    assert probs.shape == (ACTION_SIZE,)
    assert -1.0 <= val <= 1.0
