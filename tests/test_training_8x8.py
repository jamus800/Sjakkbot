"""Ende-til-ende tester for 8x8-selvspill, fler-kjerne-arbeidere og 5x5 -> 8x8 Trainer."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from sjakkbot.encoding import NUM_INPUT_PLANES
from sjakkbot.mcts import MCTSConfig
from sjakkbot.model import AlphaZeroNet
from sjakkbot.selfplay import SelfPlayConfig, play_selfplay_games
from sjakkbot.train import TrainConfig, Trainer


def test_8x8_selfplay_single_and_multiworker() -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import ACTION_SIZE_8X8, BOARD_SIZE_8X8

    torch.manual_seed(0)
    model = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    mcts_cfg = MCTSConfig(num_simulations=4, dirichlet_alpha=0.3, use_amp=False)

    # 1. Enkel prosess (num_workers=1)
    sp_single = SelfPlayConfig(
        board_mode="8x8",
        num_games=2,
        parallel_games=2,
        num_workers=1,
        temp_threshold_ply=4,
        max_plies=12,
        max_halfmove_clock=100,
    )
    samples1, stats1 = play_selfplay_games(
        model=model,
        mcts_config=mcts_cfg,
        selfplay_config=sp_single,
        rng=np.random.default_rng(11),
    )
    assert stats1.num_games == 2
    assert len(samples1) >= 2
    assert samples1[0].state_tensor.shape == (NUM_INPUT_PLANES, BOARD_SIZE_8X8, BOARD_SIZE_8X8)
    assert samples1[0].policy.shape == (ACTION_SIZE_8X8,)
    assert np.isclose(samples1[0].policy.sum(), 1.0, atol=1e-5)

    # 2. Fler-kjerne (`spawn`, num_workers=2) + sparsom IPC-pakking
    sp_multi = SelfPlayConfig(
        board_mode="8x8",
        num_games=4,
        parallel_games=4,
        num_workers=2,
        temp_threshold_ply=4,
        max_plies=10,
        max_halfmove_clock=100,
    )
    samples2, stats2 = play_selfplay_games(
        model=model,
        mcts_config=mcts_cfg,
        selfplay_config=sp_multi,
        rng=np.random.default_rng(22),
    )
    assert stats2.num_games == 4
    assert stats2.white_wins + stats2.black_wins + stats2.draws == 4
    assert stats2.num_samples == len(samples2)
    assert len(samples2) >= 4
    for s in samples2[:10]:
        assert s.state_tensor.shape == (NUM_INPUT_PLANES, BOARD_SIZE_8X8, BOARD_SIZE_8X8)
        assert s.policy.shape == (ACTION_SIZE_8X8,)
        assert np.isclose(s.policy.sum(), 1.0, atol=1e-5)
        assert s.value in (-1.0, 0.0, 1.0)


def test_trainer_8x8_transfer_from_5x5_anchor_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import ACTION_SIZE_8X8, BOARD_SIZE_8X8, Chess8x8State

    # 1. Lag et kunstig 5x5-anker med skjevt verdihode og støy i utrente rokadekanaler (15..19)
    torch.manual_seed(3)
    src_model = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    with torch.no_grad():
        src_model.stem_conv.weight[:, 15:, :, :].fill_(0.5)
        src_model.value_fc2.bias.fill_(2.0)

    anchor_path = str(tmp_path / "anchor_5x5.pt")
    torch.save(
        {
            "iteration": 5,
            "total_games": 640,
            "model_config": src_model.get_config(),
            "model_state_dict": src_model.state_dict(),
            "source_board_mode": "5x5",
        },
        anchor_path,
    )

    ckpt_dir = str(tmp_path / "8x8_run")
    cfg = TrainConfig.for_8x8(
        checkpoint_dir=ckpt_dir,
        init_weights_path=anchor_path,
        games_per_iteration=2,
        parallel_games=2,
        num_workers=1,
        num_simulations=4,
        temp_threshold_ply=4,
        max_plies=14,
        replay_buffer_capacity=500,
        batch_size=8,
        train_steps_per_iteration=2,
        use_amp=False,
        eval_every=1,
        eval_games=2,
        eval_simulations=2,
        eval_max_plies=14,
        eval_opponents=("random", "material_1ply"),
        snapshot_every=1,
        seed=77,
    )

    # 2. Opprett 8x8-Trainer fra 5x5-ankeret -> verifiser overføring & kalibrering!
    trainer = Trainer.resume_or_create(cfg, device=torch.device("cpu"))
    assert trainer.iteration == 0
    assert trainer.buffer.state_shape == (NUM_INPUT_PLANES, BOARD_SIZE_8X8, BOARD_SIZE_8X8)
    assert trainer.buffer.action_size == ACTION_SIZE_8X8
    assert torch.allclose(
        trainer.model.stem_conv.weight[:, 15:, :, :],
        torch.zeros_like(trainer.model.stem_conv.weight[:, 15:, :, :]),
    )
    _, init_val = trainer.model.predict(Chess8x8State.initial())
    assert abs(init_val) < 1e-4

    # 3. Kjør iterasjon 1 og sjekk checkpoints + evaluering
    rec1 = trainer.run_iteration()
    assert trainer.iteration == 1
    assert rec1["board_mode"] == "8x8"
    assert rec1["eval"] is not None
    assert "Random" in rec1["eval"]
    assert "Materiell-1ply" in rec1["eval"]
    assert "Materiell-2ply" not in rec1["eval"]
    assert os.path.exists(os.path.join(ckpt_dir, "latest.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "replay_buffer.npz"))

    buf_len_1 = len(trainer.buffer)
    assert buf_len_1 > 0

    # 4. Gjenoppta (med init_weights_path fortsatt satt!) -> skal gjenoppta iter 1, IKKE starte på 0!
    resumed = Trainer.resume_or_create(cfg, device=torch.device("cpu"))
    assert resumed.iteration == 1
    assert len(resumed.buffer) == buf_len_1

    resumed.train(num_iterations=1)
    assert resumed.iteration == 2
    assert len(resumed.history) == 2


def test_minimax_4ply_8x8_finds_mate_in_two() -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import Chess8x8State
    from sjakkbot.evaluate import MinimaxMaterialAgent

    # Klassisk bakradsmatt med tårnoffer (unik tvungen matt i 2 = 3 halvtrekk):
    # Sort: Kg8, Pf7/Pg7/Ph7, Ra8. Hvit: Re2, Re1, Kg1.
    # 1. Re8+ (e2e8) Rxe8 2. Rxe8# — krever dybde >= 3 (2-ply ser bare tårntap!).
    state = Chess8x8State.from_fen("r5k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1")
    agent = MinimaxMaterialAgent(depth=4, time_limit_sec=2.0)
    assert agent.name == "Materiell-4ply"
    action = agent.select_action(state, np.random.default_rng(0))
    assert state.action_to_uci(action) == "e2e8"

