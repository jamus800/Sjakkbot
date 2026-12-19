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


def test_mcts_tree_reuse_accumulates_visits_and_detaches_parent() -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import Chess8x8State
    from sjakkbot.mcts import MCTS

    torch.manual_seed(0)
    model = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    mcts = MCTS.from_model(model, config=MCTSConfig(num_simulations=10, use_amp=False))

    st1 = Chess8x8State.initial()
    res1 = mcts.search(st1, add_noise=False)
    assert res1.root_node is not None
    action = res1.select_action(temperature=0.0)
    child = res1.root_node.children[action]
    carried_visits = child.visit_count
    assert carried_visits >= 1

    st2 = st1.step(action)
    res2 = mcts.search(st2, add_noise=False, num_simulations=6, reuse_root=child)
    assert res2.root_node is child
    assert child.parent is None
    assert child.parent_action is None
    assert child.visit_count == carried_visits + 6


def test_playout_cap_late_weighting_and_buffer_compat(tmp_path: Path) -> None:
    pytest.importorskip("chess")
    from sjakkbot.chess8x8 import ACTION_SIZE_8X8, BOARD_SIZE_8X8
    from sjakkbot.model import compute_alphazero_loss
    from sjakkbot.replay_buffer import ReplayBuffer

    torch.manual_seed(4)
    model = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    mcts_cfg = MCTSConfig(num_simulations=6, dirichlet_alpha=0.3, use_amp=False)
    sp_cfg = SelfPlayConfig(
        board_mode="8x8",
        num_games=4,
        parallel_games=4,
        num_workers=2,
        temp_threshold_ply=4,
        max_plies=10,
        max_halfmove_clock=100,
        use_tree_reuse=True,
        full_search_prob=0.5,
        fast_simulations=2,
        value_weight_early=0.5,
        value_weight_late=1.5,
    )
    samples, stats = play_selfplay_games(
        model=model,
        mcts_config=mcts_cfg,
        selfplay_config=sp_cfg,
        rng=np.random.default_rng(123),
    )
    assert stats.num_games == 4
    assert stats.full_search_moves + stats.fast_search_moves == len(samples)
    assert all(s.policy_weight in (0.0, 1.0) for s in samples)
    assert all(0.5 - 1e-6 <= s.value_weight <= 1.5 + 1e-6 for s in samples)
    assert any(abs(s.value_weight - 0.5) < 1e-5 for s in samples)
    assert any(abs(s.value_weight - 1.5) < 1e-5 for s in samples)

    # Sjekk vektet loss: policy_weights == 0 skal gi eksakt 0.0 (ingen NaN)
    logits = torch.zeros((2, 5))
    v_pred = torch.tensor([0.0, 0.0])
    t_pol = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    t_val = torch.tensor([1.0, 0.0])
    tot, vl, pl = compute_alphazero_loss(
        logits,
        v_pred,
        t_pol,
        t_val,
        policy_weights=torch.tensor([0.0, 0.0]),
        value_weights=torch.tensor([0.5, 1.5]),
    )
    assert float(pl.item()) == 0.0
    assert np.isclose(float(vl.item()), (0.5 * 1.0 + 1.5 * 0.0) / 2.0, atol=1e-6)
    assert np.isclose(float(tot.item()), float(vl.item()), atol=1e-6)

    # Sjekk ReplayBuffer lagring + lasting + krymping (og bakoverkompatibilitet uten vekt-nøkler)
    buf = ReplayBuffer(
        capacity=50,
        state_shape=(NUM_INPUT_PLANES, BOARD_SIZE_8X8, BOARD_SIZE_8X8),
        action_size=ACTION_SIZE_8X8,
    )
    buf.extend(samples)
    buf_path = str(tmp_path / "buf_v2.npz")
    buf.save(buf_path)

    shrunk = ReplayBuffer.load(buf_path, capacity=10)
    assert len(shrunk) == 10
    _, _, _, pw_b, vw_b = shrunk.sample_batch(6, rng=np.random.default_rng(1), return_weights=True)
    assert pw_b.shape == (6,) and vw_b.shape == (6,)

    # Simuler eldre v1 .npz uten policy_weights/value_weights
    legacy_path = str(tmp_path / "buf_v1_legacy.npz")
    with np.load(buf_path, allow_pickle=False) as orig:
        keep_keys = {k: orig[k] for k in orig.files if k not in ("policy_weights", "value_weights")}
    np.savez_compressed(legacy_path, **keep_keys)
    loaded_legacy = ReplayBuffer.load(legacy_path, capacity=10)
    _, _, _, pw_leg, vw_leg = loaded_legacy.sample_batch(4, rng=np.random.default_rng(2), return_weights=True)
    assert np.allclose(pw_leg, 1.0)
    assert np.allclose(vw_leg, 1.0)


