"""Automatiske enhetstester for tensor-encoding og PyTorch AlphaZero-nettverket."""

import numpy as np
import torch

from sjakkbot.encoding import NUM_INPUT_PLANES, encode_state, encode_states
from sjakkbot.game import ACTION_SIZE, BLACK, BOARD_SIZE, GardnerState, uci_to_action
from sjakkbot.model import (
    AlphaZeroNet,
    compute_alphazero_loss,
    count_parameters,
    masked_policy_probs,
)


def test_encode_state_initial_position() -> None:
    state = GardnerState.initial()
    tensor = encode_state(state)

    assert tensor.shape == (NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert tensor.dtype == np.float32

    # Totalt 20 brikker på startbrettet (10 hvite + 10 sorte)
    assert tensor[:12].sum() == 20.0

    # Mine bønder (kanal 0) på rad 1 (a2..e2)
    assert np.all(tensor[0, 1, :] == 1.0)
    assert tensor[0].sum() == 5.0

    # Min konge (kanal 5) på e1 = (row=0, col=4)
    assert tensor[5, 0, 4] == 1.0
    assert tensor[5].sum() == 1.0

    # Motstanders bønder (kanal 6) på rad 3 (a4..e4)
    assert np.all(tensor[6, 3, :] == 1.0)
    assert tensor[6].sum() == 5.0

    # Motstanders konge (kanal 11) på e5 = (row=4, col=4)
    assert tensor[11, 4, 4] == 1.0
    assert tensor[11].sum() == 1.0

    # Repetisjon og klokker skal være 0 ved start
    assert tensor[12].sum() == 0.0
    assert tensor[13].sum() == 0.0
    assert tensor[14].sum() == 0.0


def test_encode_state_canonical_symmetry() -> None:
    """Startstillingen sett fra Hvit og fra Sort skal gi identiske input-tensorer."""
    white_state = GardnerState.initial()
    black_state = GardnerState(board=white_state.board, turn=BLACK)

    assert np.array_equal(encode_state(white_state), encode_state(black_state))


def test_encode_state_clocks_and_repetition() -> None:
    state = GardnerState.initial()
    # Spill to springertrekk frem og tilbake slik at startstillingen oppstår 2. gang
    state = state.step(uci_to_action("b1c3", state.turn))
    state = state.step(uci_to_action("b5a3", state.turn))
    state = state.step(uci_to_action("c3b1", state.turn))
    state = state.step(uci_to_action("a3b5", state.turn))

    tensor = encode_state(state)
    # Stillingen har nå oppstått 2 ganger -> repetisjonskanal (12) = 1.0
    assert np.all(tensor[12] == 1.0)
    # 4 springertrekk uten slag/bondetrekk -> halfmove_clock = 4, ply = 4
    assert np.allclose(tensor[13], 4 / state.max_halfmove_clock)
    assert np.allclose(tensor[14], 4 / state.max_plies)


def test_alphazero_net_forward_shapes_and_ranges() -> None:
    torch.manual_seed(0)
    model = AlphaZeroNet(num_res_blocks=2, num_channels=32)
    assert count_parameters(model) > 0

    # Test batch_size = 4 i treningsmodus
    x_batch = torch.randn(4, NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE)
    logits, values = model(x_batch)
    assert logits.shape == (4, ACTION_SIZE)
    assert values.shape == (4,)
    assert torch.all(values >= -1.0) and torch.all(values <= 1.0)

    # Test batch_size = 1 i eval-modus (skal beholde form (1,), ikke kollapse til skalar)
    model.eval()
    x_single = torch.randn(1, NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE)
    logits_1, value_1 = model(x_single)
    assert logits_1.shape == (1, ACTION_SIZE)
    assert value_1.shape == (1,)


def test_predict_masks_illegal_moves_and_preserves_mode() -> None:
    torch.manual_seed(1)
    model = AlphaZeroNet(num_res_blocks=2, num_channels=32)
    model.train()

    state = GardnerState.initial()
    probs, value = model.predict(state)

    # Modellen må være tilbake i train()-modus etter predict()
    assert model.training is True
    assert probs.shape == (ACTION_SIZE,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert -1.0 <= value <= 1.0

    legal_actions = set(state.get_legal_actions())
    for action_idx, prob in enumerate(probs):
        if action_idx in legal_actions:
            assert prob > 0.0
        else:
            assert prob == 0.0


def test_masked_policy_probs_handles_all_zero_mask() -> None:
    logits = torch.randn(2, ACTION_SIZE)
    mask = torch.zeros(2, ACTION_SIZE, dtype=torch.bool)
    mask[0, 10] = True
    mask[0, 20] = True
    # Rad 1 har ingen lovlige trekk (f.eks. terminal stilling)

    probs = masked_policy_probs(logits, mask)
    assert not torch.isnan(probs).any()
    assert torch.isclose(probs[0].sum(), torch.tensor(1.0))
    assert probs[1].sum().item() == 0.0


def test_model_can_overfit_small_batch() -> None:
    """Beviser at både policy-hodet og value-hodet faktisk kan lære via gradienter."""
    torch.manual_seed(42)
    s0 = GardnerState.initial()
    s1 = s0.step(uci_to_action("c2c3", s0.turn))
    s2 = s1.step(uci_to_action("b4c3", s1.turn))
    s3 = s2.step(uci_to_action("b2c3", s2.turn))
    states = [s0, s1, s2, s3]

    x = torch.from_numpy(encode_states(states))

    # Lag tydelige mål-fordelinger (ett valgt lovlig trekk per stilling) og mål-verdier
    target_policy = torch.zeros((len(states), ACTION_SIZE), dtype=torch.float32)
    for idx, st in enumerate(states):
        chosen_action = st.get_legal_actions()[0]
        target_policy[idx, chosen_action] = 1.0
    target_value = torch.tensor([1.0, -1.0, 0.0, 1.0], dtype=torch.float32)

    model = AlphaZeroNet(num_res_blocks=2, num_channels=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)

    model.train()
    initial_loss = None
    for _ in range(60):
        optimizer.zero_grad()
        logits, values = model(x)
        total_loss, value_loss, policy_loss = compute_alphazero_loss(
            logits, values, target_policy, target_value
        )
        if initial_loss is None:
            initial_loss = total_loss.item()
        total_loss.backward()
        optimizer.step()

    assert initial_loss is not None
    assert total_loss.item() < initial_loss * 0.15
    assert value_loss.item() < 0.05
    assert policy_loss.item() < 0.2
