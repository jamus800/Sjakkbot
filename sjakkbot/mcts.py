"""Batched Monte Carlo Tree Search (MCTS) for AlphaZero.

Hvordan MCTS fungerer (4 steg per simulering):
1. **Utvalg (Selection / PUCT):** Start i roten og velg barn med høyest score:
       score(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
   - `Q(s, a)` er gjennomsnittlig verdi vi har sett når vi tok trekk `a`
     (utnyttelse — velg trekk som har vist seg gode).
   - `P(s, a) * sqrt(N) / (1 + N_child)` prioriterer lovende trekk fra det
     nevrale nettverket som vi ikke har undersøkt nok enda (utforskning).
2. **Utvidelse (Expansion):** Når vi når en uutforsket bladnode (som ikke er
   matt/remis), spør vi det nevrale nettverket om `(policy, value)` og
   oppretter barn for alle lovlige trekk.
3. **Evaluering (Evaluation):** Hvis bladnoden er avsluttet (sjakkmatt/remis),
   bruker vi den eksakte spillfasiten (-1 eller 0) i stedet for nettverket.
4. **Tilbakekobling (Backpropagation):** Send verdien opp til roten og **snu
   fortegnet (`v = -v`) for hvert steg**, fordi motstanderens gevinst er mitt tap!

Hvorfor `search_batch`?
- På Tesla T4 GPU er `Batch = 64..256` mellom 45x og 150x raskere enn `Batch = 1`!
- I `search_batch` kjører vi MCTS på mange parallelle partier i takt: alle trærne
  går ned til hver sin bladnode, samler alle bladnodene i én felles GPU-batch,
  og oppdaterer hvert tre helt eksakt uten virtual-loss-approksimasjoner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sjakkbot.game import ACTION_SIZE, GardnerState

# En evaluator tar en batch med stillinger og returnerer (policy_probs[B, A], values[B])
Evaluator = Callable[[Sequence[GardnerState]], Tuple[np.ndarray, np.ndarray]]


@dataclass
class MCTSConfig:
    """Innstillinger for MCTS-søket."""

    num_simulations: int = 100
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.5      # ~10 / snitt antall lovlige trekk på 5x5 (~0.3 for 8x8)
    dirichlet_epsilon: float = 0.25   # 25 % utforskningsstøy i roten under selvspill
    use_amp: bool = True              # FP16 Tensor Cores på CUDA GPU ved store batcher


class MCTSNode:
    """Én node (stilling) i MCTS-søketreet.

    Fortegnskonvensjon (svært viktig!):
    - `value_sum` og `q_value` lagres ALLTID sett fra perspektivet til spilleren
      som er I TREKKET i denne noden (`self.state.turn`).
    - Når en forelder vurderer å gå til `child`, er verdien sett fra forelderen
      derfor `-child.q_value` (motstanderens tap er min gevinst!).
    """

    __slots__ = (
        "state",
        "parent",
        "parent_action",
        "prior",
        "visit_count",
        "value_sum",
        "children",
        "is_expanded",
    )

    def __init__(
        self,
        state: Optional[GardnerState],
        parent: Optional["MCTSNode"] = None,
        parent_action: Optional[int] = None,
        prior: float = 1.0,
    ) -> None:
        self.state: Optional[GardnerState] = state
        self.parent: Optional[MCTSNode] = parent
        self.parent_action: Optional[int] = parent_action
        self.prior: float = prior
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[int, MCTSNode] = {}
        self.is_expanded: bool = False

    @property
    def q_value(self) -> float:
        """Gjennomsnittlig verdi sett fra spilleren i trekket i denne noden."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expand(self, policy_probs: np.ndarray) -> None:
        """Oppretter barnenoder for alle lovlige trekk (lat: `child.state` lages først ved besøk)."""
        assert self.state is not None
        legal_actions = self.state.get_legal_actions()
        if not legal_actions:
            self.is_expanded = True
            return

        raw_priors = [max(0.0, float(policy_probs[a])) for a in legal_actions]
        prior_sum = sum(raw_priors)
        if prior_sum > 0.0:
            norm_priors = [p / prior_sum for p in raw_priors]
        else:
            uniform = 1.0 / len(legal_actions)
            norm_priors = [uniform] * len(legal_actions)

        self.children = {
            action: MCTSNode(state=None, parent=self, parent_action=action, prior=prior)
            for action, prior in zip(legal_actions, norm_priors)
        }
        self.is_expanded = True


@dataclass
class MCTSResult:
    """Resultatet av et MCTS-søk fra én stilling."""

    visit_counts: Dict[int, int]
    visit_probs: np.ndarray              # Normalisert besøksfordeling π til trening
    root_value: float                    # Estimert stillingsverdi i [-1, +1] for spilleren i trekket
    root_node: Optional[MCTSNode] = None # Brukes til MCTS Tree Reuse mellom trekk i selvspill

    def select_action(
        self,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """Velger et trekk basert på besøkstallene og temperatur `tau`.

        - `temperature == 0.0`: Velger alltid trekket med flest besøk (beste spill).
        - `temperature == 1.0`: Trekker proporsjonalt med besøkstallene (variasjon i åpningen).
        """
        if not self.visit_counts:
            raise ValueError("MCTSResult har ingen lovlige trekk å velge mellom.")

        gen = rng if rng is not None else np.random.default_rng()
        actions = list(self.visit_counts.keys())
        counts = np.array([self.visit_counts[a] for a in actions], dtype=np.float64)

        if counts.sum() <= 0:
            return int(actions[int(gen.integers(len(actions)))])

        if temperature <= 1e-6:
            max_count = counts.max()
            best_indices = np.flatnonzero(counts == max_count)
            chosen_idx = int(best_indices[int(gen.integers(len(best_indices)))])
            return int(actions[chosen_idx])

        # Beregn N(a)^(1/tau) i log-rom for å unngå numerisk overflow
        visited_mask = counts > 0
        visited_actions = [actions[i] for i in np.flatnonzero(visited_mask)]
        log_weights = np.log(counts[visited_mask]) / temperature
        log_weights -= log_weights.max()
        weights = np.exp(log_weights)
        probs = weights / weights.sum()
        chosen_idx = int(gen.choice(len(visited_actions), p=probs))
        return int(visited_actions[chosen_idx])


def _select_child(node: MCTSNode, c_puct: float) -> MCTSNode:
    """Velger barnet med høyest PUCT-score sett fra `node` sin spiller."""
    sqrt_parent_visits = math.sqrt(max(1, node.visit_count))
    best_score = -float("inf")
    best_child: Optional[MCTSNode] = None

    for child in node.children.values():
        # Sett fra `node` er verdien av barnet `-child.q_value` (null hvis ubesøkt)
        q_from_parent = -child.q_value if child.visit_count > 0 else 0.0
        u_score = c_puct * child.prior * sqrt_parent_visits / (1 + child.visit_count)
        score = q_from_parent + u_score
        if score > best_score:
            best_score = score
            best_child = child

    assert best_child is not None
    return best_child


def _backpropagate(leaf: MCTSNode, leaf_value: float) -> None:
    """Oppdaterer besøkstall og verdisum opp til roten, med fortegnsskift per nivå."""
    node: Optional[MCTSNode] = leaf
    value = leaf_value
    while node is not None:
        node.visit_count += 1
        node.value_sum += value
        value = -value
        node = node.parent


def _add_dirichlet_noise(
    root: MCTSNode,
    alpha: float,
    epsilon: float,
    rng: np.random.Generator,
) -> None:
    """Blander Dirichlet-støy inn i rotens priors for variert utforskning under selvspill."""
    if not root.children or epsilon <= 0.0:
        return
    children = list(root.children.values())
    noise = rng.dirichlet([alpha] * len(children))
    for child, n_val in zip(children, noise):
        child.prior = (1.0 - epsilon) * child.prior + epsilon * float(n_val)


class MCTS:
    """AlphaZero Monte Carlo Tree Search med støtte for både enkelt- og batch-søk."""

    def __init__(
        self,
        evaluator: Evaluator,
        config: Optional[MCTSConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config if config is not None else MCTSConfig()
        self.rng = rng if rng is not None else np.random.default_rng()

    @classmethod
    def from_model(
        cls,
        model: object,
        config: Optional[MCTSConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "MCTS":
        """Hjelpemetode for å koble MCTS direkte til en `AlphaZeroNet`-instans."""
        cfg = config if config is not None else MCTSConfig()

        def _eval_batch(states: Sequence[GardnerState]) -> Tuple[np.ndarray, np.ndarray]:
            return model.predict_batch(states, use_amp=cfg.use_amp)  # type: ignore[attr-defined]

        return cls(evaluator=_eval_batch, config=cfg, rng=rng)

    def search(
        self,
        state: GardnerState,
        add_noise: bool = False,
        num_simulations: Optional[int] = None,
        reuse_root: Optional[MCTSNode] = None,
    ) -> MCTSResult:
        """Kjører MCTS på én stilling (valgfritt med gjenbrukt søketre og egen dybde)."""
        reuse_list = [reuse_root] if reuse_root is not None else None
        return self.search_batch(
            [state],
            add_noise=add_noise,
            num_simulations=num_simulations,
            reuse_roots=reuse_list,
        )[0]

    def search_batch(
        self,
        states: Sequence[GardnerState],
        add_noise: bool = False,
        num_simulations: Optional[int] = None,
        reuse_roots: Optional[Sequence[Optional[MCTSNode]]] = None,
    ) -> List[MCTSResult]:
        """Kjører uavhengige MCTS-søk på mange stillinger parallelt med samlet GPU-batching.

        Støtter:
        - `num_simulations`: overstyrer antall simuleringer for akkurat denne batchen
          (brukes av KataGos Playout Cap Randomization).
        - `reuse_roots`: gjenbruker eksisterende undertrær fra forrige trekk (Tree Reuse)
          slik at allerede utførte simuleringer ikke går tapt!
        """
        if not states:
            return []

        for st in states:
            if st.is_terminal():
                raise ValueError(
                    f"Kan ikke kjøre MCTS på en avsluttet stilling ({st.get_termination_reason()})."
                )

        # 1. Opprett eller gjenbruk røtter (kutt forelder-peker for å frigjøre gammelt tre fra RAM)
        roots: List[MCTSNode] = []
        if reuse_roots is not None:
            if len(reuse_roots) != len(states):
                raise ValueError("reuse_roots må ha eksakt samme lengde som states.")
            for st, r_node in zip(states, reuse_roots):
                if r_node is not None:
                    r_node.parent = None
                    r_node.parent_action = None
                    r_node.state = st
                    roots.append(r_node)
                else:
                    roots.append(MCTSNode(state=st))
        else:
            roots = [MCTSNode(state=st) for st in states]

        # Utvid kun røtter som ikke allerede er utvidet (sparer GPU-kall ved Tree Reuse!)
        unexpanded = [r for r in roots if not r.is_expanded]
        if unexpanded:
            unexpanded_states = [r.state for r in unexpanded]
            root_probs_batch, root_values_batch = self.evaluator(unexpanded_states)  # type: ignore[arg-type]
            for root, probs, val in zip(unexpanded, root_probs_batch, root_values_batch):
                root.expand(probs)
                root.visit_count = 1
                root.value_sum = float(val)

        if add_noise:
            for root in roots:
                _add_dirichlet_noise(
                    root,
                    alpha=self.config.dirichlet_alpha,
                    epsilon=self.config.dirichlet_epsilon,
                    rng=self.rng,
                )

        # 2. Kjør `sims` simuleringer i takt over alle røttene
        sims = self.config.num_simulations if num_simulations is None else int(num_simulations)
        c_puct = self.config.c_puct
        for _ in range(sims):
            leaves_to_eval: List[MCTSNode] = []
            states_to_eval: List[GardnerState] = []

            for root in roots:
                node = root
                # Selection: gå nedover treet langs høyeste PUCT-score
                while node.is_expanded and node.children:
                    node = _select_child(node, c_puct)
                    if node.state is None:
                        assert node.parent is not None and node.parent.state is not None
                        assert node.parent_action is not None
                        node.state = node.parent.state.step(node.parent_action)

                assert node.state is not None
                if node.state.is_terminal():
                    outcome = node.state.get_outcome_for_current_player()
                    assert outcome is not None
                    _backpropagate(node, float(outcome))
                else:
                    leaves_to_eval.append(node)
                    states_to_eval.append(node.state)

            # Evaluer alle ikke-terminale bladnoder samtidig på GPU!
            if leaves_to_eval:
                probs_batch, values_batch = self.evaluator(states_to_eval)
                for leaf, probs, val in zip(leaves_to_eval, probs_batch, values_batch):
                    leaf.expand(probs)
                    _backpropagate(leaf, float(val))

        # 3. Samle besøkstall og treningspolicy π for hver rot (støtter både 5x5 og 8x8!)
        results: List[MCTSResult] = []
        for root in roots:
            assert root.state is not None
            action_size = getattr(root.state, "action_size", ACTION_SIZE)
            visit_counts = {action: child.visit_count for action, child in root.children.items()}
            visit_probs = np.zeros(action_size, dtype=np.float32)
            total_visits = sum(visit_counts.values())
            if total_visits > 0:
                for action, count in visit_counts.items():
                    visit_probs[action] = count / total_visits
            results.append(
                MCTSResult(
                    visit_counts=visit_counts,
                    visit_probs=visit_probs,
                    root_value=root.q_value,
                    root_node=root,
                )
            )
        return results
