# Sjakkbot — AlphaZero fra bunnen av (5×5 → 8×8)

Et læringsprosjekt for å bygge en egen AlphaZero-inspirert sjakk-AI som lærer utelukkende gjennom selvspill (self-play).

Vi starter med **5×5-sjakk (Gardner's Minichess)** for å raskt se at verdifunksjonen, trekkvalget (policy) og MCTS faktisk lærer, før vi senere kan skalere opp til full 8×8-sjakk.

## Læringsplan / Milepæler

1. **Milepæl 1 — Oppsett & 5×5-sjakkmotor:** GitHub + Colab GPU-flyt og fullstendige regler for 5×5-sjakk (`sjakkbot/game.py`).
2. **Milepæl 2 — Nevralt nettverk (PyTorch):** Oversette sjakkbrettet til tall (tensorer) og bygge et ResNet med *policy-hode* og *value-hode*.
3. **Milepæl 3 — MCTS (Monte Carlo Tree Search):** «Tenkemotoren» som kombinerer søketreet med nettverket.
4. **Milepæl 4 — Selvspill & trening på Colab GPU:** Treningsløkke, replay buffer, lagring til Google Drive og evaluering mot tidligere versjoner.
5. **Milepæl 5 — Spill mot din egen bot & videre skalering:** Interaktiv spilling og eventuell oppskalering til 8×8-sjakk.

## Prosjektstruktur

- `sjakkbot/` — All Python-kode for spillet og AI-en.
  - `game.py` — 5×5 Gardner-sjakk med lovlige trekk, kanonisk perspektiv og AlphaZeros 73-plans trekk-koding.
  - `chess8x8.py` — Full 8×8-sjakk (`python-chess`) med eksakt samme 20-kanals & 73-plans format for direkte 5×5 → 8×8 vektoverføring.
  - `encoding.py` — Oversetter brettet til en 20-kanals tensor (felles for 5×5 og 8×8).
  - `model.py` — Brettstørrelse-uavhengig AlphaZero ResNet (~2,56M parametere, 8 blokker × 128 kanaler) som kan overføres direkte fra 5×5 til 8×8.
  - `mcts.py` — Batched Monte Carlo Tree Search (PUCT, Dirichlet-støy, lat barn-generering og parallell GPU-batching).
  - `replay_buffer.py` — Minneeffektivt ringbuffer med sparsom policy-lagring (`.npz`).
  - `selfplay.py` — Parallell selvspill-motor med temperatur-skjema.
  - `evaluate.py` — Evaluering mot `Random`, `Materiell-1ply`, `Materiell-2ply` og modell-mot-modell Arena.
  - `train.py` — Komplett AlphaZero-treningsløkke med FP16, gradient clipping og atomisk Google Drive-lagring/resume.
  - `play.py` — Interaktivt SVG-sjakkbrett med live evalueringsbar og botens topp 3 vurderinger for både 5×5 og 8×8.
- `tests/` — Automatiske tester for å sikre at spillreglene og AI-modulene er uten bugs.
- `notebooks/` — Tynne Jupyter/Colab-notebooks for å kjøre tester og trening på Colab GPU.
