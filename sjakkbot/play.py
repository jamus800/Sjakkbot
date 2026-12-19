"""Interaktivt grafisk sjakkbrett (SVG) for å spille mot din egen AlphaZero-bot i Colab/VS Code.

Støtter både **5×5 Gardner-sjakk** og **full 8×8-sjakk**, med:
- Pent SVG-brett (markering av siste trekk og sjakk)
- Live evalueringsbar + botens topp 3 vurderte trekk med besøkstall
- Enkel input: både `e2e4` og vanlig sjakknotasjon (`e4`, `Nf3`, `O-O` på 8×8),
  samt `hint` (spør boten om råd), `undo` (angre) og `quit` (avslutt).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from sjakkbot.game import (
    BISHOP,
    BLACK,
    BOARD_SIZE,
    EMPTY,
    KING,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    WHITE,
    GardnerState,
    action_to_uci,
    decode_action,
    uci_to_action,
)
from sjakkbot.mcts import MCTS, MCTSConfig, MCTSResult
from sjakkbot.model import AlphaZeroNet

# Fylte sjakksymboler gir skarpe vektorbrikker i SVG for både Hvit (hvit fyll + mørk kant) og Sort
_FILLED_GLYPHS = {
    PAWN: "♟",
    KNIGHT: "♞",
    BISHOP: "♝",
    ROOK: "♜",
    QUEEN: "♛",
    KING: "♚",
}


def render_5x5_svg(
    state: GardnerState,
    last_move: Optional[Tuple[int, int]] = None,
    flipped: bool = False,
    size: int = 360,
) -> str:
    """Lager et skarpt Chess.com-inspirert SVG-brett for 5x5 Gardner-sjakk."""
    margin = 24
    board_px = size - margin
    sq_px = board_px / BOARD_SIZE

    in_check_sq: Optional[int] = None
    if state.is_in_check():
        king_val = KING * state.turn
        for sq, p in enumerate(state.board):
            if p == king_val:
                in_check_sq = sq
                break

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}" style="border-radius:6px;user-select:none;">'
    ]

    for display_r in range(BOARD_SIZE):
        row = display_r if flipped else (BOARD_SIZE - 1 - display_r)
        for display_c in range(BOARD_SIZE):
            col = (BOARD_SIZE - 1 - display_c) if flipped else display_c
            sq = row * BOARD_SIZE + col
            x = margin + display_c * sq_px
            y = display_r * sq_px

            is_light = (row + col) % 2 == 1
            fill = "#eeeed2" if is_light else "#769656"
            if last_move is not None and sq in last_move:
                fill = "#f6f669" if is_light else "#baca2b"
            if sq == in_check_sq:
                fill = "#e65c5c"

            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{sq_px:.1f}" height="{sq_px:.1f}" fill="{fill}"/>'
            )

            piece = state.board[sq]
            if piece != EMPTY:
                glyph = _FILLED_GLYPHS[abs(piece)]
                cx = x + sq_px / 2
                cy = y + sq_px * 0.69
                font_size = sq_px * 0.72
                if piece > 0:
                    style = 'fill="#ffffff" stroke="#1a1a1a" stroke-width="1.6" paint-order="stroke"'
                else:
                    style = 'fill="#1a1a1a"'
                parts.append(
                    f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="{font_size:.1f}" '
                    f'text-anchor="middle" {style}>{glyph}</text>'
                )

    # Rad-tall (1..5) langs venstre kant
    for display_r in range(BOARD_SIZE):
        row = display_r if flipped else (BOARD_SIZE - 1 - display_r)
        y = display_r * sq_px + sq_px * 0.58
        parts.append(
            f'<text x="{margin * 0.5:.1f}" y="{y:.1f}" font-size="13" fill="#cccccc" '
            f'text-anchor="middle" font-family="sans-serif">{row + 1}</text>'
        )

    # Fil-bokstaver (a..e) langs bunnen
    for display_c in range(BOARD_SIZE):
        col = (BOARD_SIZE - 1 - display_c) if flipped else display_c
        x = margin + display_c * sq_px + sq_px / 2
        label = chr(ord("a") + col)
        parts.append(
            f'<text x="{x:.1f}" y="{board_px + 17:.1f}" font-size="13" fill="#cccccc" '
            f'text-anchor="middle" font-family="sans-serif">{label}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def render_state_svg(
    state: Any,
    last_move: Optional[Any] = None,
    human_color: int = WHITE,
    size: int = 400,
) -> str:
    """Tegner enten 5x5- eller 8x8-stilling som SVG."""
    flipped = human_color == BLACK
    if isinstance(state, GardnerState):
        return render_5x5_svg(state, last_move=last_move, flipped=flipped, size=min(size, 360))

    import chess
    import chess.svg

    check_sq = state.board.king(state.board.turn) if state.board.is_check() else None
    orientation = chess.WHITE if human_color == WHITE else chess.BLACK
    return chess.svg.board(
        state.board,
        size=size,
        lastmove=last_move,
        check=check_sq,
        orientation=orientation,
    )


def format_action(state: Any, action: int) -> str:
    """Formaterer en action til lesbar streng (f.eks. 'e2e4')."""
    if isinstance(state, GardnerState):
        return action_to_uci(action, state.turn)
    return state.action_to_uci(action)


def parse_human_move(state: Any, text: str) -> int:
    """Parser et trekk fra spilleren (støtter både 'e2e4' og vanlig SAN som 'Nf3'/'O-O' på 8x8)."""
    cleaned = text.strip()
    legal_actions = set(state.get_legal_actions())

    if isinstance(state, GardnerState):
        action = uci_to_action(cleaned, state.turn)
        if action not in legal_actions:
            raise ValueError(f"Trekket '{cleaned}' er ikke lovlig i denne stillingen.")
        return action

    import chess

    # 1. Prøv UCI først (f.eks. e2e4, e7e8q)
    try:
        move = chess.Move.from_uci(cleaned.lower())
        if move in state.board.legal_moves:
            return state.uci_to_action(move.uci())
    except ValueError:
        pass

    # 2. Prøv standard sjakknotasjon / SAN (f.eks. e4, Nf3, Qxd5, O-O)
    try:
        move = state.board.parse_san(cleaned)
        return state.uci_to_action(move.uci())
    except ValueError as exc:
        raise ValueError(
            f"Forstod ikke trekket '{cleaned}'. Bruk f.eks. 'e2e4', 'Nf3' eller 'O-O'."
        ) from exc


def _build_panel_html(
    svg_board: str,
    state: Any,
    white_eval: Optional[float],
    move_log: List[str],
    bot_top_moves: List[Tuple[str, int, float]],
    message: str,
) -> str:
    """Bygger et ryddig side-om-side HTML-panel med brett, evalueringsbar og bot-tanker."""
    # Evalueringsbar (0% = Sort vinner, 50% = likt, 100% = Hvit vinner)
    eval_pct = 50.0 if white_eval is None else max(2.0, min(98.0, (white_eval + 1.0) * 50.0))
    eval_text = "—" if white_eval is None else f"{white_eval:+.2f}"

    if bot_top_moves:
        top_rows = "".join(
            f"<li><code>{uci}</code> — {visits} besøk ({pct * 100:.0f}%)</li>"
            for uci, visits, pct in bot_top_moves
        )
        thoughts_html = f"<div><b>Botens topp-vurderinger:</b><ul style='margin:4px 0 8px 18px;padding:0;'>{top_rows}</ul></div>"
    else:
        thoughts_html = ""

    # Formater trekkloggen parvis (1. e2e4 e7e5 ...)
    formatted_moves: List[str] = []
    for i in range(0, len(move_log), 2):
        move_no = i // 2 + 1
        w_move = move_log[i]
        b_move = move_log[i + 1] if i + 1 < len(move_log) else ""
        formatted_moves.append(f"{move_no}. {w_move} {b_move}".strip())
    moves_str = " &nbsp; ".join(formatted_moves[-12:]) if formatted_moves else "(ingen trekk enda)"

    turn_str = "Hvit" if state.turn == WHITE else "Sort"
    status_str = state.get_termination_reason()
    msg_html = f"<div style='margin-top:8px;color:#ffd166;'><b>{message}</b></div>" if message else ""

    return f"""
    <div style="display:flex;gap:20px;align-items:flex-start;font-family:sans-serif;color:#e6e6e6;">
      <div>{svg_board}</div>
      <div style="min-width:260px;max-width:340px;padding:10px 14px;background:#1e1e1e;border:1px solid #3c3c3c;border-radius:8px;">
        <div style="font-size:15px;font-weight:bold;margin-bottom:8px;">
          Tur: {turn_str} &nbsp;|&nbsp; Trekk: {state.ply} &nbsp;|&nbsp; {status_str}
        </div>
        <div style="margin-bottom:10px;">
          <div style="font-size:12px;margin-bottom:4px;">
            Botens vurdering (Hvit-perspektiv): <b>{eval_text}</b>
          </div>
          <div style="width:100%;height:14px;background:#2b2b2b;border:1px solid #666;border-radius:7px;overflow:hidden;">
            <div style="width:{eval_pct:.1f}%;height:100%;background:#f0f0f0;transition:width 0.2s;"></div>
          </div>
        </div>
        {thoughts_html}
        <div style="font-size:12px;color:#bdbdbd;margin-top:6px;">
          <b>Siste trekk:</b><br/>{moves_str}
        </div>
        {msg_html}
        <div style="font-size:11px;color:#888;margin-top:10px;">
          Kommandoer: skriv trekk (f.eks. <code>e2e4</code> / <code>Nf3</code>), <code>hint</code>, <code>undo</code>, <code>quit</code>
        </div>
      </div>
    </div>
    """


def _extract_last_move_marker(state: Any, action: int) -> Any:
    if isinstance(state, GardnerState):
        return decode_action(action, state.turn)
    return state.board.parse_uci(state.action_to_uci(action))


def _top_moves_from_result(state: Any, res: MCTSResult, k: int = 3) -> List[Tuple[str, int, float]]:
    total = max(1, sum(res.visit_counts.values()))
    ranked = sorted(res.visit_counts.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [(format_action(state, a), count, count / total) for a, count in ranked]


def play_interactive(
    model: AlphaZeroNet,
    board_mode: str = "8x8",
    human_side: str = "white",
    num_simulations: int = 128,
    c_puct: float = 1.5,
) -> Any:
    """Starter en interaktiv sjakkamp mot din AlphaZero-bot rett i notebooken!

    Args:
        model: Din trente `AlphaZeroNet`.
        board_mode: `"8x8"` eller `"5x5"`.
        human_side: `"white"` eller `"black"`.
        num_simulations: Hvor mange MCTS-simuleringer boten får tenke per trekk.
    """
    from IPython.display import HTML, clear_output, display

    mode = board_mode.strip().lower()
    if mode == "8x8":
        from sjakkbot.chess8x8 import Chess8x8State

        state: Any = Chess8x8State.initial()
    elif mode == "5x5":
        state = GardnerState.initial()
    else:
        raise ValueError(f"Ugyldig board_mode={board_mode!r}. Velg '8x8' eller '5x5'.")

    human_color = WHITE if human_side.strip().lower() in ("white", "hvit", "w") else BLACK
    mcts = MCTS.from_model(
        model,
        config=MCTSConfig(num_simulations=num_simulations, c_puct=c_puct, use_amp=False),
        rng=np.random.default_rng(),
    )

    # Lagre historikk for `undo`
    state_stack: List[Tuple[Any, Any]] = []
    move_log: List[str] = []
    last_move_marker: Any = None
    white_eval: Optional[float] = None
    bot_top_moves: List[Tuple[str, int, float]] = []
    message = f"Spiller {mode} mot boten ({num_simulations} MCTS-simuleringer). Du er {'Hvit' if human_color == WHITE else 'Sort'}!"

    def _redraw() -> None:
        clear_output(wait=True)
        svg = render_state_svg(state, last_move=last_move_marker, human_color=human_color)
        display(HTML(_build_panel_html(svg, state, white_eval, move_log, bot_top_moves, message)))

    while not state.is_terminal():
        if state.turn != human_color:
            message = f"Boten tenker ({num_simulations} simuleringer)..."
            _redraw()
            res = mcts.search(state, add_noise=False)
            action = res.select_action(temperature=0.0)
            uci = format_action(state, action)
            bot_top_moves = _top_moves_from_result(state, res, k=3)
            # Konverter rotverdi til Hvits perspektiv for evalueringsbaren
            white_eval = res.root_value if state.turn == WHITE else -res.root_value
            last_move_marker = _extract_last_move_marker(state, action)
            state_stack.append((state, last_move_marker))
            state = state.step(action)
            move_log.append(uci)
            message = f"Boten spilte: {uci}"
            continue

        _redraw()
        raw = input("Ditt trekk (f.eks. e2e4 / Nf3, eller 'hint', 'undo', 'quit'): ").strip()
        cmd = raw.lower()

        if cmd in ("quit", "exit", "q", "stopp"):
            message = "Partiet avsluttet av spilleren."
            _redraw()
            return state

        if cmd == "undo":
            # Angre siste fulle runde (ditt trekk + botens svar) hvis mulig
            steps_back = 2 if len(state_stack) >= 2 else len(state_stack)
            if steps_back == 0:
                message = "Ingen trekk å angre!"
            else:
                for _ in range(steps_back):
                    state, _ = state_stack.pop()
                    if move_log:
                        move_log.pop()
                last_move_marker = state_stack[-1][1] if state_stack else None
                bot_top_moves = []
                message = "Angret siste trekk."
            continue

        if cmd == "hint":
            hint_res = mcts.search(state, add_noise=False)
            best_hint = format_action(state, hint_res.select_action(temperature=0.0))
            bot_top_moves = _top_moves_from_result(state, hint_res, k=3)
            white_eval = hint_res.root_value if state.turn == WHITE else -hint_res.root_value
            message = f"Botens tips til deg: {best_hint}"
            continue

        try:
            action = parse_human_move(state, raw)
        except ValueError as exc:
            legal_preview = [format_action(state, a) for a in state.get_legal_actions()[:12]]
            message = f"{exc} (Eksempler på lovlige trekk: {', '.join(legal_preview)})"
            continue

        uci = format_action(state, action)
        last_move_marker = _extract_last_move_marker(state, action)
        state_stack.append((state, last_move_marker))
        state = state.step(action)
        move_log.append(uci)
        message = f"Du spilte: {uci}"

    # Partiet er ferdig!
    winner = state.get_winner()
    reason = state.get_termination_reason()
    if winner == 0:
        message = f"Partiet endte REMIS ({reason})!"
    elif winner == human_color:
        message = f"Gratulerer — DU VANT ({reason})!"
    else:
        message = f"Boten vant ({reason})!"
    _redraw()
    return state
