"""Klikkbart grafisk sjakkbrett (100 % standard `ipywidgets`) for Colab i VS Code.

Bruker utelukkende standard innebygde `ipywidgets`-komponenter (`Button`, `GridBox`,
`HBox`, `VBox`, `HTML`) — ingen `anywidget` eller tredjeparts-JS — slik at det
rendres pålitelig i både VS Code + Google Colab og vanlig nettleser-Colab.

Slik spiller du (helt uten tekstskriving):
- Klikk én av dine brikker -> ruten blir gul, og alle lovlige trekk lyser opp
  (`•` på tomme ruter, oransje markering på slag).
- Klikk målruten -> trekket utføres og boten svarer rett fra GPU!
- Bruk knappene **Tips**, **Angre**, **Bytt side** og **Nytt parti**.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sjakkbot.game import (
    BISHOP,
    BLACK,
    BOARD_SIZE,
    EMPTY,
    KING,
    KNIGHT,
    PAWN,
    PIECE_TO_UNICODE,
    QUEEN,
    ROOK,
    WHITE,
    GardnerState,
    action_to_uci,
    decode_action,
    encode_move,
    uci_to_action,
)
from sjakkbot.mcts import MCTS, MCTSConfig, MCTSResult
from sjakkbot.model import AlphaZeroNet

_FILLED_GLYPHS = {
    PAWN: "♟",
    KNIGHT: "♞",
    BISHOP: "♝",
    ROOK: "♜",
    QUEEN: "♛",
    KING: "♚",
}

_CHAR_TO_UNICODE: Dict[str, str] = {
    "P": "♙",
    "N": "♘",
    "B": "♗",
    "R": "♖",
    "Q": "♕",
    "K": "♔",
    "p": "♟",
    "n": "♞",
    "b": "♝",
    "r": "♜",
    "q": "♛",
    "k": "♚",
    "": "",
}


def _state_to_unicode_list(state: Any) -> List[str]:
    """Konverterer 5x5- eller 8x8-brettet til en flat liste med Unicode-sjakksymboler."""
    if isinstance(state, GardnerState):
        return ["" if p == EMPTY else PIECE_TO_UNICODE[p] for p in state.board]
    result: List[str] = []
    for sq in range(64):
        piece = state.board.piece_at(sq)
        result.append(_CHAR_TO_UNICODE[piece.symbol()] if piece is not None else "")
    return result


def _state_legal_move_map(state: Any) -> Dict[int, List[int]]:
    """Returnerer `{from_sq: [to_sq, ...]}` for alle lovlige trekk i stillingen."""
    mapping: Dict[int, List[int]] = {}
    if isinstance(state, GardnerState):
        for from_sq, to_sq in state.get_legal_moves():
            mapping.setdefault(from_sq, []).append(to_sq)
        return mapping

    for move in state.board.legal_moves:
        targets = mapping.setdefault(move.from_square, [])
        if move.to_square not in targets:
            targets.append(move.to_square)
    return mapping


def _state_check_square(state: Any) -> int:
    """Returnerer ruteindeks for kongen hvis den står i sjakk, ellers -1."""
    if isinstance(state, GardnerState):
        if not state.is_in_check():
            return -1
        king_val = KING * state.turn
        for sq, p in enumerate(state.board):
            if p == king_val:
                return sq
        return -1

    if state.board.is_check():
        sq = state.board.king(state.board.turn)
        return int(sq) if sq is not None else -1
    return -1


def _action_to_squares(state: Any, action: int) -> List[int]:
    if isinstance(state, GardnerState):
        f_sq, t_sq = decode_action(action, state.turn)
        return [f_sq, t_sq]
    move = state.board.parse_uci(state.action_to_uci(action))
    return [move.from_square, move.to_square]


def _squares_to_action(state: Any, from_sq: int, to_sq: int) -> Optional[int]:
    """Konverterer `(from_sq, to_sq)` til lovlig kanonisk action (auto-dronning ved forvandling)."""
    if isinstance(state, GardnerState):
        action = encode_move(from_sq, to_sq, state.turn)
        return action if action in state.get_legal_actions() else None

    import chess

    matches = [
        m for m in state.board.legal_moves
        if m.from_square == from_sq and m.to_square == to_sq
    ]
    if not matches:
        return None
    chosen = next((m for m in matches if m.promotion == chess.QUEEN), matches[0])
    return state.uci_to_action(chosen.uci())


def format_action(state: Any, action: int) -> str:
    """Formaterer en action til lesbar streng (f.eks. 'e2e4')."""
    if isinstance(state, GardnerState):
        return action_to_uci(action, state.turn)
    return state.action_to_uci(action)


def parse_human_move(state: Any, text: str) -> int:
    """Parser et trekk fra tekst (støtter både 'e2e4' og 'Nf3'/'O-O' på 8x8)."""
    cleaned = text.strip()
    legal_actions = set(state.get_legal_actions())

    if isinstance(state, GardnerState):
        action = uci_to_action(cleaned, state.turn)
        if action not in legal_actions:
            raise ValueError(f"Trekket '{cleaned}' er ikke lovlig i denne stillingen.")
        return action

    import chess

    try:
        move = chess.Move.from_uci(cleaned.lower())
        if move in state.board.legal_moves:
            return state.uci_to_action(move.uci())
    except ValueError:
        pass

    try:
        move = state.board.parse_san(cleaned)
        return state.uci_to_action(move.uci())
    except ValueError as exc:
        raise ValueError(f"Forstod ikke trekket '{cleaned}'.") from exc


def render_5x5_svg(
    state: GardnerState,
    last_move: Optional[Tuple[int, int]] = None,
    flipped: bool = False,
    size: int = 360,
) -> str:
    """Lager en enkel statisk SVG-visning av 5x5-brettet."""
    margin = 24
    board_px = size - margin
    sq_px = board_px / BOARD_SIZE
    check_sq = _state_check_square(state)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
    ]
    for dr in range(BOARD_SIZE):
        row = dr if flipped else (BOARD_SIZE - 1 - dr)
        for dc in range(BOARD_SIZE):
            col = (BOARD_SIZE - 1 - dc) if flipped else dc
            sq = row * BOARD_SIZE + col
            x = margin + dc * sq_px
            y = dr * sq_px
            is_light = (row + col) % 2 == 1
            fill = "#eeeed2" if is_light else "#769656"
            if last_move is not None and sq in last_move:
                fill = "#f6f669" if is_light else "#baca2b"
            if sq == check_sq:
                fill = "#e65c5c"
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{sq_px:.1f}" height="{sq_px:.1f}" fill="{fill}"/>')
            piece = state.board[sq]
            if piece != EMPTY:
                glyph = _FILLED_GLYPHS[abs(piece)]
                style = 'fill="#ffffff" stroke="#1a1a1a" stroke-width="1.6" paint-order="stroke"' if piece > 0 else 'fill="#1a1a1a"'
                parts.append(
                    f'<text x="{x + sq_px / 2:.1f}" y="{y + sq_px * 0.69:.1f}" '
                    f'font-size="{sq_px * 0.72:.1f}" text-anchor="middle" {style}>{glyph}</text>'
                )
    for dr in range(BOARD_SIZE):
        row = dr if flipped else (BOARD_SIZE - 1 - dr)
        parts.append(
            f'<text x="{margin * 0.5:.1f}" y="{dr * sq_px + sq_px * 0.58:.1f}" '
            f'font-size="13" fill="#cccccc" text-anchor="middle">{row + 1}</text>'
        )
    for dc in range(BOARD_SIZE):
        col = (BOARD_SIZE - 1 - dc) if flipped else dc
        parts.append(
            f'<text x="{margin + dc * sq_px + sq_px / 2:.1f}" y="{board_px + 17:.1f}" '
            f'font-size="13" fill="#cccccc" text-anchor="middle">{chr(ord("a") + col)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_state_svg(state: Any, last_move: Optional[Any] = None, human_color: int = WHITE, size: int = 400) -> str:
    """Tegner enten 5x5- eller 8x8-stilling som statisk SVG."""
    if isinstance(state, GardnerState):
        return render_5x5_svg(state, last_move=last_move, flipped=(human_color == BLACK), size=min(size, 360))
    import chess
    import chess.svg

    check_sq = state.board.king(state.board.turn) if state.board.is_check() else None
    return chess.svg.board(
        state.board,
        size=size,
        lastmove=last_move,
        check=check_sq,
        orientation=(chess.WHITE if human_color == WHITE else chess.BLACK),
    )


def _format_top_moves(state: Any, res: MCTSResult, k: int = 3) -> List[Tuple[str, int, int]]:
    total = max(1, sum(res.visit_counts.values()))
    ranked = sorted(res.visit_counts.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [(format_action(state, a), int(n), int(round(n / total * 100))) for a, n in ranked]


class InteractiveChessBoard:
    """Klikkbart sjakkbrett bygget med 100 % standard `ipywidgets` (virker i VS Code + Colab)."""

    def __init__(
        self,
        model: AlphaZeroNet,
        board_mode: str = "8x8",
        human_side: str = "white",
        num_simulations: int = 150,
        c_puct: float = 1.5,
    ) -> None:
        import ipywidgets as widgets

        self._widgets = widgets
        self.mode = board_mode.strip().lower()
        if self.mode not in ("8x8", "5x5"):
            raise ValueError(f"Ugyldig board_mode={board_mode!r}. Velg '8x8' eller '5x5'.")

        self.board_size = 8 if self.mode == "8x8" else 5
        self.sq_px = 52 if self.board_size == 8 else 66
        self.num_simulations = num_simulations
        self.human_color = WHITE if human_side.strip().lower() in ("white", "hvit", "w") else BLACK

        self.model = model
        self.mcts = MCTS.from_model(
            model,
            config=MCTSConfig(num_simulations=num_simulations, c_puct=c_puct, use_amp=False),
            rng=np.random.default_rng(),
        )

        self.state: Any = self._new_initial_state()
        self.stack: List[Tuple[Any, List[int]]] = []
        self.move_history: List[str] = []
        self.last_move_squares: List[int] = []
        self.hint_squares: List[int] = []
        self.selected_sq: Optional[int] = None
        self.thinking: bool = False
        self.white_eval: Optional[float] = None
        self.top_moves: List[Tuple[str, int, int]] = []
        self.status_text: str = f"Din tur ({'Hvit' if self.human_color == WHITE else 'Sort'}) — klikk en brikke!"

        self.widget = self._build_ui()
        self._refresh_ui()
        if self.state.turn != self.human_color:
            self._play_bot_turn()

    def _new_initial_state(self) -> Any:
        if self.mode == "8x8":
            from sjakkbot.chess8x8 import Chess8x8State

            return Chess8x8State.initial()
        return GardnerState.initial()

    def _build_ui(self) -> Any:
        w = self._widgets
        n = self.board_size
        sq_px = self.sq_px
        font_px = 32 if n == 5 else 28

        # CSS for store, skarpe sjakkbrikker inne i standard ipywidgets-knapper
        css = w.HTML(
            f"""<style>
            .sb-sq-btn {{
                font-size: {font_px}px !important;
                line-height: 1 !important;
                color: #111111 !important;
                padding: 0 !important;
                margin: 0 !important;
                border-radius: 0 !important;
                border: 1px solid rgba(0, 0, 0, 0.10) !important;
                box-shadow: none !important;
            }}
            .sb-sq-btn:hover {{
                filter: brightness(1.06);
            }}
            </style>"""
        )

        # Lag n x n klikkbare rute-knapper i GridBox
        self._grid_buttons: List[Any] = []
        for idx in range(n * n):
            btn = w.Button(
                description="",
                layout=w.Layout(width=f"{sq_px}px", height=f"{sq_px}px", margin="0px", padding="0px"),
            )
            btn.add_class("sb-sq-btn")
            btn.on_click(self._make_square_handler(idx))
            self._grid_buttons.append(btn)

        grid = w.GridBox(
            children=self._grid_buttons,
            layout=w.Layout(
                grid_template_columns=f"repeat({n}, {sq_px}px)",
                grid_template_rows=f"repeat({n}, {sq_px}px)",
                grid_gap="0px",
                border="2px solid #444",
                width=f"{n * sq_px + 4}px",
            ),
        )

        self._rank_labels = w.HTML()
        self._file_labels = w.HTML()
        board_with_coords = w.VBox(
            [
                w.HBox([self._rank_labels, grid], layout=w.Layout(align_items="center")),
                self._file_labels,
            ],
            layout=w.Layout(margin="0px 16px 0px 0px"),
        )

        # Sidepanel med evalueringsbar, knapper og botens topp 3 vurderinger
        self._info_html = w.HTML()
        btn_layout = w.Layout(width="124px", height="32px")
        self._btn_hint = w.Button(description="Tips", layout=btn_layout)
        self._btn_undo = w.Button(description="Angre", layout=btn_layout)
        self._btn_flip = w.Button(description="Bytt side", layout=btn_layout)
        self._btn_reset = w.Button(description="Nytt parti", layout=btn_layout)

        self._btn_hint.on_click(lambda _b: self.do_hint())
        self._btn_undo.on_click(lambda _b: self.do_undo())
        self._btn_flip.on_click(lambda _b: self.do_flip())
        self._btn_reset.on_click(lambda _b: self.do_reset())

        controls = w.VBox(
            [
                w.HBox([self._btn_hint, self._btn_undo]),
                w.HBox([self._btn_flip, self._btn_reset]),
            ],
            layout=w.Layout(margin="6px 0px"),
        )

        self._moves_html = w.HTML()
        side_panel = w.VBox(
            [self._info_html, controls, self._moves_html],
            layout=w.Layout(
                width="285px",
                padding="10px 12px",
                border="1px solid #444",
            ),
        )

        return w.VBox([css, w.HBox([board_with_coords, side_panel], layout=w.Layout(align_items="flex-start"))])

    def _display_idx_to_sq(self, display_idx: int) -> int:
        n = self.board_size
        dr, dc = divmod(display_idx, n)
        flipped = self.human_color == BLACK
        row = dr if flipped else (n - 1 - dr)
        col = (n - 1 - dc) if flipped else dc
        return row * n + col

    def _make_square_handler(self, display_idx: int) -> Any:
        def _handler(_btn: Any) -> None:
            self.click_square(self._display_idx_to_sq(display_idx))

        return _handler

    def click_square(self, sq: int) -> None:
        """Håndterer klikk på rute `sq` (velger brikke, eller utfører trekk til lovlig målrute)."""
        if self.thinking or self.state.is_terminal() or self.state.turn != self.human_color:
            return

        legal_map = _state_legal_move_map(self.state)

        # 1. Hvis en brikke allerede er valgt og spilleren klikker en lovlig målrute -> utfør trekk!
        if self.selected_sq is not None and sq in legal_map.get(self.selected_sq, []):
            action = _squares_to_action(self.state, self.selected_sq, sq)
            if action is not None:
                uci = format_action(self.state, action)
                move_squares = _action_to_squares(self.state, action)
                self.stack.append((self.state, list(self.last_move_squares)))
                self.state = self.state.step(action)
                self.move_history.append(uci)
                self.last_move_squares = move_squares
                self.selected_sq = None
                self.hint_squares = []
                self.status_text = f"Du spilte {uci}"
                self._refresh_ui()
                if not self.state.is_terminal():
                    self._play_bot_turn()
                return

        # 2. Klikk på samme valgte brikke -> fjern markering
        if self.selected_sq == sq:
            self.selected_sq = None
            self._refresh_ui()
            return

        # 3. Klikk på en av dine egne brikker med lovlige trekk -> velg den!
        if sq in legal_map and legal_map[sq]:
            self.selected_sq = sq
            self._refresh_ui()
        else:
            self.selected_sq = None
            self._refresh_ui()

    def _play_bot_turn(self) -> None:
        if self.state.is_terminal():
            self._refresh_ui()
            return

        self.thinking = True
        self.selected_sq = None
        self.hint_squares = []
        self.status_text = f"Boten tenker ({self.num_simulations} simuleringer)..."
        self._refresh_ui()

        res = self.mcts.search(self.state, add_noise=False)
        action = res.select_action(temperature=0.0)
        uci = format_action(self.state, action)
        move_squares = _action_to_squares(self.state, action)

        self.top_moves = _format_top_moves(self.state, res, k=3)
        self.white_eval = float(res.root_value if self.state.turn == WHITE else -res.root_value)

        self.stack.append((self.state, list(self.last_move_squares)))
        self.state = self.state.step(action)
        self.move_history.append(uci)
        self.last_move_squares = move_squares
        self.thinking = False
        self.status_text = f"Boten spilte {uci} — din tur!"
        self._refresh_ui()

    def do_hint(self) -> None:
        if self.thinking or self.state.is_terminal():
            return
        self.thinking = True
        self.status_text = "Beregner tips..."
        self._refresh_ui()

        res = self.mcts.search(self.state, add_noise=False)
        best_action = res.select_action(temperature=0.0)
        best_uci = format_action(self.state, best_action)
        self.hint_squares = _action_to_squares(self.state, best_action)
        self.top_moves = _format_top_moves(self.state, res, k=3)
        self.white_eval = float(res.root_value if self.state.turn == WHITE else -res.root_value)
        self.thinking = False
        self.status_text = f"Tips: {best_uci} (markert i blått)"
        self._refresh_ui()

    def do_undo(self) -> None:
        if self.thinking or not self.stack:
            return
        steps = 2 if (len(self.stack) >= 2 and self.state.turn == self.human_color) else 1
        for _ in range(steps):
            if self.stack:
                prev_state, prev_last = self.stack.pop()
                self.state = prev_state
                self.last_move_squares = prev_last
            if self.move_history:
                self.move_history.pop()
        self.selected_sq = None
        self.hint_squares = []
        self.top_moves = []
        self.status_text = "Angret siste trekk — din tur!"
        self._refresh_ui()

    def do_flip(self) -> None:
        if self.thinking:
            return
        self.human_color = -self.human_color
        self.selected_sq = None
        self.hint_squares = []
        self.status_text = f"Du spiller nå som {'Hvit' if self.human_color == WHITE else 'Sort'}!"
        self._refresh_ui()
        if not self.state.is_terminal() and self.state.turn != self.human_color:
            self._play_bot_turn()

    def do_reset(self) -> None:
        if self.thinking:
            return
        self.state = self._new_initial_state()
        self.stack.clear()
        self.move_history.clear()
        self.last_move_squares = []
        self.hint_squares = []
        self.selected_sq = None
        self.top_moves = []
        self.white_eval = None
        self.status_text = f"Nytt {self.mode}-parti! Du er {'Hvit' if self.human_color == WHITE else 'Sort'}."
        self._refresh_ui()
        if self.state.turn != self.human_color:
            self._play_bot_turn()

    def _refresh_ui(self) -> None:
        n = self.board_size
        sq_px = self.sq_px
        flipped = self.human_color == BLACK
        pieces = _state_to_unicode_list(self.state)
        check_sq = _state_check_square(self.state)
        legal_map = (
            _state_legal_move_map(self.state)
            if (not self.thinking and not self.state.is_terminal() and self.state.turn == self.human_color)
            else {}
        )
        targets = set(legal_map.get(self.selected_sq, [])) if self.selected_sq is not None else set()

        # Oppdater brett-rutene
        for disp_idx, btn in enumerate(self._grid_buttons):
            sq = self._display_idx_to_sq(disp_idx)
            row, col = divmod(sq, n)
            is_light = (row + col) % 2 == 1
            glyph = pieces[sq]

            # Velg bakgrunnsfarge etter prioritet
            bg = "#eeeed2" if is_light else "#769656"
            if sq in self.last_move_squares:
                bg = "#f6f669" if is_light else "#baca2b"
            if sq in self.hint_squares:
                bg = "#7dd3fc"
            if sq in targets:
                bg = "#e89c5e" if glyph else ("#a9d884" if is_light else "#5c9e47")
            if sq == self.selected_sq:
                bg = "#f7e652"
            if sq == check_sq:
                bg = "#ef4444"

            btn.description = glyph if glyph else ("•" if sq in targets else "")
            btn.style.button_color = bg
            btn.tooltip = f"{chr(ord('a') + col)}{row + 1}"

        # Oppdater koordinat-etiketter rundt brettet
        ranks = range(1, n + 1) if flipped else range(n, 0, -1)
        rank_divs = "".join(
            f'<div style="height:{sq_px}px;line-height:{sq_px}px;width:18px;text-align:center;'
            f'font-size:12px;color:#aaaaaa;font-family:sans-serif;">{r}</div>'
            for r in ranks
        )
        self._rank_labels.value = f"<div>{rank_divs}</div>"

        files = [chr(ord("a") + c) for c in (range(n - 1, -1, -1) if flipped else range(n))]
        file_spans = "".join(
            f'<span style="display:inline-block;width:{sq_px}px;text-align:center;'
            f'font-size:12px;color:#aaaaaa;font-family:sans-serif;">{f}</span>'
            for f in files
        )
        self._file_labels.value = f'<div style="margin-left:20px;margin-top:2px;">{file_spans}</div>'

        # Sluttstatus hvis partiet er ferdig
        status = self.status_text
        if self.state.is_terminal():
            winner = self.state.get_winner()
            reason = self.state.get_termination_reason()
            if winner == 0:
                status = f"Partiet endte REMIS ({reason})!"
            elif winner == self.human_color:
                status = f"Gratulerer — DU VANT ({reason})!"
            else:
                status = f"Boten vant ({reason})!"

        eval_pct = 50.0 if self.white_eval is None else max(2.0, min(98.0, (self.white_eval + 1.0) * 50.0))
        eval_txt = "—" if self.white_eval is None else f"{self.white_eval:+.2f}"

        top_html = ""
        if self.top_moves:
            items = "".join(
                f"<li><code>{uci}</code> — {visits} besøk ({pct}%)</li>"
                for uci, visits, pct in self.top_moves
            )
            top_html = f"<div style='margin-top:8px;font-size:12px;'><b>Botens topp 3 vurderinger:</b><ul style='margin:4px 0 0 16px;padding:0;'>{items}</ul></div>"

        self._info_html.value = f"""
        <div style="font-family:sans-serif;">
          <div style="font-size:14px;font-weight:bold;color:#ffd166;margin-bottom:8px;">{status}</div>
          <div style="font-size:12px;margin-bottom:4px;">Botens vurdering (Hvit): <b>{eval_txt}</b></div>
          <div style="width:100%;height:14px;background:#2b2b2b;border:1px solid #666;border-radius:7px;overflow:hidden;">
            <div style="width:{eval_pct:.1f}%;height:100%;background:#f0f0f0;"></div>
          </div>
          {top_html}
        </div>
        """

        pairs: List[str] = []
        for i in range(0, len(self.move_history), 2):
            no = i // 2 + 1
            w_m = self.move_history[i]
            b_m = self.move_history[i + 1] if i + 1 < len(self.move_history) else ""
            pairs.append(f"{no}. {w_m} {b_m}".strip())
        moves_txt = " &nbsp; ".join(pairs) if pairs else "(klikk på en brikke for å begynne!)"
        self._moves_html.value = (
            f'<div style="font-family:sans-serif;font-size:12px;color:#bbbbbb;'
            f'margin-top:6px;max-height:110px;overflow-y:auto;"><b>Trekk:</b> {moves_txt}</div>'
        )

        # Deaktiver kontrollknapper mens boten tenker
        for b in (self._btn_hint, self._btn_undo, self._btn_flip, self._btn_reset):
            b.disabled = self.thinking


def play_board(
    model: AlphaZeroNet,
    board_mode: str = "8x8",
    human_side: str = "white",
    num_simulations: int = 150,
    c_puct: float = 1.5,
) -> Any:
    """Viser det klikkbare sjakkbrettet (100 % standard `ipywidgets`) direkte i VS Code/Colab."""
    from IPython.display import display

    board = InteractiveChessBoard(
        model=model,
        board_mode=board_mode,
        human_side=human_side,
        num_simulations=num_simulations,
        c_puct=c_puct,
    )
    display(board.widget)
    return board


play_interactive = play_board
