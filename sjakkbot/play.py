"""Interaktivt dra-og-slipp + klikk-sjakkbrett for Colab i VS Code (5×5 og 8×8).

Bruker `anywidget` (fungerer rett i VS Code Jupyter + Google Colab) med egne
Pointer Events slik at du både kan:
- **Dra og slippe** brikker med musa/touchpad, OG
- **Klikke** brikke → se grønne markeringer på alle lovlige trekk → klikke målruten!

Inneholder også live evalueringsbar, botens topp 3 vurderinger, og knapper for
Tips, Angre, Bytt side og Nytt parti — ingen tekstskriving nødvendig.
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
    PIECE_TO_CHAR,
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

# 100 % selvforsynt frontend (HTML/CSS/JS) uten eksterne CDN-avhengigheter
_CHESS_WIDGET_ESM = r"""
const GLYPHS = {
  P: "♟", N: "♞", B: "♝", R: "♜", Q: "♛", K: "♚",
  p: "♟", n: "♞", b: "♝", r: "♜", q: "♛", k: "♚",
};

function isWhitePiece(sym) {
  return sym && sym === sym.toUpperCase();
}

export function render({ model, el }) {
  el.innerHTML = "";
  const root = document.createElement("div");
  root.className = "sb-wrap";
  el.appendChild(root);

  const style = document.createElement("style");
  style.textContent = `
    .sb-wrap {
      display: flex;
      gap: 18px;
      align-items: flex-start;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #e6e6e6;
      user-select: none;
      -webkit-user-select: none;
      padding: 6px 0;
    }
    .sb-board-outer {
      position: relative;
      display: inline-block;
      border-radius: 6px;
      overflow: hidden;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45);
      border: 2px solid #3a3a3a;
      touch-action: none;
    }
    .sb-board {
      display: grid;
      position: relative;
    }
    .sb-sq {
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      box-sizing: border-box;
      cursor: default;
    }
    .sb-sq.light { background: #eeeed2; }
    .sb-sq.dark  { background: #769656; }
    .sb-sq.last-light { background: #f6f669; }
    .sb-sq.last-dark  { background: #baca2b; }
    .sb-sq.selected   { background: #f7e652 !important; }
    .sb-sq.hint       { box-shadow: inset 0 0 0 4px #38bdf8; }
    .sb-sq.in-check   { background: radial-gradient(circle, #ff6b6b 0%, #c92a2a 85%) !important; }
    .sb-sq.movable    { cursor: grab; }
    .sb-sq.target     { cursor: pointer; }
    .sb-sq.drop-hover { box-shadow: inset 0 0 0 4px rgba(255, 255, 255, 0.85); }

    .sb-piece {
      line-height: 1;
      pointer-events: none;
      transition: opacity 0.08s;
    }
    .sb-piece.white {
      color: #ffffff;
      -webkit-text-stroke: 1.5px #181818;
      text-shadow: 0 1px 2px rgba(0,0,0,0.45);
    }
    .sb-piece.black {
      color: #161616;
      text-shadow: 0 1px 1px rgba(255,255,255,0.2);
    }
    .sb-piece.dragging-origin { opacity: 0.25; }

    .sb-dot {
      width: 28%;
      height: 28%;
      border-radius: 50%;
      background: rgba(20, 20, 20, 0.26);
      pointer-events: none;
    }
    .sb-ring {
      position: absolute;
      inset: 5%;
      border-radius: 50%;
      border: 4px solid rgba(20, 20, 20, 0.30);
      box-sizing: border-box;
      pointer-events: none;
    }
    .sb-coord-rank {
      position: absolute;
      top: 2px;
      left: 3px;
      font-size: 10px;
      font-weight: 700;
      pointer-events: none;
      opacity: 0.8;
    }
    .sb-coord-file {
      position: absolute;
      bottom: 1px;
      right: 3px;
      font-size: 10px;
      font-weight: 700;
      pointer-events: none;
      opacity: 0.8;
    }
    .sb-sq.light .sb-coord-rank, .sb-sq.light .sb-coord-file,
    .sb-sq.last-light .sb-coord-rank, .sb-sq.last-light .sb-coord-file { color: #5b7440; }
    .sb-sq.dark .sb-coord-rank, .sb-sq.dark .sb-coord-file,
    .sb-sq.last-dark .sb-coord-rank, .sb-sq.last-dark .sb-coord-file { color: #eeeed2; }

    .sb-ghost {
      position: fixed;
      pointer-events: none;
      z-index: 99999;
      transform: translate(-50%, -50%) scale(1.12);
      line-height: 1;
      filter: drop-shadow(0 6px 8px rgba(0,0,0,0.45));
    }

    .sb-panel {
      min-width: 255px;
      max-width: 320px;
      padding: 12px 14px;
      background: #1e1e1e;
      border: 1px solid #3c3c3c;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .sb-status {
      font-size: 14px;
      font-weight: 600;
      color: #ffd166;
      min-height: 20px;
    }
    .sb-eval-label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      margin-bottom: 4px;
      color: #cccccc;
    }
    .sb-eval-bar {
      width: 100%;
      height: 14px;
      background: #2b2b2b;
      border: 1px solid #555;
      border-radius: 7px;
      overflow: hidden;
    }
    .sb-eval-fill {
      height: 100%;
      background: #f0f0f0;
      transition: width 0.25s ease;
    }
    .sb-btns {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    .sb-btn {
      background: #2d2d30;
      color: #e6e6e6;
      border: 1px solid #4a4a4f;
      border-radius: 5px;
      padding: 6px 8px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .sb-btn:hover:not(:disabled) { background: #3e3e44; }
    .sb-btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .sb-thoughts {
      font-size: 12px;
      color: #d4d4d4;
    }
    .sb-thoughts ul {
      margin: 4px 0 0 16px;
      padding: 0;
    }
    .sb-moves {
      font-size: 12px;
      color: #aaaaaa;
      max-height: 100px;
      overflow-y: auto;
      line-height: 1.5;
      background: #161616;
      border-radius: 5px;
      padding: 6px 8px;
      border: 1px solid #2e2e2e;
    }
  `;
  root.appendChild(style);

  const boardOuter = document.createElement("div");
  boardOuter.className = "sb-board-outer";
  const boardEl = document.createElement("div");
  boardEl.className = "sb-board";
  boardOuter.appendChild(boardEl);
  root.appendChild(boardOuter);

  const panel = document.createElement("div");
  panel.className = "sb-panel";
  root.appendChild(panel);

  let selectedSq = null;
  let dragState = null; // { fromSq, startX, startY, moved, ghostEl, hoverSq }
  let localOverridePieces = null; // Optimistisk flytting ved slipp for 0ms-følelse

  function sqFromCoords(clientX, clientY) {
    const rect = boardEl.getBoundingClientRect();
    const n = model.get("board_size");
    const flipped = model.get("flipped");
    const relX = clientX - rect.left;
    const relY = clientY - rect.top;
    if (relX < 0 || relY < 0 || relX >= rect.width || relY >= rect.height) return -1;
    const dc = Math.floor((relX / rect.width) * n);
    const dr = Math.floor((relY / rect.height) * n);
    const row = flipped ? dr : (n - 1 - dr);
    const col = flipped ? (n - 1 - dc) : dc;
    return row * n + col;
  }

  function submitMove(fromSq, toSq) {
    // Optimistisk lokal oppdatering slik at brikken flyttes umiddelbart mens boten tenker
    const pieces = [...model.get("pieces")];
    pieces[toSq] = pieces[fromSq];
    pieces[fromSq] = "";
    localOverridePieces = pieces;
    selectedSq = null;
    draw();
    model.send({ type: "move", from: fromSq, to: toSq });
  }

  function cleanupDrag() {
    if (dragState && dragState.ghostEl) {
      dragState.ghostEl.remove();
    }
    dragState = null;
    window.removeEventListener("pointermove", onPointerMove);
    window.removeEventListener("pointerup", onPointerUp);
    window.removeEventListener("pointercancel", onPointerUp);
  }

  function onPointerMove(e) {
    if (!dragState) return;
    const dx = e.clientX - dragState.startX;
    const dy = e.clientY - dragState.startY;
    if (!dragState.moved && Math.hypot(dx, dy) > 4) {
      dragState.moved = true;
      const pieces = localOverridePieces || model.get("pieces");
      const sym = pieces[dragState.fromSq];
      const n = model.get("board_size");
      const sqPx = n === 5 ? 70 : 54;
      const ghost = document.createElement("div");
      ghost.className = "sb-ghost sb-piece " + (isWhitePiece(sym) ? "white" : "black");
      ghost.style.fontSize = Math.round(sqPx * 0.78) + "px";
      ghost.textContent = GLYPHS[sym] || "";
      document.body.appendChild(ghost);
      dragState.ghostEl = ghost;
      draw();
    }
    if (dragState.moved && dragState.ghostEl) {
      dragState.ghostEl.style.left = e.clientX + "px";
      dragState.ghostEl.style.top = e.clientY + "px";
      const hSq = sqFromCoords(e.clientX, e.clientY);
      if (hSq !== dragState.hoverSq) {
        dragState.hoverSq = hSq;
        draw();
      }
    }
  }

  function onPointerUp(e) {
    if (!dragState) return;
    const { fromSq, moved } = dragState;
    const legal = model.get("legal_moves") || {};
    const targets = legal[String(fromSq)] || [];
    const dropSq = sqFromCoords(e.clientX, e.clientY);
    cleanupDrag();

    if (moved) {
      if (targets.includes(dropSq)) {
        submitMove(fromSq, dropSq);
      } else {
        draw();
      }
    } else {
      // Rent klikk: hold brikken valgt slik at spilleren kan klikke en grønn målrute
      draw();
    }
  }

  function onSquarePointerDown(sq, e) {
    if (e.button !== 0 || model.get("thinking")) return;
    const legal = model.get("legal_moves") || {};

    // Hvis vi allerede har valgt en brikke og klikker en lovlig målrute -> utfør trekk!
    if (selectedSq !== null) {
      const selTargets = legal[String(selectedSq)] || [];
      if (selTargets.includes(sq)) {
        e.preventDefault();
        submitMove(selectedSq, sq);
        return;
      }
    }

    // Ellers: hvis ruten har en av spillerens brikker med lovlige trekk -> velg & start dra
    const targets = legal[String(sq)];
    if (targets && targets.length > 0) {
      e.preventDefault();
      selectedSq = sq;
      dragState = {
        fromSq: sq,
        startX: e.clientX,
        startY: e.clientY,
        moved: false,
        ghostEl: null,
        hoverSq: -1,
      };
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerUp);
      window.addEventListener("pointercancel", onPointerUp);
      draw();
    } else {
      selectedSq = null;
      draw();
    }
  }

  function draw() {
    const n = model.get("board_size");
    const flipped = model.get("flipped");
    const pieces = localOverridePieces || model.get("pieces") || [];
    const legal = model.get("legal_moves") || {};
    const lastMove = model.get("last_move") || [];
    const hintMove = model.get("hint_move") || [];
    const checkSq = model.get("check_sq");
    const thinking = model.get("thinking");

    const sqPx = n === 5 ? 70 : 54;
    const fontSize = Math.round(sqPx * 0.76);
    boardEl.style.gridTemplateColumns = `repeat(${n}, ${sqPx}px)`;
    boardEl.style.gridTemplateRows = `repeat(${n}, ${sqPx}px)`;
    boardEl.innerHTML = "";

    const activeTargets = selectedSq !== null ? (legal[String(selectedSq)] || []) : [];

    for (let dr = 0; dr < n; dr++) {
      const row = flipped ? dr : (n - 1 - dr);
      for (let dc = 0; dc < n; dc++) {
        const col = flipped ? (n - 1 - dc) : dc;
        const sq = row * n + col;
        const isLight = (row + col) % 2 === 1;
        const sym = pieces[sq] || "";
        const isLast = lastMove.includes(sq);
        const isHint = hintMove.includes(sq);
        const isSelected = selectedSq === sq;
        const isTarget = activeTargets.includes(sq);
        const isMovable = !thinking && Boolean(legal[String(sq)] && legal[String(sq)].length > 0);

        const sqEl = document.createElement("div");
        const classes = ["sb-sq"];
        if (isLast) classes.push(isLight ? "last-light" : "last-dark");
        else classes.push(isLight ? "light" : "dark");
        if (isSelected) classes.push("selected");
        if (isHint) classes.push("hint");
        if (sq === checkSq) classes.push("in-check");
        if (isMovable) classes.push("movable");
        if (isTarget) classes.push("target");
        if (dragState && dragState.moved && dragState.hoverSq === sq && isTarget) {
          classes.push("drop-hover");
        }
        sqEl.className = classes.join(" ");

        // Koordinater på venstre og nederste kant
        if (dc === 0) {
          const rLbl = document.createElement("span");
          rLbl.className = "sb-coord-rank";
          rLbl.textContent = String(row + 1);
          sqEl.appendChild(rLbl);
        }
        if (dr === n - 1) {
          const fLbl = document.createElement("span");
          fLbl.className = "sb-coord-file";
          fLbl.textContent = String.fromCharCode(97 + col);
          sqEl.appendChild(fLbl);
        }

        // Brikke
        if (sym) {
          const pEl = document.createElement("span");
          const pClasses = ["sb-piece", isWhitePiece(sym) ? "white" : "black"];
          if (dragState && dragState.moved && dragState.fromSq === sq) {
            pClasses.push("dragging-origin");
          }
          pEl.className = pClasses.join(" ");
          pEl.style.fontSize = fontSize + "px";
          pEl.textContent = GLYPHS[sym] || "";
          sqEl.appendChild(pEl);
        }

        // Lovlig målrute-indikator (prikk på tom rute, ring rundt fiendtlig brikke)
        if (isTarget) {
          const ind = document.createElement("div");
          ind.className = sym ? "sb-ring" : "sb-dot";
          sqEl.appendChild(ind);
        }

        sqEl.addEventListener("pointerdown", (e) => onSquarePointerDown(sq, e));
        boardEl.appendChild(sqEl);
      }
    }

    // Oppdater sidepanel
    const hasEval = model.get("has_eval");
    const wEval = model.get("white_eval");
    const evalPct = hasEval ? Math.max(2, Math.min(98, (wEval + 1) * 50)) : 50;
    const evalTxt = hasEval ? (wEval >= 0 ? "+" : "") + wEval.toFixed(2) : "—";
    const topMoves = model.get("top_moves") || [];
    const moveHist = model.get("move_history") || [];

    const movePairs = [];
    for (let i = 0; i < moveHist.length; i += 2) {
      const no = Math.floor(i / 2) + 1;
      const w = moveHist[i];
      const b = moveHist[i + 1] || "";
      movePairs.push(`${no}. ${w} ${b}`.trim());
    }

    const topHtml = topMoves.length
      ? `<div class="sb-thoughts"><b>Botens topp 3 vurderinger:</b><ul>` +
        topMoves.map((m) => `<li><code>${m.uci}</code> — ${m.visits} besøk (${m.pct}%)</li>`).join("") +
        `</ul></div>`
      : "";

    panel.innerHTML = `
      <div class="sb-status">${model.get("status_text")}</div>
      <div>
        <div class="sb-eval-label">
          <span>Botens vurdering (Hvit)</span>
          <b>${evalTxt}</b>
        </div>
        <div class="sb-eval-bar">
          <div class="sb-eval-fill" style="width:${evalPct.toFixed(1)}%"></div>
        </div>
      </div>
      <div class="sb-btns">
        <button class="sb-btn" data-cmd="hint" ${thinking ? "disabled" : ""}>💡 Tips</button>
        <button class="sb-btn" data-cmd="undo" ${thinking ? "disabled" : ""}>↩ Angre</button>
        <button class="sb-btn" data-cmd="flip" ${thinking ? "disabled" : ""}>⇅ Bytt side</button>
        <button class="sb-btn" data-cmd="reset" ${thinking ? "disabled" : ""}>↻ Nytt parti</button>
      </div>
      ${topHtml}
      <div class="sb-moves"><b>Trekk:</b> ${movePairs.length ? movePairs.join(" &nbsp; ") : "(dra eller klikk en brikke for å starte!)"}</div>
    `;

    panel.querySelectorAll(".sb-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedSq = null;
        model.send({ type: btn.dataset.cmd });
      });
    });
  }

  model.on("change:pieces", () => {
    localOverridePieces = null;
    selectedSq = null;
    draw();
  });
  for (const key of ["board_size", "flipped", "legal_moves", "last_move", "check_sq", "hint_move", "status_text", "thinking", "white_eval", "has_eval", "top_moves", "move_history"]) {
    model.on("change:" + key, draw);
  }

  draw();
  return () => cleanupDrag();
}
"""


def _state_to_piece_list(state: Any) -> List[str]:
    """Konverterer 5x5- eller 8x8-brettet til en flat liste med brikkebokstaver ('P', 'q', '')."""
    if isinstance(state, GardnerState):
        return ["" if p == EMPTY else PIECE_TO_CHAR[p] for p in state.board]
    result: List[str] = []
    for sq in range(64):
        piece = state.board.piece_at(sq)
        result.append(piece.symbol() if piece is not None else "")
    return result


def _state_legal_move_map(state: Any) -> Dict[str, List[int]]:
    """Returnerer `{str(from_sq): [to_sq, ...]}` for alle lovlige trekk i stillingen."""
    mapping: Dict[str, List[int]] = {}
    if isinstance(state, GardnerState):
        for from_sq, to_sq in state.get_legal_moves():
            key = str(from_sq)
            mapping.setdefault(key, []).append(to_sq)
        return mapping

    for move in state.board.legal_moves:
        key = str(move.from_square)
        targets = mapping.setdefault(key, [])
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
    """Konverterer `(from_sq, to_sq)` fra dra-og-slipp til lovlig kanonisk action (auto-dronning)."""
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
    # Ved bondeforvandling velger vi dronning automatisk for smidig dra-og-slipp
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
    """Lager en enkel SVG-visning av 5x5-brettet (nyttig for eksport/rapporter)."""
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


def _format_top_moves(state: Any, res: MCTSResult, k: int = 3) -> List[Dict[str, Any]]:
    total = max(1, sum(res.visit_counts.values()))
    ranked = sorted(res.visit_counts.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [
        {"uci": format_action(state, a), "visits": int(n), "pct": int(round(n / total * 100))}
        for a, n in ranked
    ]


def create_chess_widget(
    model: AlphaZeroNet,
    board_mode: str = "8x8",
    human_side: str = "white",
    num_simulations: int = 150,
    c_puct: float = 1.5,
) -> Any:
    """Oppretter et dra-og-slipp + klikk-sjakkbrett (`anywidget`) koblet direkte til boten!"""
    import anywidget
    import traitlets

    mode = board_mode.strip().lower()
    if mode not in ("8x8", "5x5"):
        raise ValueError(f"Ugyldig board_mode={board_mode!r}. Velg '8x8' eller '5x5'.")

    def _new_initial_state() -> Any:
        if mode == "8x8":
            from sjakkbot.chess8x8 import Chess8x8State

            return Chess8x8State.initial()
        return GardnerState.initial()

    class ChessBoardWidget(anywidget.AnyWidget):
        _esm = _CHESS_WIDGET_ESM

        board_size = traitlets.Int(8 if mode == "8x8" else 5).tag(sync=True)
        flipped = traitlets.Bool(False).tag(sync=True)
        pieces = traitlets.List([]).tag(sync=True)
        legal_moves = traitlets.Dict({}).tag(sync=True)
        last_move = traitlets.List([]).tag(sync=True)
        check_sq = traitlets.Int(-1).tag(sync=True)
        hint_move = traitlets.List([]).tag(sync=True)
        status_text = traitlets.Unicode("").tag(sync=True)
        thinking = traitlets.Bool(False).tag(sync=True)
        white_eval = traitlets.Float(0.0).tag(sync=True)
        has_eval = traitlets.Bool(False).tag(sync=True)
        top_moves = traitlets.List([]).tag(sync=True)
        move_history = traitlets.List([]).tag(sync=True)

        def __init__(self) -> None:
            super().__init__()
            self._model = model
            self._mcts = MCTS.from_model(
                model,
                config=MCTSConfig(num_simulations=num_simulations, c_puct=c_puct, use_amp=False),
                rng=np.random.default_rng(),
            )
            self._human_color = WHITE if human_side.strip().lower() in ("white", "hvit", "w") else BLACK
            self._state: Any = _new_initial_state()
            self._stack: List[Tuple[Any, List[int]]] = []
            self._moves: List[str] = []
            self._last_move_squares: List[int] = []
            self.on_msg(self._handle_frontend_msg)
            self._sync_ui(f"Din tur ({'Hvit' if self._human_color == WHITE else 'Sort'}) — dra eller klikk en brikke!")
            if self._state.turn != self._human_color:
                self._play_bot_turn()

        def _sync_ui(self, status: Optional[str] = None) -> None:
            self.flipped = self._human_color == BLACK
            self.pieces = _state_to_piece_list(self._state)
            self.last_move = list(self._last_move_squares)
            self.check_sq = _state_check_square(self._state)
            self.move_history = list(self._moves)

            if self._state.is_terminal():
                self.legal_moves = {}
                winner = self._state.get_winner()
                reason = self._state.get_termination_reason()
                if winner == 0:
                    self.status_text = f"Partiet endte REMIS ({reason})!"
                elif winner == self._human_color:
                    self.status_text = f"Gratulerer — DU VANT ({reason})!"
                else:
                    self.status_text = f"Boten vant ({reason})!"
            else:
                if self._state.turn == self._human_color and not self.thinking:
                    self.legal_moves = _state_legal_move_map(self._state)
                else:
                    self.legal_moves = {}
                if status is not None:
                    self.status_text = status

        def _play_bot_turn(self) -> None:
            if self._state.is_terminal():
                return
            self.thinking = True
            self.legal_moves = {}
            self.hint_move = []
            self.status_text = f"Boten tenker ({num_simulations} simuleringer)..."

            res = self._mcts.search(self._state, add_noise=False)
            action = res.select_action(temperature=0.0)
            uci = format_action(self._state, action)
            move_squares = _action_to_squares(self._state, action)

            self.top_moves = _format_top_moves(self._state, res, k=3)
            self.white_eval = float(res.root_value if self._state.turn == WHITE else -res.root_value)
            self.has_eval = True

            self._stack.append((self._state, list(self._last_move_squares)))
            self._state = self._state.step(action)
            self._moves.append(uci)
            self._last_move_squares = move_squares
            self.thinking = False
            self._sync_ui(f"Boten spilte {uci} — din tur!")

        def _handle_frontend_msg(self, _widget: Any, content: Dict[str, Any], _buffers: Any) -> None:
            msg_type = content.get("type")

            if msg_type == "move":
                if self.thinking or self._state.is_terminal() or self._state.turn != self._human_color:
                    self._sync_ui()
                    return
                from_sq = int(content["from"])
                to_sq = int(content["to"])
                action = _squares_to_action(self._state, from_sq, to_sq)
                if action is None:
                    self._sync_ui("Ulovlig trekk — prøv et av de grønne feltene!")
                    return

                uci = format_action(self._state, action)
                move_squares = _action_to_squares(self._state, action)
                self._stack.append((self._state, list(self._last_move_squares)))
                self._state = self._state.step(action)
                self._moves.append(uci)
                self._last_move_squares = move_squares
                self.hint_move = []
                self._sync_ui(f"Du spilte {uci}")
                if not self._state.is_terminal():
                    self._play_bot_turn()

            elif msg_type == "undo":
                if self.thinking or not self._stack:
                    return
                steps = 2 if (len(self._stack) >= 2 and self._state.turn == self._human_color) else 1
                for _ in range(steps):
                    if self._stack:
                        prev_state, prev_last = self._stack.pop()
                        self._state = prev_state
                        self._last_move_squares = prev_last
                    if self._moves:
                        self._moves.pop()
                self.hint_move = []
                self.top_moves = []
                self._sync_ui("Angret siste trekk — din tur!")

            elif msg_type == "hint":
                if self.thinking or self._state.is_terminal():
                    return
                self.thinking = True
                self.status_text = "Beregner tips..."
                res = self._mcts.search(self._state, add_noise=False)
                best_action = res.select_action(temperature=0.0)
                best_uci = format_action(self._state, best_action)
                self.hint_move = _action_to_squares(self._state, best_action)
                self.top_moves = _format_top_moves(self._state, res, k=3)
                self.white_eval = float(res.root_value if self._state.turn == WHITE else -res.root_value)
                self.has_eval = True
                self.thinking = False
                self._sync_ui(f"Tips: {best_uci} (markert i blått)")

            elif msg_type == "flip":
                if self.thinking:
                    return
                self._human_color = -self._human_color
                self.hint_move = []
                self._sync_ui(f"Du spiller nå som {'Hvit' if self._human_color == WHITE else 'Sort'}!")
                if not self._state.is_terminal() and self._state.turn != self._human_color:
                    self._play_bot_turn()

            elif msg_type == "reset":
                if self.thinking:
                    return
                self._state = _new_initial_state()
                self._stack.clear()
                self._moves.clear()
                self._last_move_squares = []
                self.hint_move = []
                self.top_moves = []
                self.has_eval = False
                self._sync_ui(f"Nytt {mode}-parti! Du er {'Hvit' if self._human_color == WHITE else 'Sort'}.")
                if self._state.turn != self._human_color:
                    self._play_bot_turn()

    return ChessBoardWidget()


def play_board(
    model: AlphaZeroNet,
    board_mode: str = "8x8",
    human_side: str = "white",
    num_simulations: int = 150,
    c_puct: float = 1.5,
) -> Any:
    """Viser det interaktive dra-og-slipp-brettet direkte i Colab/VS Code."""
    return create_chess_widget(
        model=model,
        board_mode=board_mode,
        human_side=human_side,
        num_simulations=num_simulations,
        c_puct=c_puct,
    )


def play_interactive(
    model: AlphaZeroNet,
    board_mode: str = "8x8",
    human_side: str = "white",
    num_simulations: int = 150,
    c_puct: float = 1.5,
) -> Any:
    """Bakoverkompatibelt alias som viser dra-og-slipp-sjakkbrettet direkte."""
    from IPython.display import display

    widget = play_board(
        model=model,
        board_mode=board_mode,
        human_side=human_side,
        num_simulations=num_simulations,
        c_puct=c_puct,
    )
    display(widget)
    return widget
