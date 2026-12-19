"""Interaktivt drag-and-drop sjakkbrett i nettleseren (virker fra Colab i VS Code!).

Hvorfor nettleser-app i stedet for `ipywidgets`?
Google Colab-utvidelsen i VS Code rendrer ikke Colabs `ipywidgets`-bro, slik at
widget-baserte brett ofte blir helt blanke i VS Code. Her starter vi i stedet en
lettvekts lokal Python-HTTP-server (kun innebygd `http.server` — null ekstra
pip-pakker!) inne i samme Colab-prosess (deler GPU-modellen direkte i minnet) og
åpner en gratis, kontofri Cloudflare Quick Tunnel (`https://...trycloudflare.com`).

Da får du et ekte Lichess/Chess.com-aktig drag-and-drop-brett i din vanlige
nettleser, med både **8×8** og **5×5**, live evalueringsbar, botens topp 3
vurderinger, tips, angre og justerbar tenkestyrke!
"""

from __future__ import annotations

import copy
import json
import os
import platform
import re
import subprocess
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
from sjakkbot.model import AlphaZeroNet, prepare_5x5_model_for_8x8

_FILLED_GLYPHS = {
    PAWN: "♟",
    KNIGHT: "♞",
    BISHOP: "♝",
    ROOK: "♜",
    QUEEN: "♛",
    KING: "♚",
}

_GARDNER_PIECE_TO_CODE: Dict[int, str] = {
    EMPTY: "",
    PAWN: "P",
    KNIGHT: "N",
    BISHOP: "B",
    ROOK: "R",
    QUEEN: "Q",
    KING: "K",
    -PAWN: "p",
    -KNIGHT: "n",
    -BISHOP: "b",
    -ROOK: "r",
    -QUEEN: "q",
    -KING: "k",
}

_ACTIVE_APP: Optional["ChessWebApp"] = None


def _has_python_chess() -> bool:
    try:
        import chess  # noqa: F401

        return True
    except ImportError:
        return False


def _state_to_piece_codes(state: Any) -> List[str]:
    """Konverterer 5x5- eller 8x8-brettet til en flat liste med brikkekoder ('P','k','')."""
    if isinstance(state, GardnerState):
        return [_GARDNER_PIECE_TO_CODE[p] for p in state.board]
    result: List[str] = []
    for sq in range(64):
        piece = state.board.piece_at(sq)
        result.append(piece.symbol() if piece is not None else "")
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
                style = (
                    'fill="#ffffff" stroke="#1a1a1a" stroke-width="1.6" paint-order="stroke"'
                    if piece > 0
                    else 'fill="#1a1a1a"'
                )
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


class ChessGameSession:
    """Trådsikker sjakksesjon som kobler nettleserens drag-and-drop-UI til AlphaZero-modellen."""

    def __init__(
        self,
        model: AlphaZeroNet,
        board_mode: str = "8x8",
        human_side: str = "white",
        num_simulations: int = 150,
        c_puct: float = 1.5,
        calibrate_8x8: bool = False,
        model_8x8: Optional[AlphaZeroNet] = None,
    ) -> None:
        self.supports_8x8 = _has_python_chess()
        self.mode = board_mode.strip().lower()
        if self.mode not in ("8x8", "5x5"):
            raise ValueError(f"Ugyldig board_mode={board_mode!r}. Velg '8x8' eller '5x5'.")
        if self.mode == "8x8" and not self.supports_8x8:
            raise RuntimeError("8x8 krever 'python-chess'. Kjør `!pip install -q chess` først.")

        self.model_5x5 = model
        if model_8x8 is not None:
            self.model_8x8 = model_8x8
        elif calibrate_8x8 and self.supports_8x8:
            from sjakkbot.chess8x8 import Chess8x8State

            cloned = copy.deepcopy(model)
            prepare_5x5_model_for_8x8(cloned, calibration_states=[Chess8x8State.initial()])
            self.model_8x8 = cloned
        else:
            self.model_8x8 = model

        self.c_puct = float(c_puct)
        self.num_simulations = max(8, min(1000, int(num_simulations)))
        self.human_color = WHITE if human_side.strip().lower() in ("white", "hvit", "w") else BLACK
        self._lock = threading.Lock()
        self._rng = np.random.default_rng()

        self.state: Any = self._new_initial_state()
        self.stack: List[Tuple[Any, List[int]]] = []
        self.move_history: List[str] = []
        self.last_move_squares: List[int] = []
        self.hint_squares: List[int] = []
        self.white_eval: Optional[float] = None
        self.top_moves: List[Dict[str, Any]] = []
        self.status_text: str = self._default_status()

    def _default_status(self) -> str:
        side = "Hvit" if self.human_color == WHITE else "Sort"
        if self.state.turn == self.human_color:
            return f"Din tur ({side}) — dra eller klikk en brikke!"
        return f"Du spiller {side} — boten gjør første trekk..."

    def _new_initial_state(self) -> Any:
        if self.mode == "8x8":
            from sjakkbot.chess8x8 import Chess8x8State

            return Chess8x8State.initial()
        return GardnerState.initial()

    def _active_model(self) -> AlphaZeroNet:
        return self.model_8x8 if self.mode == "8x8" else self.model_5x5

    def _run_mcts(self, state: Any) -> MCTSResult:
        mcts = MCTS.from_model(
            self._active_model(),
            config=MCTSConfig(num_simulations=self.num_simulations, c_puct=self.c_puct, use_amp=False),
            rng=self._rng,
        )
        return mcts.search(state, add_noise=False)

    def _snapshot_unlocked(self, error: Optional[str] = None) -> Dict[str, Any]:
        terminal = bool(self.state.is_terminal())
        board_size = 8 if self.mode == "8x8" else 5
        human_turn = (not terminal) and (self.state.turn == self.human_color)
        legal_moves = (
            {str(k): v for k, v in _state_legal_move_map(self.state).items()}
            if human_turn
            else {}
        )

        status = self.status_text
        if terminal:
            winner = self.state.get_winner()
            reason = self.state.get_termination_reason()
            if winner == 0:
                status = f"Partiet endte REMIS ({reason})!"
            elif winner == self.human_color:
                status = f"Gratulerer — DU VANT ({reason})!"
            else:
                status = f"Boten vant ({reason})!"

        payload: Dict[str, Any] = {
            "mode": self.mode,
            "board_size": board_size,
            "pieces": _state_to_piece_codes(self.state),
            "human_color": int(self.human_color),
            "turn": int(self.state.turn),
            "flipped": bool(self.human_color == BLACK),
            "legal_moves": legal_moves,
            "last_move": list(self.last_move_squares),
            "hint": list(self.hint_squares),
            "check_sq": _state_check_square(self.state),
            "terminal": terminal,
            "bot_turn": bool((not terminal) and (self.state.turn != self.human_color)),
            "status": status,
            "eval": self.white_eval,
            "top_moves": list(self.top_moves),
            "moves": list(self.move_history),
            "num_simulations": self.num_simulations,
            "can_undo": bool(self.stack),
            "supports_8x8": self.supports_8x8,
        }
        if error:
            payload["error"] = error
        return payload

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def human_move(self, from_sq: int, to_sq: int) -> Dict[str, Any]:
        with self._lock:
            if self.state.is_terminal() or self.state.turn != self.human_color:
                return self._snapshot_unlocked(error="Det er ikke din tur akkurat nå.")
            action = _squares_to_action(self.state, int(from_sq), int(to_sq))
            if action is None:
                return self._snapshot_unlocked(error="Ulovlig trekk.")

            uci = format_action(self.state, action)
            move_squares = _action_to_squares(self.state, action)
            self.stack.append((self.state, list(self.last_move_squares)))
            self.state = self.state.step(action)
            self.move_history.append(uci)
            self.last_move_squares = move_squares
            self.hint_squares = []
            self.status_text = f"Du spilte {uci}"
            return self._snapshot_unlocked()

    def bot_move(self) -> Dict[str, Any]:
        with self._lock:
            if self.state.is_terminal() or self.state.turn == self.human_color:
                return self._snapshot_unlocked()

            res = self._run_mcts(self.state)
            action = res.select_action(temperature=0.0)
            uci = format_action(self.state, action)
            move_squares = _action_to_squares(self.state, action)

            self.top_moves = _format_top_moves(self.state, res, k=3)
            self.white_eval = float(res.root_value if self.state.turn == WHITE else -res.root_value)

            self.stack.append((self.state, list(self.last_move_squares)))
            self.state = self.state.step(action)
            self.move_history.append(uci)
            self.last_move_squares = move_squares
            self.hint_squares = []
            self.status_text = f"Boten spilte {uci} — din tur!"
            return self._snapshot_unlocked()

    def hint(self) -> Dict[str, Any]:
        with self._lock:
            if self.state.is_terminal():
                return self._snapshot_unlocked()
            res = self._run_mcts(self.state)
            best_action = res.select_action(temperature=0.0)
            best_uci = format_action(self.state, best_action)
            self.hint_squares = _action_to_squares(self.state, best_action)
            self.top_moves = _format_top_moves(self.state, res, k=3)
            self.white_eval = float(res.root_value if self.state.turn == WHITE else -res.root_value)
            self.status_text = f"Tips: {best_uci} (markert i blått)"
            return self._snapshot_unlocked()

    def undo(self) -> Dict[str, Any]:
        with self._lock:
            if not self.stack:
                self.status_text = "Ingen trekk å angre ennå."
                return self._snapshot_unlocked()
            if len(self.stack) == 1 and self.state.turn == self.human_color and not self.state.is_terminal():
                self.status_text = "Ingen egne trekk å angre ennå."
                return self._snapshot_unlocked()

            steps = 2 if (len(self.stack) >= 2 and self.state.turn == self.human_color) else 1
            for _ in range(steps):
                if self.stack:
                    prev_state, prev_last = self.stack.pop()
                    self.state = prev_state
                    self.last_move_squares = prev_last
                if self.move_history:
                    self.move_history.pop()
            self.hint_squares = []
            self.top_moves = []
            self.status_text = "Angret siste trekk — din tur!"
            return self._snapshot_unlocked()

    def flip(self) -> Dict[str, Any]:
        with self._lock:
            self.human_color = -self.human_color
            self.hint_squares = []
            side = "Hvit" if self.human_color == WHITE else "Sort"
            self.status_text = f"Du spiller nå som {side}!"
            return self._snapshot_unlocked()

    def reset(
        self,
        board_mode: Optional[str] = None,
        num_simulations: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if board_mode is not None:
                new_mode = board_mode.strip().lower()
                if new_mode not in ("8x8", "5x5"):
                    return self._snapshot_unlocked(error=f"Ugyldig brettmodus: {board_mode}")
                if new_mode == "8x8" and not self.supports_8x8:
                    return self._snapshot_unlocked(error="python-chess er ikke installert for 8x8.")
                self.mode = new_mode
            if num_simulations is not None:
                self.num_simulations = max(8, min(1000, int(num_simulations)))

            self.state = self._new_initial_state()
            self.stack.clear()
            self.move_history.clear()
            self.last_move_squares = []
            self.hint_squares = []
            self.top_moves = []
            self.white_eval = None
            self.status_text = self._default_status()
            return self._snapshot_unlocked()

    def set_simulations(self, num_simulations: int) -> Dict[str, Any]:
        with self._lock:
            self.num_simulations = max(8, min(1000, int(num_simulations)))
            return self._snapshot_unlocked()


def _verify_tunnel_url(
    url: str,
    timeout: float = 15.0,
    probe_path: str = "/api/state",
    expected_key: str = "board_size",
) -> bool:
    """Verifiserer ende-til-ende at den offentlige tunnel-lenken faktisk svarer med HTTP 200 JSON."""
    deadline = time.monotonic() + timeout
    probe_url = f"{url.rstrip('/')}{probe_path}"
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(
                probe_url,
                headers={"User-Agent": "Sjakkbot-HealthCheck/1.0"},
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if expected_key in data:
                        return True
        except Exception:
            pass
        time.sleep(0.8)
    return False


def _terminate_proc(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _start_gradio_tunnel(port: int) -> Tuple[Optional[subprocess.Popen[str]], str]:
    """Bruker Colabs forhåndsinstallerte Gradio FRP-tunnel (`*.gradio.live`, wildcard DNS)."""
    import inspect
    import secrets

    from gradio.networking import setup_tunnel

    sig = inspect.signature(setup_tunnel)
    kwargs: Dict[str, Any] = {
        "local_host": "127.0.0.1",
        "local_port": port,
        "share_token": secrets.token_urlsafe(32),
    }
    if "share_server_address" in sig.parameters:
        kwargs["share_server_address"] = None
    if "share_server_tls_certificate" in sig.parameters:
        kwargs["share_server_tls_certificate"] = None
    url = str(setup_tunnel(**kwargs)).rstrip("/")
    if not url.startswith("http"):
        raise RuntimeError(f"Uventet Gradio-URL: {url!r}")
    return None, url


def _start_localhost_run_tunnel(
    port: int, timeout: float = 15.0
) -> Tuple[subprocess.Popen[str], str]:
    """Bruker innebygd `ssh` mot `localhost.run` (`*.lhr.life`, wildcard DNS, null nedlasting)."""
    import shutil

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise RuntimeError("Fant ikke 'ssh' på systemet.")

    proc = subprocess.Popen(
        [
            ssh_bin,
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=25",
            "-o",
            "ConnectTimeout=8",
            "-R",
            f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_holder: List[str] = []
    recent_lines: List[str] = []
    url_event = threading.Event()
    pattern = re.compile(r"https://[a-z0-9-]+\.lhr\.life")

    def _drain_logs() -> None:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            if len(recent_lines) < 40:
                recent_lines.append(line.strip())
            if not url_holder:
                m = pattern.search(line)
                if m:
                    url_holder.append(m.group(0))
                    url_event.set()

    threading.Thread(target=_drain_logs, daemon=True).start()

    if not url_event.wait(timeout=timeout):
        _terminate_proc(proc)
        tail = " | ".join(recent_lines[-4:])
        raise RuntimeError(f"localhost.run svarte ikke innen {timeout:.0f}s ({tail}).")

    return proc, url_holder[0]


def _ensure_cloudflared_binary() -> str:
    """Finner eller laster ned Cloudflare Quick Tunnel-binæren til /tmp/cloudflared."""
    import shutil

    existing = shutil.which("cloudflared")
    if existing:
        return existing

    target = "/tmp/cloudflared"
    if os.path.exists(target) and os.access(target, os.X_OK):
        return target

    if platform.system().lower() != "linux":
        raise RuntimeError(f"Automatisk cloudflared-nedlasting støtter kun Linux/Colab (fant {platform.system()}).")

    machine = platform.machine().lower()
    arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
    tmp_path = target + ".part"
    urllib.request.urlretrieve(url, tmp_path)
    os.chmod(tmp_path, 0o755)
    os.replace(tmp_path, target)
    return target


def _start_cloudflare_tunnel(port: int, timeout: float = 25.0) -> Tuple[subprocess.Popen[str], str]:
    """Starter en gratis, kontofri `trycloudflare.com`-tunnel mot lokal port."""
    binary = _ensure_cloudflared_binary()
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_holder: List[str] = []
    recent_lines: List[str] = []
    url_event = threading.Event()
    ready_event = threading.Event()
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

    def _drain_logs() -> None:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            if len(recent_lines) < 40:
                recent_lines.append(line.strip())
            if not url_holder:
                m = pattern.search(line)
                if m:
                    url_holder.append(m.group(0))
                    url_event.set()
            if "registered tunnel connection" in line.lower():
                ready_event.set()

    threading.Thread(target=_drain_logs, daemon=True).start()

    if not url_event.wait(timeout=timeout):
        _terminate_proc(proc)
        tail = " | ".join(recent_lines[-5:])
        raise RuntimeError(f"Cloudflare-tunnel svarte ikke innen {timeout:.0f}s ({tail}).")

    ready_event.wait(timeout=5.0)
    return proc, url_holder[0]


def _start_verified_tunnel(
    port: int,
    timeout: float = 25.0,
    probe_path: str = "/api/state",
    expected_key: str = "board_size",
) -> Tuple[str, Optional[subprocess.Popen[str]], str]:
    """Prøver wildcard-DNS-tunneler først (`gradio.live` -> `lhr.life` -> `trycloudflare.com`)
    og bekrefter live HTTP 200 JSON før lenken returneres til brukeren!"""
    errors: List[str] = []

    providers = [
        ("gradio.live", lambda: _start_gradio_tunnel(port), 12.0, 0.0),
        ("lhr.life", lambda: _start_localhost_run_tunnel(port, timeout=min(15.0, timeout)), 12.0, 0.0),
        ("trycloudflare.com", lambda: _start_cloudflare_tunnel(port, timeout=timeout), 20.0, 4.0),
    ]

    for name, starter, verify_timeout, extra_dns_wait in providers:
        proc: Optional[subprocess.Popen[str]] = None
        try:
            proc, url = starter()
            if _verify_tunnel_url(
                url,
                timeout=verify_timeout,
                probe_path=probe_path,
                expected_key=expected_key,
            ):
                if extra_dns_wait > 0:
                    time.sleep(extra_dns_wait)
                return name, proc, url
            _terminate_proc(proc)
            errors.append(f"{name}: lenken {url} svarte ikke på HTTP 200-sjekk")
        except Exception as exc:
            _terminate_proc(proc)
            errors.append(f"{name}: {exc}")

    raise RuntimeError(" | ".join(errors))


def _make_request_handler(session: ChessGameSession) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/", "/index.html"):
                    self._send_bytes(_CHESS_WEB_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(session.snapshot())
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                if path == "/api/move":
                    self._send_json(session.human_move(body["from_sq"], body["to_sq"]))
                elif path == "/api/bot_move":
                    self._send_json(session.bot_move())
                elif path == "/api/hint":
                    self._send_json(session.hint())
                elif path == "/api/undo":
                    self._send_json(session.undo())
                elif path == "/api/flip":
                    self._send_json(session.flip())
                elif path == "/api/reset":
                    self._send_json(
                        session.reset(
                            board_mode=body.get("mode"),
                            num_simulations=body.get("num_simulations"),
                        )
                    )
                elif path == "/api/config":
                    self._send_json(session.set_simulations(body["num_simulations"]))
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return _Handler


class ChessWebApp:
    """Bakgrunnsserver + verifisert HTTPS-tunnel for drag-and-drop sjakkbrettet."""

    def __init__(
        self,
        session: ChessGameSession,
        use_tunnel: bool = True,
        tunnel_timeout: float = 25.0,
    ) -> None:
        self.session = session
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_request_handler(session))
        self.port: int = int(self.server.server_address[1])
        self.local_url: str = f"http://127.0.0.1:{self.port}"
        self.public_url: Optional[str] = None
        self.tunnel_provider: Optional[str] = None
        self.tunnel_error: Optional[str] = None
        self._tunnel_proc: Optional[subprocess.Popen[str]] = None

        self._server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._server_thread.start()

        if use_tunnel:
            try:
                self.tunnel_provider, self._tunnel_proc, self.public_url = _start_verified_tunnel(
                    self.port, timeout=tunnel_timeout
                )
            except Exception as exc:
                self.tunnel_error = str(exc)

    def stop(self) -> None:
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
        _terminate_proc(self._tunnel_proc)
        self._tunnel_proc = None


def play_board(
    model: AlphaZeroNet,
    board_mode: str = "8x8",
    human_side: str = "white",
    num_simulations: int = 150,
    c_puct: float = 1.5,
    calibrate_8x8: bool = False,
    use_tunnel: bool = True,
) -> ChessWebApp:
    """Starter det interaktive drag-and-drop sjakkbrettet i nettleseren via verifisert HTTPS-lenke."""
    global _ACTIVE_APP
    if _ACTIVE_APP is not None:
        _ACTIVE_APP.stop()
        _ACTIVE_APP = None

    session = ChessGameSession(
        model=model,
        board_mode=board_mode,
        human_side=human_side,
        num_simulations=num_simulations,
        c_puct=c_puct,
        calibrate_8x8=calibrate_8x8,
    )
    app = ChessWebApp(session=session, use_tunnel=use_tunnel)
    _ACTIVE_APP = app

    url = app.public_url or app.local_url
    if app.public_url:
        print(
            f"♟️  Sjakkbrettet er klart og verifisert (via {app.tunnel_provider})!\n"
            f"    Klikk lenken for å spille i nettleseren:\n    {app.public_url}"
        )
        print("    (Du kan både dra brikkene og klikke, og bytte mellom 8x8 og 5x5 rett i nettleseren!)")
    else:
        print(f"⚠️  Kunne ikke åpne offentlig tunnel ({app.tunnel_error}).")
        print(f"    Lokal server kjører på: {app.local_url}")

    try:
        from IPython.display import HTML, display

        if app.public_url:
            display(
                HTML(
                    f"""
                    <div style="margin:10px 0;padding:14px 18px;border-radius:10px;
                                background:#1e293b;border:1px solid #334155;color:#f8fafc;
                                font-family:system-ui,-apple-system,sans-serif;max-width:560px;">
                      <div style="font-size:15px;font-weight:700;margin-bottom:8px;">
                        ♟️ AlphaZero Sjakkbot ({board_mode}) — klar og verifisert ({app.tunnel_provider})!
                      </div>
                      <a href="{url}" target="_blank" rel="noopener noreferrer"
                         style="display:inline-block;padding:10px 18px;border-radius:8px;
                                background:#22c55e;color:#052e16;font-weight:700;
                                text-decoration:none;font-size:14px;">
                        Åpne drag-and-drop sjakkbrett i nettleseren ↗
                      </a>
                      <div style="margin-top:8px;font-size:12px;color:#94a3b8;">
                        Lenke: <a href="{url}" target="_blank" rel="noopener noreferrer"
                                  style="color:#7dd3fc;">{url}</a>
                      </div>
                    </div>
                    """
                )
            )
    except Exception:
        pass

    return app


play_interactive = play_board


# ---------------------------------------------------------------------------
# Komplett selvstendig HTML + CSS + JS for drag-and-drop sjakkbrettet
# ---------------------------------------------------------------------------

_CHESS_WEB_HTML = r"""<!DOCTYPE html>
<html lang="no">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AlphaZero Sjakkbot</title>
  <style>
    :root {
      --bg: #161512;
      --panel: #262421;
      --panel-border: #3a3732;
      --text: #ecebe8;
      --muted: #a6a29a;
      --accent: #81b64c;
      --light-sq: #eeeed2;
      --dark-sq: #769656;
    }
    * { box-sizing: border-box; user-select: none; -webkit-user-select: none; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 18px;
    }
    .app {
      display: flex;
      gap: 24px;
      align-items: flex-start;
      flex-wrap: wrap;
      justify-content: center;
      max-width: 1020px;
      width: 100%;
    }
    .board-stage {
      display: flex;
      gap: 12px;
      align-items: stretch;
    }
    /* Vertikal evalueringsbar (Lichess/Chess.com-stil) */
    .eval-wrap {
      width: 24px;
      border-radius: 6px;
      overflow: hidden;
      background: #2f2d2a;
      border: 1px solid #444;
      display: flex;
      flex-direction: column;
      justify-content: flex-end;
      position: relative;
    }
    .eval-fill {
      width: 100%;
      height: 50%;
      background: #f0f0f0;
      transition: height 0.35s ease;
    }
    .eval-label {
      position: absolute;
      left: 0;
      right: 0;
      text-align: center;
      font-size: 10px;
      font-weight: 700;
      padding: 3px 0;
      pointer-events: none;
    }
    .eval-label.top { top: 2px; color: #ddd; }
    .eval-label.bottom { bottom: 2px; color: #1a1a1a; }

    .board {
      --n: 8;
      width: min(76vh, 84vw, 560px);
      height: min(76vh, 84vw, 560px);
      display: grid;
      grid-template-columns: repeat(var(--n), 1fr);
      grid-template-rows: repeat(var(--n), 1fr);
      border-radius: 6px;
      overflow: hidden;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
      border: 2px solid #3a3732;
      touch-action: none;
      position: relative;
    }
    .board.mode-5x5 {
      width: min(68vh, 84vw, 460px);
      height: min(68vh, 84vw, 460px);
    }
    .sq {
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: default;
    }
    .sq.light { background: var(--light-sq); }
    .sq.dark  { background: var(--dark-sq); }
    .sq.last-move.light { background: #f6f669; }
    .sq.last-move.dark  { background: #baca2b; }
    .sq.hint.light, .sq.hint.dark { background: #60a5fa; }
    .sq.selected.light, .sq.selected.dark { background: #f7e652; }
    .sq.check::before {
      content: "";
      position: absolute;
      inset: 0;
      background: radial-gradient(circle, rgba(255,40,40,0.95) 0%, rgba(210,20,20,0.65) 55%, rgba(210,20,20,0) 88%);
      pointer-events: none;
    }
    .sq.movable { cursor: grab; }
    .sq.movable:active { cursor: grabbing; }
    .sq.legal-target { cursor: pointer; }
    .sq.drag-over { box-shadow: inset 0 0 0 4px rgba(255, 255, 255, 0.72); }

    .piece-wrap {
      width: 88%;
      height: 88%;
      position: relative;
      z-index: 2;
      pointer-events: none;
      transition: opacity 0.08s ease;
    }
    .sq.dragging-origin .piece-wrap { opacity: 0.2; }
    .piece-wrap svg {
      width: 100%;
      height: 100%;
      display: block;
      filter: drop-shadow(0 1.5px 1.5px rgba(0,0,0,0.32));
    }

    /* Lovlige trekk-markører (Lichess-stil) */
    .legal-dot {
      position: absolute;
      width: 30%;
      height: 30%;
      border-radius: 50%;
      background: rgba(0, 0, 0, 0.22);
      z-index: 3;
      pointer-events: none;
    }
    .legal-ring {
      position: absolute;
      inset: 4%;
      border-radius: 50%;
      border: 6px solid rgba(0, 0, 0, 0.22);
      z-index: 3;
      pointer-events: none;
    }

    /* Rute-koordinater langs kanten */
    .coord {
      position: absolute;
      font-size: 11px;
      font-weight: 700;
      pointer-events: none;
      z-index: 1;
      opacity: 0.85;
    }
    .coord.rank { top: 3px; left: 4px; }
    .coord.file { bottom: 2px; right: 4px; }
    .sq.light .coord { color: #769656; }
    .sq.dark  .coord { color: #eeeed2; }

    /* Flytende brikke under dra-og-slipp */
    #drag-ghost {
      position: fixed;
      pointer-events: none;
      z-index: 9999;
      display: none;
      transform: translate(-50%, -50%);
      filter: drop-shadow(0 8px 14px rgba(0,0,0,0.5));
    }
    #drag-ghost svg { width: 100%; height: 100%; display: block; }

    /* Sidepanel */
    .panel {
      width: 330px;
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 16px;
      box-shadow: 0 10px 28px rgba(0,0,0,0.4);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .title { font-size: 17px; font-weight: 800; letter-spacing: -0.2px; }
    .mode-switch {
      display: flex;
      background: #1a1917;
      border-radius: 7px;
      padding: 3px;
      border: 1px solid #3a3732;
    }
    .mode-btn {
      border: none;
      background: transparent;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      padding: 5px 10px;
      border-radius: 5px;
      cursor: pointer;
    }
    .mode-btn.active { background: var(--accent); color: #122108; }
    .mode-btn:disabled { opacity: 0.45; cursor: not-allowed; }

    .status-box {
      background: #1c1b18;
      border: 1px solid #383530;
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 14px;
      font-weight: 600;
      color: #ffd166;
      display: flex;
      align-items: center;
      gap: 8px;
      min-height: 44px;
    }
    .spinner {
      width: 14px;
      height: 14px;
      border: 2.5px solid rgba(255, 209, 102, 0.3);
      border-top-color: #ffd166;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      flex-shrink: 0;
      display: none;
    }
    .spinner.show { display: inline-block; }
    @keyframes spin { to { transform: rotate(360deg); } }

    .btn-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .btn {
      background: #36332e;
      color: var(--text);
      border: 1px solid #4a4640;
      border-radius: 7px;
      padding: 9px 10px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.12s;
    }
    .btn:hover:not(:disabled) { background: #45413b; }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }

    .section-title {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.7px;
      color: var(--muted);
      font-weight: 700;
      margin-bottom: 6px;
    }
    .sim-row {
      display: flex;
      gap: 6px;
    }
    .sim-btn {
      flex: 1;
      background: #1d1c19;
      color: var(--muted);
      border: 1px solid #3a3732;
      border-radius: 6px;
      padding: 6px 0;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }
    .sim-btn.active { background: #3b82f6; color: #fff; border-color: #3b82f6; }

    .top-moves {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .cand-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
    }
    .cand-uci {
      width: 48px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 700;
      color: #f8fafc;
    }
    .cand-bar-bg {
      flex: 1;
      height: 8px;
      background: #1a1917;
      border-radius: 4px;
      overflow: hidden;
    }
    .cand-bar-fill {
      height: 100%;
      background: var(--accent);
      border-radius: 4px;
    }
    .cand-meta { width: 72px; text-align: right; color: var(--muted); font-size: 11px; }

    .moves-list {
      background: #1c1b18;
      border: 1px solid #35322d;
      border-radius: 7px;
      padding: 8px 10px;
      min-height: 64px;
      max-height: 145px;
      overflow-y: auto;
      font-size: 13px;
      line-height: 1.6;
      color: #d6d3cd;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .hint-note { font-size: 11px; color: var(--muted); }
  </style>
</head>
<body>
  <div class="app">
    <div class="board-stage">
      <div class="eval-wrap" title="Botens evaluering (Hvit vs Sort)">
        <div class="eval-label top" id="eval-top"></div>
        <div class="eval-fill" id="eval-fill"></div>
        <div class="eval-label bottom" id="eval-bottom">0.0</div>
      </div>
      <div class="board" id="board"></div>
    </div>

    <div class="panel">
      <div class="header">
        <div class="title">♟️ AlphaZero Sjakkbot</div>
        <div class="mode-switch">
          <button class="mode-btn" id="mode-8x8" onclick="switchMode('8x8')">8×8</button>
          <button class="mode-btn" id="mode-5x5" onclick="switchMode('5x5')">5×5</button>
        </div>
      </div>

      <div class="status-box">
        <span class="spinner" id="spinner"></span>
        <span id="status-text">Kobler til GPU-modellen...</span>
      </div>

      <div class="btn-grid">
        <button class="btn" id="btn-hint" onclick="requestHint()">💡 Tips</button>
        <button class="btn" id="btn-undo" onclick="requestUndo()">↩ Angre</button>
        <button class="btn" id="btn-flip" onclick="requestFlip()">⇅ Bytt side</button>
        <button class="btn" id="btn-reset" onclick="requestReset()">↻ Nytt parti</button>
      </div>

      <div>
        <div class="section-title" id="sim-title">Botens tenkestyrke (MCTS-simuleringer)</div>
        <div class="sim-row" id="sim-row">
          <button class="sim-btn" data-sims="64" onclick="setSims(64)">64</button>
          <button class="sim-btn" data-sims="150" onclick="setSims(150)">150</button>
          <button class="sim-btn" data-sims="300" onclick="setSims(300)">300</button>
          <button class="sim-btn" data-sims="500" onclick="setSims(500)">500</button>
        </div>
      </div>

      <div>
        <div class="section-title">Botens topp 3 vurderinger</div>
        <div class="top-moves" id="top-moves">
          <div class="hint-note">Vises etter botens første trekk (eller når du trykker Tips).</div>
        </div>
      </div>

      <div>
        <div class="section-title">Trekkhistorikk</div>
        <div class="moves-list" id="moves-list">(dra eller klikk en brikke for å starte)</div>
      </div>
    </div>
  </div>

  <div id="drag-ghost"></div>

  <script>
    // Skarpe SVG-brikker (Staunton-inspirert, null eksterne avhengigheter)
    function makePieceSVG(code) {
      const isWhite = code === code.toUpperCase();
      const t = code.toUpperCase();
      const fill = isWhite ? "#ffffff" : "#1f1f1f";
      const stroke = "#141414";
      const detail = isWhite ? "#1a1a1a" : "#e5e5e5";

      const shapes = {
        P: `
          <circle cx="22.5" cy="13.5" r="4.8" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
          <path d="M 11.5 36.5 C 11.5 31.8 16 29.2 18.4 27.2 C 16.5 25.4 16.2 22.8 17.8 20.6 C 19.3 18.6 25.7 18.6 27.2 20.6 C 28.8 22.8 28.5 25.4 26.6 27.2 C 29 29.2 33.5 31.8 33.5 36.5 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <rect x="9.5" y="36.2" width="26" height="3.3" rx="1.2" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
        `,
        R: `
          <path d="M 11 9 H 15.5 V 13 H 19.5 V 9 H 25.5 V 13 H 29.5 V 9 H 34 V 16.5 L 31 19.5 V 31.5 L 34 34.5 V 37 H 11 V 34.5 L 14 31.5 V 19.5 L 11 16.5 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <rect x="9" y="36.8" width="27" height="3.2" rx="1" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
          <line x1="14" y1="19.5" x2="31" y2="19.5" stroke="${detail}" stroke-width="1.5"/>
          <line x1="14" y1="31.5" x2="31" y2="31.5" stroke="${detail}" stroke-width="1.5"/>
        `,
        N: `
          <path d="M 14.5 36 C 15 29.2 19 26 21.8 23.4 C 18.8 24.4 14.8 25.5 12.6 23.9 C 11 22.7 11 20.3 12.7 18.3 L 17.4 12.8 C 16.9 10.8 17.6 9.3 19.6 8.8 C 20.8 10.2 21.3 11.3 21.8 11.8 C 26.5 11.3 31.8 14 33.4 20.5 C 34.8 26.5 33.4 32 32.3 36 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <rect x="10" y="36" width="25" height="3.5" rx="1.2" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
          <circle cx="18.2" cy="16" r="1.4" fill="${detail}"/>
          <path d="M 24.5 14.5 C 28.5 16.5 30.5 21.5 29.8 31.5" fill="none" stroke="${detail}" stroke-width="1.4" stroke-linecap="round"/>
        `,
        B: `
          <circle cx="22.5" cy="8.2" r="2.3" fill="${fill}" stroke="${stroke}" stroke-width="1.6"/>
          <path d="M 22.5 10.8 C 15.8 13.8 13.8 21 16.4 28 H 28.6 C 31.2 21 29.2 13.8 22.5 10.8 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <rect x="14.5" y="28" width="16" height="3.3" rx="1.2" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
          <path d="M 10.5 36.2 C 14.2 34 18 33.2 22.5 33.2 C 27 33.2 30.8 34 34.5 36.2 V 39.5 H 10.5 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <line x1="18.8" y1="20" x2="26.2" y2="15.8" stroke="${detail}" stroke-width="1.7" stroke-linecap="round"/>
          <line x1="20" y1="23.5" x2="25" y2="23.5" stroke="${detail}" stroke-width="1.5" stroke-linecap="round"/>
        `,
        Q: `
          <circle cx="7.2" cy="13.2" r="2.2" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
          <circle cx="14.2" cy="9.5" r="2.2" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
          <circle cx="22.5" cy="8" r="2.3" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
          <circle cx="30.8" cy="9.5" r="2.2" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
          <circle cx="37.8" cy="13.2" r="2.2" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
          <path d="M 10.5 32.5 L 7.8 15.6 L 14.8 24.2 L 15 11.8 L 20.2 23.2 L 22.5 10.5 L 24.8 23.2 L 30 11.8 L 30.2 24.2 L 37.2 15.6 L 34.5 32.5 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <path d="M 10 32.5 H 35 V 36.2 C 35 38.2 30 39.5 22.5 39.5 C 15 39.5 10 38.2 10 36.2 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <path d="M 12.5 35.4 C 17 34.2 28 34.2 32.5 35.4" fill="none" stroke="${detail}" stroke-width="1.4"/>
        `,
        K: `
          <line x1="22.5" y1="5" x2="22.5" y2="12.8" stroke="${stroke}" stroke-width="3.2" stroke-linecap="round"/>
          <line x1="18.6" y1="8.3" x2="26.4" y2="8.3" stroke="${stroke}" stroke-width="3.2" stroke-linecap="round"/>
          <line x1="22.5" y1="5.6" x2="22.5" y2="12.2" stroke="${fill}" stroke-width="1.2" stroke-linecap="round"/>
          <line x1="19.2" y1="8.3" x2="25.8" y2="8.3" stroke="${fill}" stroke-width="1.2" stroke-linecap="round"/>
          <path d="M 22.5 13 C 20 12.2 17.3 13 15.6 15.2 C 11.5 14 7.8 17.2 8.8 22.5 C 9.8 27.5 13 30 13.6 32.6 H 31.4 C 32 30 35.2 27.5 36.2 22.5 C 37.2 17.2 33.5 14 29.4 15.2 C 27.7 13 25 12.2 22.5 13 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <line x1="22.5" y1="14" x2="22.5" y2="31.5" stroke="${detail}" stroke-width="1.5"/>
          <path d="M 10.5 32.6 H 34.5 V 36.4 C 34.5 38.4 29.5 39.5 22.5 39.5 C 15.5 39.5 10.5 38.4 10.5 36.4 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
          <path d="M 12.8 35.6 C 17 34.4 28 34.4 32.2 35.6" fill="none" stroke="${detail}" stroke-width="1.4"/>
        `,
      };
      return `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg">${shapes[t] || ""}</svg>`;
    }

    let state = null;
    let selectedSq = null;
    let busy = false;
    let drag = null; // { sq, pieceCode, startX, startY, active, wasSelected, hoveredSq }

    const boardEl = document.getElementById("board");
    const ghostEl = document.getElementById("drag-ghost");
    const spinnerEl = document.getElementById("spinner");
    const statusEl = document.getElementById("status-text");

    function getLegalTargets(sq) {
      if (!state || !state.legal_moves) return [];
      return state.legal_moves[String(sq)] || [];
    }

    function setBusy(isBusy, msg) {
      busy = isBusy;
      spinnerEl.classList.toggle("show", isBusy);
      if (msg) statusEl.textContent = msg;
      for (const id of ["btn-hint", "btn-undo", "btn-flip", "btn-reset", "mode-8x8", "mode-5x5"]) {
        const el = document.getElementById(id);
        if (el) el.disabled = isBusy || (id === "mode-8x8" && state && !state.supports_8x8);
      }
    }

    async function api(path, body = null) {
      const opts = body === null
        ? { method: "GET" }
        : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
      const resp = await fetch(path, opts);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Serverfeil");
      return data;
    }

    function render() {
      if (!state) return;
      const n = state.board_size;
      const flipped = state.flipped;
      boardEl.style.setProperty("--n", n);
      boardEl.classList.toggle("mode-5x5", n === 5);

      const lastSet = new Set(state.last_move || []);
      const hintSet = new Set(state.hint || []);
      const targets = new Set(selectedSq !== null ? getLegalTargets(selectedSq) : []);

      boardEl.innerHTML = "";
      for (let dr = 0; dr < n; dr++) {
        const row = flipped ? dr : (n - 1 - dr);
        for (let dc = 0; dc < n; dc++) {
          const col = flipped ? (n - 1 - dc) : dc;
          const sq = row * n + col;
          const isLight = (row + col) % 2 === 1;
          const piece = state.pieces[sq] || "";
          const canMoveFrom = !busy && getLegalTargets(sq).length > 0;
          const isTarget = !busy && targets.has(sq);

          const div = document.createElement("div");
          div.className = "sq " + (isLight ? "light" : "dark");
          div.dataset.sq = String(sq);
          if (lastSet.has(sq)) div.classList.add("last-move");
          if (hintSet.has(sq)) div.classList.add("hint");
          if (sq === selectedSq) div.classList.add("selected");
          if (sq === state.check_sq) div.classList.add("check");
          if (canMoveFrom) div.classList.add("movable");
          if (isTarget) div.classList.add("legal-target");

          if (dc === 0) {
            const rk = document.createElement("span");
            rk.className = "coord rank";
            rk.textContent = String(row + 1);
            div.appendChild(rk);
          }
          if (dr === n - 1) {
            const fl = document.createElement("span");
            fl.className = "coord file";
            fl.textContent = String.fromCharCode(97 + col);
            div.appendChild(fl);
          }

          if (piece) {
            const pw = document.createElement("div");
            pw.className = "piece-wrap";
            pw.innerHTML = makePieceSVG(piece);
            div.appendChild(pw);
          }

          if (isTarget) {
            const mark = document.createElement("div");
            mark.className = piece ? "legal-ring" : "legal-dot";
            div.appendChild(mark);
          }

          div.addEventListener("pointerdown", (e) => onSquarePointerDown(e, sq));
          boardEl.appendChild(div);
        }
      }

      // Oppdater status, mode-knapper, simuleringer og evalueringsbar
      if (!busy) statusEl.textContent = state.status;
      document.getElementById("mode-8x8").classList.toggle("active", state.mode === "8x8");
      document.getElementById("mode-5x5").classList.toggle("active", state.mode === "5x5");
      document.getElementById("mode-8x8").disabled = busy || !state.supports_8x8;
      document.getElementById("btn-undo").disabled = busy || !state.can_undo;

      document.getElementById("sim-title").textContent =
        `Botens tenkestyrke (${state.num_simulations} MCTS-sims)`;
      document.querySelectorAll(".sim-btn").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.sims) === state.num_simulations);
      });

      const ev = state.eval;
      const pct = ev === null ? 50 : Math.max(3, Math.min(97, (ev + 1) * 50));
      document.getElementById("eval-fill").style.height = pct.toFixed(1) + "%";
      const txt = ev === null ? "0.0" : (ev >= 0 ? "+" : "") + ev.toFixed(2);
      document.getElementById("eval-bottom").textContent = ev === null || ev >= 0 ? txt : "";
      document.getElementById("eval-top").textContent = ev !== null && ev < 0 ? txt : "";

      // Topp 3 vurderinger
      const topEl = document.getElementById("top-moves");
      if (state.top_moves && state.top_moves.length > 0) {
        topEl.innerHTML = state.top_moves.map((m) => `
          <div class="cand-row">
            <span class="cand-uci">${m.uci}</span>
            <div class="cand-bar-bg"><div class="cand-bar-fill" style="width:${m.pct}%"></div></div>
            <span class="cand-meta">${m.visits} (${m.pct}%)</span>
          </div>
        `).join("");
      } else {
        topEl.innerHTML = `<div class="hint-note">Vises etter botens trekk (eller når du trykker Tips).</div>`;
      }

      // Trekkhistorikk
      const mvEl = document.getElementById("moves-list");
      const mvs = state.moves || [];
      if (mvs.length === 0) {
        mvEl.textContent = "(dra eller klikk en brikke for å starte)";
      } else {
        const pairs = [];
        for (let i = 0; i < mvs.length; i += 2) {
          const w = mvs[i];
          const b = mvs[i + 1] || "";
          pairs.push(`${Math.floor(i / 2) + 1}. ${w} ${b}`.trim());
        }
        mvEl.textContent = pairs.join("   ");
        mvEl.scrollTop = mvEl.scrollHeight;
      }
    }

    function onSquarePointerDown(e, sq) {
      if (busy || !state || state.terminal || e.button !== 0) return;

      // 1. Klikk på lovlig målrute når en brikke allerede er valgt -> flytt med én gang!
      if (selectedSq !== null && getLegalTargets(selectedSq).includes(sq)) {
        const fromSq = selectedSq;
        selectedSq = null;
        sendHumanMove(fromSq, sq);
        return;
      }

      // 2. Klikk / begynn dra på egen brikke med lovlige trekk
      const legal = getLegalTargets(sq);
      if (legal.length > 0) {
        e.preventDefault();
        const wasSelected = (selectedSq === sq);
        selectedSq = sq;
        const sqRect = e.currentTarget.getBoundingClientRect();
        drag = {
          sq,
          pieceCode: state.pieces[sq],
          startX: e.clientX,
          startY: e.clientY,
          size: sqRect.width * 0.92,
          active: false,
          wasSelected,
          hoveredSq: null,
        };
        render();
        return;
      }

      // 3. Klikk på tom/motstanders ugyldig rute -> fjern markering
      if (selectedSq !== null) {
        selectedSq = null;
        render();
      }
    }

    window.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      if (!drag.active && Math.hypot(dx, dy) > 5) {
        drag.active = true;
        ghostEl.innerHTML = makePieceSVG(drag.pieceCode);
        ghostEl.style.width = drag.size + "px";
        ghostEl.style.height = drag.size + "px";
        ghostEl.style.display = "block";
        const originEl = boardEl.querySelector(`.sq[data-sq="${drag.sq}"]`);
        if (originEl) originEl.classList.add("dragging-origin");
      }
      if (drag.active) {
        ghostEl.style.left = e.clientX + "px";
        ghostEl.style.top = e.clientY + "px";
        const under = document.elementFromPoint(e.clientX, e.clientY)?.closest(".sq");
        const hoverSq = under ? Number(under.dataset.sq) : null;
        if (hoverSq !== drag.hoveredSq) {
          if (drag.hoveredSq !== null) {
            const prev = boardEl.querySelector(`.sq[data-sq="${drag.hoveredSq}"]`);
            if (prev) prev.classList.remove("drag-over");
          }
          drag.hoveredSq = hoverSq;
          if (hoverSq !== null && getLegalTargets(drag.sq).includes(hoverSq)) {
            under.classList.add("drag-over");
          }
        }
      }
    });

    function finishDrag(e, cancelled = false) {
      if (!drag) return;
      const d = drag;
      drag = null;
      ghostEl.style.display = "none";
      boardEl.querySelectorAll(".dragging-origin, .drag-over").forEach((el) => {
        el.classList.remove("dragging-origin", "drag-over");
      });

      if (cancelled) {
        render();
        return;
      }

      if (d.active) {
        const under = document.elementFromPoint(e.clientX, e.clientY)?.closest(".sq");
        const dropSq = under ? Number(under.dataset.sq) : null;
        if (dropSq !== null && getLegalTargets(d.sq).includes(dropSq)) {
          selectedSq = null;
          sendHumanMove(d.sq, dropSq);
          return;
        }
        selectedSq = (dropSq === d.sq) ? d.sq : null;
        render();
      } else if (d.wasSelected) {
        selectedSq = null;
        render();
      }
    }

    window.addEventListener("pointerup", (e) => finishDrag(e, false));
    window.addEventListener("pointercancel", (e) => finishDrag(e, true));

    async function maybeTriggerBot() {
      if (state && state.bot_turn && !state.terminal) {
        setBusy(true, `Boten tenker (${state.num_simulations} simuleringer)...`);
        render();
        try {
          state = await api("/api/bot_move", {});
        } catch (err) {
          statusEl.textContent = "Feil: " + err.message;
        } finally {
          setBusy(false);
          render();
        }
      }
    }

    async function sendHumanMove(fromSq, toSq) {
      setBusy(true, "Utfører trekk...");
      try {
        state = await api("/api/move", { from_sq: fromSq, to_sq: toSq });
        setBusy(false);
        render();
        await maybeTriggerBot();
      } catch (err) {
        setBusy(false);
        statusEl.textContent = "Feil: " + err.message;
        render();
      }
    }

    async function requestHint() {
      if (busy) return;
      selectedSq = null;
      setBusy(true, `Beregner tips (${state.num_simulations} simuleringer)...`);
      try {
        state = await api("/api/hint", {});
      } finally {
        setBusy(false);
        render();
      }
    }

    async function requestUndo() {
      if (busy) return;
      selectedSq = null;
      setBusy(true, "Angrer...");
      try {
        state = await api("/api/undo", {});
      } finally {
        setBusy(false);
        render();
      }
    }

    async function requestFlip() {
      if (busy) return;
      selectedSq = null;
      setBusy(true, "Bytter side...");
      try {
        state = await api("/api/flip", {});
        setBusy(false);
        render();
        await maybeTriggerBot();
      } finally {
        setBusy(false);
        render();
      }
    }

    async function requestReset(newMode = null) {
      if (busy) return;
      selectedSq = null;
      setBusy(true, "Starter nytt parti...");
      try {
        state = await api("/api/reset", newMode ? { mode: newMode } : {});
        setBusy(false);
        render();
        await maybeTriggerBot();
      } finally {
        setBusy(false);
        render();
      }
    }

    function switchMode(mode) {
      if (busy || !state || state.mode === mode) return;
      requestReset(mode);
    }

    async function setSims(n) {
      if (busy) return;
      state = await api("/api/config", { num_simulations: n });
      render();
    }

    async function init() {
      try {
        state = await api("/api/state");
        setBusy(false);
        render();
        await maybeTriggerBot();
      } catch (err) {
        statusEl.textContent = "Kunne ikke koble til Colab-serveren: " + err.message;
      }
    }

    init();
  </script>
</body>
</html>
"""
