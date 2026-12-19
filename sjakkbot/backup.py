"""Eksport og 1-klikks nedlasting av trente modellvekter og checkpoints fra Colab.

Hvorfor trenger vi dette i VS Code + Google Colab?
I VS Code-utvidelsen til Google Colab fungerer verken `drive.mount()` eller
`google.colab.files.download()`. Denne modulen:
1. Eksporterer en kompakt **vektfil** (`5x5_anchor_iter5.pt`, kun ~10 MB) med
   rene modellvekter (uten Adam-optimizer-tilstand) — ideell for å starte 8×8-trening!
2. Pakker også en **komplett backup-ZIP** (`latest.pt`, `history.json`,
   `replay_buffer.npz` og ankerfilen).
3. Åpner en kortvarig, verifisert HTTPS-nedlastingsside i nettleseren via samme
   wildcard-DNS-tunnel som sjakkbrettet (`gradio.live` -> `lhr.life` -> `trycloudflare.com`).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

import torch

from sjakkbot.play import _start_verified_tunnel, _terminate_proc

_ACTIVE_BACKUP_APP: Optional["BackupWebApp"] = None


def export_weights_anchor(
    checkpoint_path: str,
    output_path: str,
    source_board_mode: str = "5x5",
) -> Dict[str, Any]:
    """Eksporterer kun modellvekter + metadata (~10 MB) til en ren ankerfil for gjenbruk/8x8."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Fant ikke checkpoint-filen: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload:
        raise KeyError(f"Checkpoint {checkpoint_path} mangler 'model_state_dict'.")

    anchor_payload: Dict[str, Any] = {
        "model_state_dict": payload["model_state_dict"],
        "model_config": payload.get("model_config", {}),
        "iteration": int(payload.get("iteration", 0)),
        "total_games": int(payload.get("total_games", 0)),
        "source_board_mode": payload.get("source_board_mode", source_board_mode),
        "weights_only_anchor": True,
    }

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = output_path + ".tmp"
    torch.save(anchor_payload, tmp_path)
    os.replace(tmp_path, output_path)

    return {
        "path": output_path,
        "size_bytes": os.path.getsize(output_path),
        "iteration": anchor_payload["iteration"],
        "total_games": anchor_payload["total_games"],
        "model_config": anchor_payload["model_config"],
    }


def create_backup_zip(
    checkpoint_dir: str,
    output_zip: str,
    extra_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Pakker `latest.pt`, `history.json`, `replay_buffer.npz` (+ eventuelle ekstrafiler) i én ZIP."""
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Fant ikke checkpoint-mappen: {checkpoint_dir}")

    parent = os.path.dirname(os.path.abspath(output_zip))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_zip = output_zip + ".tmp"

    included: list[str] = []
    # compresslevel=1 fordi .pt og .npz allerede er komprimerte arkiver
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fname in ("latest.pt", "history.json", "replay_buffer.npz"):
            fpath = os.path.join(checkpoint_dir, fname)
            if os.path.isfile(fpath):
                zf.write(fpath, arcname=fname)
                included.append(fname)
        if extra_files:
            for arcname, fpath in extra_files.items():
                if os.path.isfile(fpath):
                    zf.write(fpath, arcname=arcname)
                    included.append(arcname)

    os.replace(tmp_zip, output_zip)
    return {
        "path": output_zip,
        "size_bytes": os.path.getsize(output_zip),
        "included": included,
    }


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _make_backup_handler(
    anchor_path: str,
    anchor_filename: str,
    zip_path: str,
    zip_filename: str,
    meta: Dict[str, Any],
) -> type[BaseHTTPRequestHandler]:
    anchor_size = os.path.getsize(anchor_path)
    zip_size = os.path.getsize(zip_path)
    page_html = f"""<!DOCTYPE html>
<html lang="no">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sjakkbot — Backup og nedlasting</title>
  <style>
    body {{
      margin: 0; min-height: 100vh; background: #161512; color: #ecebe8;
      font-family: system-ui, -apple-system, sans-serif;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      background: #262421; border: 1px solid #3a3732; border-radius: 12px;
      padding: 26px 28px; max-width: 540px; width: 100%;
      box-shadow: 0 14px 36px rgba(0,0,0,0.5);
    }}
    h1 {{ margin: 0 0 8px 0; font-size: 21px; }}
    .sub {{ color: #a6a29a; font-size: 14px; margin-bottom: 20px; line-height: 1.5; }}
    .dl-btn {{
      display: block; text-decoration: none; text-align: center;
      padding: 14px 18px; border-radius: 9px; font-weight: 700; font-size: 15px;
      margin-bottom: 12px; transition: filter 0.12s;
    }}
    .dl-btn:hover {{ filter: brightness(1.08); }}
    .primary {{ background: #22c55e; color: #052e16; }}
    .secondary {{ background: #3b82f6; color: #ffffff; }}
    .note {{
      margin-top: 14px; padding: 12px 14px; border-radius: 8px;
      background: #1c1b18; border: 1px solid #35322d;
      font-size: 12.5px; color: #c7c4bd; line-height: 1.55;
    }}
    code {{ background: #33302b; padding: 2px 5px; border-radius: 4px; color: #ffd166; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>💾 Sjakkbot — Sikre treningsfremgangen din</h1>
    <div class="sub">
      Klar fra Colab: <b>Iterasjon {meta.get('iteration', '?')}</b>
      ({meta.get('total_games', 0):,} selvspill-partier).
      Klikk knappene under for å laste ned filene rett til PC-en din.
    </div>
    <a class="dl-btn primary" href="/download/anchor">
      ⬇ Last ned modellvekter: {anchor_filename} ({_fmt_mb(anchor_size)})
    </a>
    <a class="dl-btn secondary" href="/download/full">
      📦 Last ned komplett backup: {zip_filename} ({_fmt_mb(zip_size)})
    </a>
    <div class="note">
      <b>Tips:</b><br/>
      • <code>{anchor_filename}</code> ({_fmt_mb(anchor_size)}) inneholder kun selve nettverksvektene og er alt du trenger for å starte <b>8×8-treningen</b> fra dette forankrede punktet.<br/>
      • <code>{zip_filename}</code> ({_fmt_mb(zip_size)}) inneholder i tillegg optimizer-tilstand, treningshistorikk og replay buffer dersom du vil trene videre på 5×5 senere.
    </div>
  </div>
</body>
</html>
""".encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _stream_file(self, fpath: str, download_name: str) -> None:
            size = os.path.getsize(fpath)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with open(fpath, "rb") as f:
                while True:
                    chunk = f.read(262_144)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page_html)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(page_html)
                elif path == "/api/health":
                    body = json.dumps(
                        {
                            "ok": True,
                            "anchor": anchor_filename,
                            "anchor_bytes": anchor_size,
                            "zip": zip_filename,
                            "zip_bytes": zip_size,
                        }
                    ).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/download/anchor":
                    self._stream_file(anchor_path, anchor_filename)
                elif path == "/download/full":
                    self._stream_file(zip_path, zip_filename)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except BrokenPipeError:
                pass
            except Exception as exc:
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    return _Handler


class BackupWebApp:
    """Midlertidig nedlastingsserver + verifisert HTTPS-tunnel for checkpoint-backup."""

    def __init__(
        self,
        checkpoint_dir: str,
        anchor_filename: Optional[str] = None,
        zip_filename: Optional[str] = None,
        staging_dir: str = "/tmp/sjakkbot_backup",
        use_tunnel: bool = True,
        tunnel_timeout: float = 25.0,
    ) -> None:
        latest_path = os.path.join(checkpoint_dir, "latest.pt")
        if not os.path.exists(latest_path):
            raise FileNotFoundError(
                f"Fant ikke {latest_path}. Sjekk at CHECKPOINT_DIR peker på riktig treningsmappe."
            )

        # Inspiser iterasjonsnummer for lesbart filnavn
        preview_payload = torch.load(latest_path, map_location="cpu", weights_only=False)
        iteration = int(preview_payload.get("iteration", 0))
        folder_tag = os.path.basename(os.path.normpath(checkpoint_dir)) or "sjakkbot"

        self.anchor_filename = anchor_filename or f"{folder_tag}_anchor_iter{iteration}.pt"
        self.zip_filename = zip_filename or f"{folder_tag}_backup_iter{iteration}.zip"
        self.anchor_path = os.path.join(staging_dir, self.anchor_filename)
        self.zip_path = os.path.join(staging_dir, self.zip_filename)

        self.anchor_info = export_weights_anchor(latest_path, self.anchor_path)
        self.zip_info = create_backup_zip(
            checkpoint_dir,
            self.zip_path,
            extra_files={self.anchor_filename: self.anchor_path},
        )

        handler_cls = _make_backup_handler(
            anchor_path=self.anchor_path,
            anchor_filename=self.anchor_filename,
            zip_path=self.zip_path,
            zip_filename=self.zip_filename,
            meta=self.anchor_info,
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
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
                    self.port,
                    timeout=tunnel_timeout,
                    probe_path="/api/health",
                    expected_key="ok",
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


def serve_checkpoint_backup(
    checkpoint_dir: str = "/content/checkpoints/5x5_v1",
    use_tunnel: bool = True,
) -> BackupWebApp:
    """Lager både kompakt ankerfil (~10 MB) og full ZIP-backup, og gir en klikkbar nedlastingslenke."""
    global _ACTIVE_BACKUP_APP
    if _ACTIVE_BACKUP_APP is not None:
        _ACTIVE_BACKUP_APP.stop()
        _ACTIVE_BACKUP_APP = None

    app = BackupWebApp(checkpoint_dir=checkpoint_dir, use_tunnel=use_tunnel)
    _ACTIVE_BACKUP_APP = app

    a_mb = _fmt_mb(app.anchor_info["size_bytes"])
    z_mb = _fmt_mb(app.zip_info["size_bytes"])
    url = app.public_url or app.local_url

    if app.public_url:
        print(f"💾 Backup er klar og verifisert (via {app.tunnel_provider})!")
        print(f"   • Modellvekter (til 8x8-oppstart): {app.anchor_filename} ({a_mb})")
        print(f"   • Komplett backup (inkl. buffer):  {app.zip_filename} ({z_mb})")
        print(f"\n   Klikk lenken for å laste ned til PC-en din:\n   {app.public_url}")
    else:
        print(f"⚠️  Kunne ikke åpne offentlig nedlastingslenke ({app.tunnel_error}).")
        print(f"   Filene er likevel eksportert lokalt i Colab: {app.anchor_path} og {app.zip_path}")

    try:
        from IPython.display import HTML, display

        if app.public_url:
            display(
                HTML(
                    f"""
                    <div style="margin:10px 0;padding:14px 18px;border-radius:10px;
                                background:#1e293b;border:1px solid #334155;color:#f8fafc;
                                font-family:system-ui,-apple-system,sans-serif;max-width:580px;">
                      <div style="font-size:15px;font-weight:700;margin-bottom:8px;">
                        💾 Backup klar ({app.anchor_filename}: {a_mb} | full ZIP: {z_mb})
                      </div>
                      <a href="{url}" target="_blank" rel="noopener noreferrer"
                         style="display:inline-block;padding:10px 18px;border-radius:8px;
                                background:#22c55e;color:#052e16;font-weight:700;
                                text-decoration:none;font-size:14px;">
                        Åpne nedlastingsside i nettleseren ↗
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
