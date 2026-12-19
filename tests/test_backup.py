"""Tester for sjakkbot/backup.py (anker-eksport, ZIP-pakking og HTTP-nedlasting)."""

import json
import os
import urllib.request
import zipfile

import torch

from sjakkbot.backup import BackupWebApp, export_weights_anchor
from sjakkbot.model import AlphaZeroNet
from sjakkbot.train import load_model_from_checkpoint


def test_export_anchor_and_backup_http_download(tmp_path) -> None:
    ckpt_dir = tmp_path / "5x5_v1"
    ckpt_dir.mkdir()

    torch.manual_seed(7)
    model = AlphaZeroNet(num_res_blocks=1, num_channels=16)
    latest = ckpt_dir / "latest.pt"
    torch.save(
        {
            "iteration": 5,
            "total_games": 640,
            "model_config": {"num_res_blocks": 1, "num_channels": 16},
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {"dummy": [1, 2, 3]},
        },
        latest,
    )
    (ckpt_dir / "history.json").write_text('[{"iteration": 5}]', encoding="utf-8")

    # 1. Test ren eksport + innlasting med load_model_from_checkpoint
    anchor_file = tmp_path / "anchor.pt"
    info = export_weights_anchor(str(latest), str(anchor_file))
    assert info["iteration"] == 5
    assert info["total_games"] == 640
    reloaded = load_model_from_checkpoint(str(anchor_file), device=torch.device("cpu"))
    for k, v in model.state_dict().items():
        assert torch.allclose(v, reloaded.state_dict()[k])

    # 2. Test lokal HTTP-nedlasting (uten ekstern tunnel)
    staging = tmp_path / "staging"
    app = BackupWebApp(checkpoint_dir=str(ckpt_dir), staging_dir=str(staging), use_tunnel=False)
    try:
        with urllib.request.urlopen(f"{app.local_url}/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["anchor"] == "5x5_v1_anchor_iter5.pt"

        with urllib.request.urlopen(f"{app.local_url}/download/anchor") as resp:
            anchor_bytes = resp.read()
        assert len(anchor_bytes) == os.path.getsize(app.anchor_path)

        with urllib.request.urlopen(f"{app.local_url}/download/full") as resp:
            zip_bytes = resp.read()
        zip_dl = tmp_path / "downloaded.zip"
        zip_dl.write_bytes(zip_bytes)
        with zipfile.ZipFile(zip_dl, "r") as zf:
            names = set(zf.namelist())
            assert {"latest.pt", "history.json", "5x5_v1_anchor_iter5.pt"}.issubset(names)
    finally:
        app.stop()
