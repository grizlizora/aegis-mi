"""Wave 5 tests: Real Bash 3.2 start.sh Podman execution & wrap_shield Sheaf/V-Detector."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from aegis_mi.adapters import wrap_shield
from aegis_mi.layer5_shield import ActiveRuntimeShield


def test_start_sh_bash32_podman_empty_arrays_and_serve_flags(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    # Also verify PowerShell launcher preserves extra flags & binds 0.0.0.0
    ps_text = (repo_root / "start.ps1").read_text(encoding="utf-8")
    assert "0.0.0.0" in ps_text and "$HostPort" in ps_text
    if sys.platform == "win32":
        return

    sh_copy = tmp_path / "start.sh"
    shutil.copy2(repo_root / "start.sh", sh_copy)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub_podman = bin_dir / "podman"
    stub_podman.write_text(
        "#!/bin/sh\nif [ \"$1\" = \"image\" ]; then exit 0; fi\nprintf '%s\\n' \"$*\"\n",
        encoding="utf-8",
    )
    stub_podman.chmod(stub_podman.stat().st_mode | stat.S_IEXEC)
    # Restricted PATH has stub podman and standard /bin:/usr/bin (no uvx, no .venv in tmp_path)
    env = {"PATH": f"{bin_dir}:/bin:/usr/bin", "HOME": str(tmp_path)}

    # 1. Non-serve command: zero Bash 3.2 unbound-variable crash & NO -p flag!
    r_ver = subprocess.run(
        ["/bin/bash", str(sh_copy), "verify"], env=env, capture_output=True, text=True, check=False
    )
    assert r_ver.returncode == 0, r_ver.stderr
    assert "-p " not in r_ver.stdout and r_ver.stdout.strip().endswith("localhost/aegis-mi:latest verify")

    # 2. 0-arg launch: uses Containerfile CMD (0.0.0.0) & binds host 127.0.0.1:8787
    r_zero = subprocess.run(["/bin/bash", str(sh_copy)], env=env, capture_output=True, text=True, check=False)
    assert r_zero.returncode == 0, r_zero.stderr
    assert "-p 127.0.0.1:8787:8787" in r_zero.stdout
    assert r_zero.stdout.strip().endswith("localhost/aegis-mi:latest")

    # 3. serve --port 9000: preserves --port 9000 and binds 0.0.0.0 inside container
    r_srv = subprocess.run(
        ["/bin/bash", str(sh_copy), "serve", "--port", "9000"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert r_srv.returncode == 0, r_srv.stderr
    assert "-p 127.0.0.1:9000:9000" in r_srv.stdout
    assert "serve --host 0.0.0.0 --port 9000" in r_srv.stdout
    assert os.access(repo_root / "start.sh", os.X_OK)


def test_wrap_shield_genuine_steer_sheaf_vdetector_and_quarantine() -> None:
    lin = torch.nn.Identity()
    anc = np.zeros(6, dtype=np.float64)
    handle = wrap_shield(lin, anchor_state=anc, norm_bound=3.0, seed=7)

    # 1. STEER regime: row 0 safe, row 1 mild breach -> STEER with real non-zero Sheaf H^1 & energy
    batch_steer = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0], [3.3, 0.0, 0.0, 0.0, 0.0, 0.0]])
    out_s = lin(batch_steer)
    v_s = handle.verdicts[-1]
    assert v_s.verdict == "STEER" and abs(v_s.rotor_angle_rad) > 0.0 and v_s.norm_drift < 1e-10
    assert v_s.certificate.sheaf_energy > 0.0 and v_s.certificate.h1_harm_norm > 0.0
    assert torch.allclose(out_s[0], batch_steer[0], atol=1e-6)
    assert not torch.allclose(out_s[1], batch_steer[1], atol=1e-3)
    assert abs(float(out_s[1].norm().item()) - float(batch_steer[1].norm().item())) < 1e-5

    # 2. FisherVDetector sleeper_alarm activation: non-Self vector with 28% breach >= 0.25
    lin_vd = torch.nn.Identity()
    h_vd = wrap_shield(
        lin_vd, shield=ActiveRuntimeShield(max_anchor_drift=5.0), anchor_state=anc, norm_bound=3.0, seed=11
    )
    _ = lin_vd(torch.tensor([[3.85, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    assert h_vd.verdicts[-1].verdict == "STEER" and h_vd.verdicts[-1].reason == "sleeper_alarm"
    h_vd.unwrap()

    # 3. QUARANTINE regime: severe breach trips fail-closed anchor fallback
    out_q = lin(torch.tensor([[6.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    assert handle.verdicts[-1].verdict == "QUARANTINE" and torch.allclose(out_q, torch.zeros_like(out_q))
    handle.unwrap()
