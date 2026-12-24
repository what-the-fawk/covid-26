import sys
from pathlib import Path
from shutil import copy
from subprocess import run


def test_init_env_fills_only_missing_secrets(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = copy(root / "scripts/init_env.py", scripts)
    copy(root / ".env.example", tmp_path)
    env = tmp_path / ".env"

    run([sys.executable, script], check=True)
    original = dict(line.split("=", 1) for line in env.read_text().splitlines() if line)
    for key in ("ADMIN_PASSWORD", "JWT_SECRET", "POSTGRES_PASSWORD"):
        assert len(original[key]) >= 32
    if sys.platform != "win32":
        assert env.stat().st_mode & 0o077 == 0

    # A previous installation has no database password and a custom token lifetime.
    old = "TOKEN_TTL_MINUTES=15\nADMIN_PASSWORD='a=b@c'\nJWT_SECRET=\n"
    env.write_text(old)
    run([sys.executable, script], check=True)
    updated = env.read_text()
    assert updated.startswith(old.rstrip("\n"))
    assert "JWT_SECRET=\n" not in updated
    assert "POSTGRES_PASSWORD=" in updated
    run([sys.executable, script], check=True)
    assert env.read_text() == updated
