"""Create local secrets from .env.example without replacing an existing configuration."""

from pathlib import Path
from secrets import token_hex


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    settings = (root / ".env.example").read_text(encoding="utf-8")
    for key in ("ADMIN_PASSWORD", "JWT_SECRET", "POSTGRES_PASSWORD"):
        settings = settings.replace(f"{key}=\n", f"{key}={token_hex(32)}\n")
    try:
        path = root / ".env"
        with path.open("x", encoding="utf-8") as file:
            path.chmod(0o600)
            file.write(settings)
        print("Created .env")
    except FileExistsError:
        print("Keeping existing .env")


if __name__ == "__main__":
    main()
