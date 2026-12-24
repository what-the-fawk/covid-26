"""Generate missing local secrets, preserving existing credentials and settings."""

from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile

SECRET_KEYS = ("ADMIN_PASSWORD", "JWT_SECRET", "POSTGRES_PASSWORD")


def fill_secrets(text: str) -> str:
    lines = text.splitlines()
    missing = set(SECRET_KEYS)
    for index, line in enumerate(lines):
        name, separator, value = line.partition("=")
        key = name.strip().removeprefix("export ").strip()
        if not separator or key not in SECRET_KEYS:
            continue
        missing.discard(key)
        if value.strip() in ("", "''", '""'):
            lines[index] = f"{name}={token_hex(32)}"

    for key in SECRET_KEYS:
        if key in missing:
            lines.append(f"{key}={token_hex(32)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / ".env"
    source = path if path.exists() else root / ".env.example"
    original = source.read_text(encoding="utf-8")
    settings = fill_secrets(original)
    if source == path and settings.splitlines() == original.splitlines():
        print("Keeping existing .env")
        return

    # Write privately and replace only after a successful write.
    with NamedTemporaryFile("w", dir=root, suffix=".tmp", encoding="utf-8", delete=False) as file:
        file.write(settings)
    Path(file.name).replace(path)
    print("Updated .env" if source == path else "Created .env")


if __name__ == "__main__":
    main()
