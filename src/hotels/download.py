"""Download the raw CSV (only needed if data/raw/ is missing) and check it against the
committed hash, so every result traces back to the exact file used.

    python -m hotels.download
"""
import hashlib
import sys
import urllib.request

from hotels.config import RAW_FILE, RAW_SHA256, SOURCE_URL


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not RAW_FILE.exists():
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        part = RAW_FILE.with_suffix(".part")   # download to a temp name so a failure leaves no partial file
        try:
            urllib.request.urlretrieve(SOURCE_URL, part)
        except OSError as e:
            part.unlink(missing_ok=True)
            print(f"error: could not download {SOURCE_URL}: {e}", file=sys.stderr)
            return 2
        part.rename(RAW_FILE)
    digest = sha256(RAW_FILE)
    if digest != RAW_SHA256:
        print(f"error: {RAW_FILE.name} has SHA-256 {digest[:12]}…, expected {RAW_SHA256[:12]}…; "
              "the source file changed, so results may not reproduce.", file=sys.stderr)
        return 2
    print(f"ok: {RAW_FILE.name} matches the expected SHA-256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
