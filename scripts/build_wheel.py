"""Build a release wheel that carries no folder names from this computer.

python scripts/build_wheel.py [extra maturin arguments]
"""
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home().resolve()
CARGO = Path(os.environ.get("CARGO_HOME", HOME / ".cargo")).resolve()

# rustc uses the last rule that matches, so the most specific come last
rules = [(HOME, "home"), (CARGO, "cargo"), (ROOT, "polerisk")]
flags = "\x1f".join(f"--remap-path-prefix={a}={b}" for a, b in rules)
env = {k: v for k, v in os.environ.items() if k != "RUSTFLAGS"} | {"CARGO_ENCODED_RUSTFLAGS": flags}

dist = ROOT / "dist"
shutil.rmtree(dist, ignore_errors=True)
subprocess.run(["maturin", "build", "--release", "--out", str(dist), *sys.argv[1:]], cwd=ROOT, env=env, check=True)

private = {str(p).encode() for p in (HOME, CARGO, ROOT)}
private |= {p.replace(b"\\", b"/") for p in private}
for wheel in dist.glob("*.whl"):
    with zipfile.ZipFile(wheel) as z:
        bad = [n for n in z.namelist() if n.endswith(".pyc") or any(p in z.read(n) for p in private)]
    if bad:
        wheel.unlink()
        sys.exit(f"removed {wheel.name} because these files hold local paths {bad}")
    print(f"{wheel.name} holds no local paths")
