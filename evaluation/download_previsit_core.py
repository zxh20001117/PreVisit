"""Download the public PreVisit-Core test split anonymously for training and API evaluation."""

import hashlib
import os
import tempfile
from pathlib import Path

REPO_ID = "XXXuanHughes/PreVisit-Core"
REVISION = "d8ad1bd21f61f8074a497d1a9b507c20fd005c5f"
SHA256 = "5279ecd1db0b51b1086f40b98b6048fc9d5706ad34d3bf30546ed3903ba7a7a4"
TARGET = Path(__file__).resolve().parent / "datasets" / "previsit-core.jsonl"


def prepare(target: Path = TARGET) -> None:
    if target.exists() or target.is_symlink():
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256:
            print(f"PreVisit-Core {REVISION[:8]} verified locally.")
            return
        raise SystemExit(f"Different data at {target}. Move it aside before downloading.")

    from huggingface_hub import HfFileSystem

    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".previsit.local.") as tmp:
        fs = HfFileSystem(endpoint="https://huggingface.co", token=False)
        path = f"datasets/{REPO_ID}/data/previsit-core.jsonl"
        with fs.open(path, mode="rb", revision=REVISION) as stream:
            payload = stream.read()
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise SystemExit("PreVisit-Core checksum mismatch. No data installed.")
        staged = Path(tmp) / target.name
        staged.write_bytes(payload)
        staged.chmod(0o600)
        os.replace(staged, target)
    print(f"PreVisit-Core {REVISION[:8]} installed at {target}.")


if __name__ == "__main__":
    prepare()
