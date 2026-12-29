from __future__ import annotations

import os
from pathlib import Path

import uvicorn


PROJECT_DIR = Path(__file__).resolve().parent


def main() -> None:
    uvicorn.run(
        "patient_simulator.api:app",
        app_dir=str(PROJECT_DIR),
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7319")),
    )


if __name__ == "__main__":
    main()
