from typing import Any


def register_candidate(run_id: str, config: dict[str, Any]) -> str:
    raise NotImplementedError("Implementasi registrasi kandidat: minggu 8.")


def transition_model_stage(version: str, stage: str, config: dict[str, Any]) -> None:
    raise NotImplementedError("Implementasi transisi registry dan rollback manual: minggu 8-11.")
