"""Оркестратор линейки дообучения (финальный спринт v1.1): для каждой модели —
BIO под её токенизатор → обучение на GPU → select на контроле → real-ДКП.

Запуск: python -m eval.run_lineup   (лог: /tmp/lineup.log, маркер «LINEUP DONE»)
"""

from __future__ import annotations

import subprocess
import sys

from eval.train import PRESETS

# Участники линейки v1.1 (финальный спринт): (participant, epochs, batch)
LINEUP: list[tuple[str, int, int]] = [
    # PII уже обучен и оценён (контроль 0.793, real ДКП 8/8) — в хвост не включён
    # PII обучен и оценён ранее (контроль 0.793, real ДКП 8/8); RUB оценён вне очереди
    ("MDB", 6, 8),
    ("XLM", 6, 16),
    ("RUB", 6, 16),
    ("C2B", 10, 16),
]


def run(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd).returncode


def main() -> None:
    failures: list[str] = []
    for participant, epochs, batch in LINEUP:
        model_name = PRESETS[participant][0]
        bio_dir = f"dataset/train/bio_{participant.lower()}"
        ckpt = f"eval/checkpoints/{participant.lower()}-v1"

        if (
            run(
                [
                    sys.executable,
                    "-m",
                    "eval.convert_to_bio",
                    "--src",
                    "dataset/train/train_v4.jsonl",
                    "--out",
                    bio_dir,
                    "--tokenizer",
                    model_name,
                ]
            )
            != 0
        ):
            failures.append(f"{participant}: convert_to_bio")
            continue

        code = run(
            [
                sys.executable,
                "-m",
                "eval.train",
                "--participant",
                participant,
                "--bio",
                bio_dir,
                "--out",
                ckpt,
                "--epochs",
                str(epochs),
                "--batch",
                str(batch),
                "--seed",
                "42",
            ]
        )
        if code != 0:
            failures.append(f"{participant}: train (exit {code})")
            continue

        run(
            [
                sys.executable,
                "-m",
                "eval.select",
                "--model",
                f"{ckpt}/best",
                "--dataset",
                "control_v4-seed-407",
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "eval.real_quality",
                "--model",
                f"{ckpt}/best",
                "--mode",
                "hybrid",
            ]
        )

    if failures:
        print("ОШИБКИ:", failures)
    print("LINEUP DONE")


if __name__ == "__main__":
    main()
