"""Журнал обучения модели из trainer_state.json чекпойнта — в JSON для репозитория.

Запуск (после eval.train):
    python -m eval.training_log --checkpoint <каталог с best/> --data dataset/train/train_v5.jsonl \
        --tokenizer ai-forever/ruBert-base --hardware "NVIDIA GeForce RTX 3060 12 ГБ" \
        --out eval/reports/training_v5.json
Печатает таблицу по эпохам (markdown) и пишет JSON: данные, гиперпараметры, окружение,
потери и dev-метрики по эпохам, лучшая эпоха, ранняя остановка, время, число параметров.
Время и темп обучения есть только в итоговом состоянии (eval.train сохраняет его в каталог
запуска); если его нет — в `--summary` передаётся итоговая строка обучения из консоли (JSON).
Запускать в том окружении, где шло обучение: в JSON попадает текущее окружение.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections import Counter
from pathlib import Path


def load_state(root: Path) -> dict:
    """Итоговый trainer_state.json каталога запуска, иначе последний checkpoint-N по номеру шага."""
    final = root / "trainer_state.json"
    if final.exists():
        return json.loads(final.read_text(encoding="utf-8"))
    checkpoints = root.glob("checkpoint-*")
    latest = max(checkpoints, key=lambda path: int(path.name.split("-")[1]))
    return json.loads((latest / "trainer_state.json").read_text(encoding="utf-8"))


def run_summary(path: Path | None) -> dict[str, float]:
    """Итоговая строка обучения из консоли: время и темп — в чекпойнтах их нет."""
    if path is None:
        return {}
    return {
        key: float(value) for key, value in json.loads(path.read_text(encoding="utf-8")).items()
    }


def epochs(state: dict) -> list[dict]:
    """По эпохе: средняя train loss по шагам журнала, dev loss и метрики, максимум lr."""
    train: dict[int, list[float]] = {}
    learning_rate: dict[int, float] = {}
    dev: dict[int, dict] = {}
    for point in state["log_history"]:
        if "train_runtime" in point:  # итоговая строка журнала — не шаг обучения
            continue
        number = math.ceil(point["epoch"]) if "loss" in point else round(point["epoch"])
        if "loss" in point:
            train.setdefault(number, []).append(float(point["loss"]))
            learning_rate[number] = max(learning_rate.get(number, 0.0), point["learning_rate"])
        elif "eval_f1" in point:
            dev[round(point["epoch"])] = point
    best_step = Path(str(state.get("best_model_checkpoint", ""))).name
    table = []
    for number in sorted(train):
        point = dev.get(number, {})
        table.append(
            {
                "epoch": number,
                "train_loss": round(sum(train[number]) / len(train[number]), 5),
                "learning_rate_max": learning_rate[number],
                "dev_loss": point.get("eval_loss"),
                "dev_precision": point.get("eval_precision"),
                "dev_recall": point.get("eval_recall"),
                "dev_f1": point.get("eval_f1"),
                "saved_as": f"checkpoint-{point.get('step')}" if point else None,
                "is_best": bool(point) and f"checkpoint-{point.get('step')}" == best_step,
            }
        )
    return table


def parameters(best: Path) -> int:
    """Число параметров — по форме тензоров, без загрузки весов."""
    from safetensors import safe_open

    total = 0
    with safe_open(best / "model.safetensors", framework="pt", device="cpu") as handle:
        for key in handle.keys():
            shape = handle.get_slice(key).get_shape()
            total += math.prod(shape)
    return total


def training_arguments(best: Path) -> dict:
    import torch

    args = torch.load(best / "training_args.bin", map_location="cpu", weights_only=False)
    return {
        "learning_rate": args.learning_rate,
        "batch": args.per_device_train_batch_size,
        "epochs_planned": args.num_train_epochs,
        "seed": args.seed,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "lr_scheduler": args.lr_scheduler_type,
        "fp16": args.fp16,
        "save_total_limit": args.save_total_limit,
        "metric_for_best_model": args.metric_for_best_model,
    }


def data_facts(path: Path) -> dict:
    examples = entities = 0
    per_type: Counter[str] = Counter()
    templates: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        examples += 1
        entities += len(row["entities"])
        templates.add(row["template"])
        per_type.update(span["entity_type"] for span in row["entities"])
    return {
        "file": path.name,
        "examples": examples,
        "entities": entities,
        "templates": len(templates),
        "per_type": dict(sorted(per_type.items())),
    }


def _shown(value: float | None, spec: str) -> str:
    return f"{value:{spec}}" if value is not None else "—"


def render(report: dict) -> str:
    lines = [
        "| Эпоха | Train loss | LR max | Dev loss | Dev P | Dev R | Dev F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for point in report["epochs"]:
        mark = " **(лучшая)**" if point["is_best"] else ""
        cells = [
            str(point["epoch"]) + mark,
            _shown(point["train_loss"], ".4f"),
            _shown(point["learning_rate_max"], ".2e"),
            _shown(point["dev_loss"], ".4f"),
            _shown(point["dev_precision"], ".4f"),
            _shown(point["dev_recall"], ".4f"),
            _shown(point["dev_f1"], ".4f"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Журнал обучения модели → JSON")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="каталог с best/ и checkpoint-N/"
    )
    parser.add_argument("--data", type=Path, required=True, help="обучающий JSONL")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--bio", type=Path, default=None, help="каталог BIO с meta.json (сплит)")
    parser.add_argument("--hardware", default="", help="например: NVIDIA GeForce RTX 3060 12 ГБ")
    parser.add_argument(
        "--summary", type=Path, default=None, help="итоговая строка обучения из консоли (JSON)"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import transformers

    best = args.checkpoint / "best"
    state = load_state(args.checkpoint)
    arguments = training_arguments(best)
    totals = run_summary(args.summary)
    meta = args.bio / "meta.json" if args.bio else None  # BIO старого образца — без meta.json
    split = json.loads(meta.read_text(encoding="utf-8")) if meta and meta.exists() else {}

    def lines(name: str) -> int | None:
        return sum(1 for _ in (args.bio / name).open(encoding="utf-8")) if args.bio else None

    table = epochs(state)
    report = {
        "base_model": args.tokenizer,
        "data": data_facts(args.data),
        "split": {
            "train": lines("train.jsonl"),
            "dev": lines("dev.jsonl"),
            "seed": split.get("seed"),
        },
        "hyperparameters": {
            **arguments,
            "early_stopping_patience": 3,
            "selection": "лучшая эпоха по dev F1 (маска -100)",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "hardware": args.hardware,
            "cuda": torch.version.cuda,
        },
        "parameters": parameters(best),
        "epochs": table,
        "best_epoch": next((point["epoch"] for point in table if point["is_best"]), None),
        "epochs_run": math.floor(float(state.get("epoch", 0))),
        "stopped_early": float(state.get("epoch", 0)) < arguments["epochs_planned"],
        "steps": state.get("global_step"),
        "train_runtime_sec": state.get("train_runtime", totals.get("train_runtime")),
        "samples_per_second": state.get(
            "train_samples_per_second", totals.get("train_samples_per_second")
        ),
        "steps_per_second": totals.get("train_steps_per_second"),
        "final_train_loss": totals.get("train_loss"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(render(report))
    print(
        f"лучшая эпоха {report['best_epoch']} из {report['epochs_run']}; ранняя остановка: "
        f"{report['stopped_early']}; параметров {report['parameters']}; записано {args.out}"
    )


if __name__ == "__main__":
    main()
