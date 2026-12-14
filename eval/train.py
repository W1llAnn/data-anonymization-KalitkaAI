"""Обучение NER-модели по протоколу docs/training.md §5–9.

Пресеты участников линейки (§5): модель и lr по умолчанию.
    python -m eval.train --participant C1            # rubert-tiny2, lr 1e-4 (CPU)
    python -m eval.train --participant C2            # rubert-base, lr 3e-5 (GPU 4–6 ГБ)
Каждый прогон автоматически дописывается в eval/reports/experiments.jsonl (§9).

Обучение на GPU во fp16 не детерминировано: тот же сид даёт ту же картину потерь и метрик,
но не те же веса (docs/training.md §11.6). Флаг --deterministic включает детерминированные
алгоритмы torch: два прогона совпадают и по кривым, и по весам (проверено на rubert-tiny2),
но идут примерно вдвое дольше. В протокол линейки не входит.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    enable_full_determinism,
    set_seed,
)

from eval.bio import LABELS, check_tokenizer
from eval.metrics import masked_predictions, span_metrics

# Линейка моделей (training.md §5 + ресерч финального спринта):
# участник → (модель, lr по протоколу §6)
PRESETS: dict[str, tuple[str, float]] = {
    "C1": ("cointegrated/rubert-tiny2", 1e-4),
    "C2": ("DeepPavlov/rubert-base-cased", 3e-5),
    "C3": ("xlm-roberta-base", 3e-5),
    # Ресерч моделей для дообучения (финальный спринт v1.1):
    "PII": ("redmadrobot-rnd/rubert-base-pii-ner", 3e-5),  # готовая русская PII-NER — дообучение
    "MDB": ("microsoft/mdeberta-v3-base", 3e-5),  # 86M, бьёт XLM-R на мультиязычных задачах
    "XLM": ("xlm-roberta-base", 2e-5),
    "RUB": ("ai-forever/ruBert-base", 3e-5),  # SberDevices, монолингвальный русский
    "C2B": ("DeepPavlov/rubert-base-cased", 3e-5),  # ретрай: 10 эпох (см. LINEUP)
}


class BioDataset(Dataset):
    def __init__(self, path: Path) -> None:
        self.rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.rows[index]
        return {
            "input_ids": row["input_ids"],
            "labels": row["labels"],
        }


def compute_metrics(prediction) -> dict[str, float]:
    predicted = _predicted_labels(prediction.predictions, prediction.label_ids)
    metrics = span_metrics(prediction.label_ids.tolist(), predicted)
    return {
        "precision": metrics["macro"]["precision"],
        "recall": metrics["macro"]["recall"],
        "f1": metrics["macro"]["f1"],
    }


def _predicted_labels(predictions, label_ids) -> list[list[int]]:
    """Метки модели на оцениваемых позициях: маска -100 — как в разметке."""
    logits = predictions[0] if isinstance(predictions, tuple) else predictions
    return masked_predictions(logits, label_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение токен-классификации")
    parser.add_argument("--participant", choices=sorted(PRESETS), default="C1")
    parser.add_argument("--bio", type=Path, default=Path("dataset/train/bio"))
    parser.add_argument(
        "--out", type=Path, default=None, help="по умолчанию eval/checkpoints/<participant>"
    )
    parser.add_argument("--model", default=None, help="переопределить модель пресета")
    parser.add_argument("--lr", type=float, default=None, help="по умолчанию — lr пресета")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cpu",
        action="store_true",
        default=False,
        help="форсировать CPU (по умолчанию GPU, если доступен)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="детерминированные алгоритмы torch: тот же сид — те же веса (медленнее)",
    )
    args = parser.parse_args()

    model_name = args.model or PRESETS[args.participant][0]
    learning_rate = args.lr if args.lr is not None else PRESETS[args.participant][1]
    out_dir = args.out or Path(f"eval/checkpoints/{args.participant.lower()}")

    # до загрузки модели: настройка детерминизма должна встать раньше инициализации CUDA
    if args.deterministic:
        enable_full_determinism(args.seed)
    else:
        set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    check_tokenizer(args.bio, tokenizer)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
        ignore_mismatched_sizes=True,  # у PII-pretrained голова с другой разметкой — заменяем
    )

    train_set = BioDataset(args.bio / "train.jsonl")
    dev_set = BioDataset(args.bio / "dev.jsonl")
    print(f"участник: {args.participant} ({model_name}), lr={learning_rate}")
    print(f"train: {len(train_set)}, dev: {len(dev_set)}, меток: {len(LABELS)}")

    steps_per_epoch = max(1, len(train_set) // args.batch)
    warmup_steps = int(0.1 * steps_per_epoch * args.epochs)  # warmup 10% (протокол §6)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=20,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        seed=args.seed,
        use_cpu=args.cpu,
        fp16=not args.cpu,
        full_determinism=args.deterministic,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=dev_set,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    trainer.save_state()  # итоговое состояние (со временем обучения): в чекпойнты оно не попадает
    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"Лучшая модель сохранена: {best_dir}")

    _log_experiment(
        participant=f"{args.participant}-{model_name.split('/')[-1]}",
        best_dir=best_dir,
        learning_rate=learning_rate,
        bio_dir=args.bio,
        seed=args.seed,
        dev_size=len(dev_set),
        metrics=_final_metrics(trainer, dev_set),
    )


def _final_metrics(trainer: Trainer, dev_set: BioDataset) -> dict[str, dict[str, float]]:
    """Финальные span-метрики лучшей модели на dev (по типам + macro) — с той же
    маской, что при отборе чекпойнта (compute_metrics)."""
    prediction = trainer.predict(dev_set)
    return span_metrics(
        prediction.label_ids.tolist(),
        _predicted_labels(prediction.predictions, prediction.label_ids),
    )


def _log_experiment(
    *,
    participant: str,
    best_dir: Path,
    learning_rate: float,
    bio_dir: Path,
    seed: int,
    dev_size: int,
    metrics: dict[str, dict[str, float]],
) -> None:
    """Автологирование прогона в experiments.jsonl — протокол §9."""
    record = {
        "participant": participant,
        "model": str(best_dir),
        "lr": learning_rate,
        "dataset": f"{bio_dir.name}-seed-{seed}",
        "dev_size": dev_size,
        "metrics": metrics,
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    report_path = Path("eval/reports/experiments.jsonl")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Прогон записан: {report_path}")


if __name__ == "__main__":
    main()
