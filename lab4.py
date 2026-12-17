# -*- coding: utf-8 -*-
"""
Лабораторная работа № 4. «Голосовая диспетчерская».
Вариант 02: «Университетский сервис» (32 WAV: 16 train + 16 test, 4 категории).

Точка входа:
    python lab4.py
    python lab4.py --model models/vosk-model-small-ru-0.22
    python lab4.py --probe path/to/probe.wav
"""

# ==========================================================================
# ЧАСТЬ 1 из 5. Автор: Хайретдинов Арсений (МТ-201)
# Импорты, настройки запуска, загрузка таблиц и сводка по датасету
# ==========================================================================

# %% 0. Импорты и аргументы командной строки
import argparse
import csv
import json
import re
import sys
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import vosk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

VARIANT_TITLE = "Вариант 02 — Университетский сервис"
TEAM_INFO = (
    "МТ-201 / МТ-203: Солдатенков Владимир (МТ-203), Пуговкин Иван (МТ-201), "
    "Хайретдинов Арсений (МТ-201), Старостенко Максим (МТ-201), "
    "Барышников Георгий (МТ-201)"
)

REQUIRED_DATASET_COLUMNS = [
    "clip_id",
    "wav_path",
    "speaker_id",
    "card_id",
    "category",
    "split",
    "transcript_manual",
]

EXPECTED_WAV_CHANNELS = 1
EXPECTED_WAV_SAMPWIDTH = 2   # 16 бит = 2 байта (PCM signed 16-bit)
EXPECTED_WAV_RATE = 16000    # 16 000 Гц
EXPECTED_PER_CLASS_SPLIT = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="ЛР № 4 «Голосовая диспетчерская» — аудит, Vosk ASR, TF-IDF + LogReg."
    )
    parser.add_argument(
        "--data",
        default=".",
        help="папка с dataset.csv, plan.csv, cards.csv и подпапкой audio/ (по умолчанию: текущая)",
    )
    parser.add_argument(
        "--model",
        default="models/vosk-model-small-ru-0.22",
        help="путь к распакованной локальной модели Vosk",
    )
    parser.add_argument(
        "--out",
        default=".",
        help="папка для сохранения predictions.csv, confusion_*.csv и report.txt",
    )
    parser.add_argument(
        "--probe",
        default=None,
        help="проверка одного пробного WAV (отдельно от датасета) с выводом сегментов Vosk",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="сформировать черновик report.txt автоматически (по умолчанию готовый report.txt не перезаписывается)",
    )
    args, _ = parser.parse_known_args()  # parse_known_args — чтобы работало и в Jupyter
    return args


def read_csv_rows(path: Path):
    """Читает CSV в кодировке UTF-8 с BOM (utf-8-sig) и возвращает (fieldnames, rows)."""
    if not path.exists():
        raise SystemExit(f"Ошибка: файл не найден — {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def load_tables(data_dir: Path):
    """Загружает dataset.csv, plan.csv и cards.csv, определяя порядок категорий."""
    ds_cols, dataset_rows = read_csv_rows(data_dir / "dataset.csv")
    plan_cols, plan_rows = read_csv_rows(data_dir / "plan.csv")
    cards_cols, cards_rows = read_csv_rows(data_dir / "cards.csv")

    # Порядок категорий фиксируется по cards.csv (совпадает с Матрица_ошибок_шаблон.csv)
    categories = []
    category_names = {}
    for row in cards_rows:
        code = row["category"].strip()
        if code not in category_names:
            categories.append(code)
            category_names[code] = row.get("category_name", code).strip()

    return {
        "ds_cols": ds_cols,
        "dataset": dataset_rows,
        "plan_cols": plan_cols,
        "plan": plan_rows,
        "cards_cols": cards_cols,
        "cards": cards_rows,
        "categories": categories,
        "category_names": category_names,
    }


def summarize_dataset(dataset_rows, categories, category_names):
    """Подсчитывает количество WAV по категориям и дикторам отдельно для train и test."""
    counts_by_split = {"train": Counter(), "test": Counter()}
    speakers_by_split = {"train": Counter(), "test": Counter()}

    for row in dataset_rows:
        sp = row["split"].strip()
        cat = row["category"].strip()
        spk = row["speaker_id"].strip()
        if sp in counts_by_split:
            counts_by_split[sp][cat] += 1
            speakers_by_split[sp][spk] += 1

    print("\n=== 1. Сводка по датасету ===")
    print(f"Всего записей в dataset.csv: {len(dataset_rows)} "
          f"(train: {sum(counts_by_split['train'].values())}, "
          f"test: {sum(counts_by_split['test'].values())})")

    print("\nКоличество WAV по категориям:")
    print(f"  {'Код':<12} {'Название':<24} {'train':>6} {'test':>6} {'всего':>6}")
    for cat in categories:
        tr = counts_by_split["train"][cat]
        te = counts_by_split["test"][cat]
        print(f"  {cat:<12} {category_names.get(cat, cat):<24} {tr:>6} {te:>6} {tr + te:>6}")

    all_speakers = sorted(set(speakers_by_split["train"]) | set(speakers_by_split["test"]))
    overlap_speakers = sorted(set(speakers_by_split["train"]) & set(speakers_by_split["test"]))
    print(f"\nДикторов всего: {len(all_speakers)} ({', '.join(all_speakers)})")
    for spk in all_speakers:
        print(f"  {spk}: train={speakers_by_split['train'][spk]}, test={speakers_by_split['test'][spk]}")
    if overlap_speakers:
        print(f"Общие дикторы в train и test: {', '.join(overlap_speakers)}")
    else:
        print("Пересечение дикторов между train и test: нет (все тестовые голоса новые).")

    return {
        "counts_by_split": counts_by_split,
        "speakers_by_split": speakers_by_split,
        "all_speakers": all_speakers,
        "overlap_speakers": overlap_speakers,
    }


# ==========================================================================
# ЧАСТЬ 2 из 5. Автор: Старостенко Максим (МТ-201)
# Полный аудит датасета: сверка с plan.csv и cards.csv, баланс классов,
# отсутствие общих карточек между train/test и проверка параметров WAV
# ==========================================================================

# %% 2. Аудит датасета и проверка формата WAV
def inspect_wav_header(wav_path: Path):
    """Читает технические параметры WAV через стандартный модуль wave."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        comptype = wf.getcomptype()
    duration = nframes / float(framerate) if framerate > 0 else 0.0
    return {
        "channels": channels,
        "sampwidth": sampwidth,
        "bit_depth": sampwidth * 8,
        "framerate": framerate,
        "nframes": nframes,
        "comptype": comptype,
        "duration_sec": round(duration, 3),
    }


def audit_dataset(data_dir: Path, tables: dict):
    """Выполняет все проверки п. 4.2 методички; при ошибке указывает строку/файл и причину."""
    errors = []
    warnings = []

    ds_cols = tables["ds_cols"]
    dataset = tables["dataset"]
    plan = tables["plan"]
    cards = tables["cards"]
    categories = tables["categories"]

    # 2.1. Проверка структуры столбцов
    missing_cols = [c for c in REQUIRED_DATASET_COLUMNS if c not in ds_cols]
    if missing_cols:
        errors.append(f"dataset.csv: отсутствуют обязательные столбцы: {missing_cols}")
        return {"ok": False, "errors": errors, "warnings": warnings, "wav_stats": {}}

    # 2.2. Сверка количества и состава строк с plan.csv
    if len(dataset) != len(plan):
        errors.append(
            f"dataset.csv: число строк ({len(dataset)}) не совпадает с plan.csv ({len(plan)})"
        )

    plan_by_clip = {r["clip_id"].strip(): r for r in plan}
    cards_by_id = {r["card_id"].strip(): r for r in cards}

    seen_clips = set()
    seen_paths = set()
    train_cards = set()
    test_cards = set()
    split_cat_counts = Counter()
    wav_stats = {}

    for idx, row in enumerate(dataset, start=2):  # строка 2 = первая строка данных в CSV
        clip_id = row["clip_id"].strip()
        wav_rel = row["wav_path"].strip()
        speaker_id = row["speaker_id"].strip()
        card_id = row["card_id"].strip()
        category = row["category"].strip()
        split = row["split"].strip()
        manual = row["transcript_manual"].strip()

        # Уникальность clip_id и wav_path
        if not clip_id:
            errors.append(f"dataset.csv строка {idx}: пустой clip_id")
        elif clip_id in seen_clips:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): дубликат clip_id")
        else:
            seen_clips.add(clip_id)

        norm_rel = wav_rel.replace("\\", "/")
        if not norm_rel:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): пустой wav_path")
        elif norm_rel in seen_paths:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): дубликат wav_path '{wav_rel}'")
        else:
            seen_paths.add(norm_rel)

        # Сверка с plan.csv
        plan_row = plan_by_clip.get(clip_id)
        if plan_row is None:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): clip_id отсутствует в plan.csv")
        else:
            for field in ("wav_path", "card_id", "category", "split"):
                actual_val = row[field].strip().replace("\\", "/")
                plan_val = plan_row[field].strip().replace("\\", "/")
                if actual_val != plan_val:
                    errors.append(
                        f"dataset.csv строка {idx} ({clip_id}): поле {field}='{actual_val}' "
                        f"не совпадает с plan.csv ('{plan_val}')"
                    )

        # Сверка с cards.csv
        card_row = cards_by_id.get(card_id)
        if card_row is None:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): card_id '{card_id}' не найден в cards.csv")
        else:
            if category != card_row["category"].strip():
                errors.append(
                    f"dataset.csv строка {idx} ({clip_id}): category='{category}' "
                    f"не совпадает с cards.csv ('{card_row['category'].strip()}')"
                )
            if split != card_row["split"].strip():
                errors.append(
                    f"dataset.csv строка {idx} ({clip_id}): split='{split}' "
                    f"не совпадает с cards.csv ('{card_row['split'].strip()}')"
                )

        # Заполненность speaker_id и transcript_manual
        if not speaker_id:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): не заполнен speaker_id")
        if not manual:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): пустая ручная расшифровка transcript_manual")

        # Учёт разбиения
        if split == "train":
            train_cards.add(card_id)
            split_cat_counts[("train", category)] += 1
        elif split == "test":
            test_cards.add(card_id)
            split_cat_counts[("test", category)] += 1
        else:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): недопустимый split='{split}'")

        # Проверка существования и формата WAV (модуль wave)
        wav_full = data_dir / Path(norm_rel)
        if not wav_full.exists():
            errors.append(f"dataset.csv строка {idx} ({clip_id}): не найден WAV-файл '{wav_rel}'")
        else:
            try:
                info = inspect_wav_header(wav_full)
                wav_stats[clip_id] = info
                if info["comptype"] != "NONE":
                    errors.append(f"{wav_rel} ({clip_id}): сжатый WAV (comptype={info['comptype']}), нужен PCM")
                if info["channels"] != EXPECTED_WAV_CHANNELS:
                    errors.append(f"{wav_rel} ({clip_id}): каналов={info['channels']}, требуется моно (1)")
                if info["sampwidth"] != EXPECTED_WAV_SAMPWIDTH:
                    errors.append(f"{wav_rel} ({clip_id}): разрядность={info['bit_depth']} бит, требуется 16 бит")
                if info["framerate"] != EXPECTED_WAV_RATE:
                    errors.append(f"{wav_rel} ({clip_id}): частота={info['framerate']} Гц, требуется 16000 Гц")
                if info["nframes"] <= 0:
                    errors.append(f"{wav_rel} ({clip_id}): 0 аудиокадров (пустой WAV)")
                elif info["duration_sec"] < 2.0 or info["duration_sec"] > 30.0:
                    warnings.append(
                        f"{wav_rel} ({clip_id}): нестандартная длительность {info['duration_sec']:.2f} с "
                        f"(ориентир методички 5–20 с)"
                    )
            except wave.Error as exc:
                errors.append(f"{wav_rel} ({clip_id}): нечитаемый WAV (не PCM WAV): {exc}")
            except OSError as exc:
                errors.append(f"{wav_rel} ({clip_id}): ошибка чтения файла: {exc}")

    # Пропущенные строки из plan.csv
    missing_from_plan = [r["clip_id"].strip() for r in plan if r["clip_id"].strip() not in seen_clips]
    if missing_from_plan:
        errors.append(f"dataset.csv: отсутствуют clip_id из plan.csv: {missing_from_plan}")

    # Проверка баланса: по 4 записи train и 4 test в каждой категории
    for cat in categories:
        for sp in ("train", "test"):
            cnt = split_cat_counts[(sp, cat)]
            if cnt != EXPECTED_PER_CLASS_SPLIT:
                errors.append(
                    f"Баланс классов: для category='{cat}', split='{sp}' найдено {cnt} записей, "
                    f"требуется {EXPECTED_PER_CLASS_SPLIT}"
                )

    # Проверка отсутствия пересечения карточек между train и test
    shared_cards = sorted(train_cards & test_cards)
    if shared_cards:
        errors.append(f"Утечка карточек: общие card_id в train и test: {shared_cards}")

    print("\n=== 2. Аудит датасета ===")
    if errors:
        print(f"Обнаружено ошибок: {len(errors)}")
        for err in errors:
            print(f"  [ОШИБКА] {err}")
    else:
        durations = [s["duration_sec"] for s in wav_stats.values()]
        print("Все проверки пройдены успешно:")
        print("  - Строки dataset.csv полностью соответствуют plan.csv и cards.csv")
        print("  - clip_id и wav_path уникальны, speaker_id и transcript_manual заполнены")
        print("  - Баланс классов соблюдён: по 4 записи train и 4 записи test на каждый из 4 классов")
        print("  - Общих карточек между train и test нет (0 пересечений)")
        print(f"  - Все {len(wav_stats)} WAV читаются: PCM 16 бит, моно, 16 000 Гц "
              f"(длительность {min(durations):.2f}–{max(durations):.2f} с, "
              f"средняя {np.mean(durations):.2f} с)")

    for w in warnings:
        print(f"  [ПРЕДУПРЕЖДЕНИЕ] {w}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "wav_stats": wav_stats,
        "shared_cards": shared_cards,
    }


# ==========================================================================
# ЧАСТЬ 3 из 5. Автор: Пуговкин Иван (МТ-201)
# Локальное распознавание речи моделью Vosk: загрузка модели, потоковое
# чтение WAV с объединением сегментов, пробный прогон и пакетный ASR теста
# ==========================================================================

# %% 3. Локальное распознавание речи (Vosk)
def load_vosk_model(model_path: Path):
    """Проверяет структуру каталога модели Vosk (am/ и conf/) и загружает её."""
    if not model_path.is_dir():
        raise SystemExit(
            f"Ошибка: папка модели Vosk не найдена: {model_path}\n"
            f"Скачайте vosk-model-small-ru-0.22 и распакуйте в {model_path} "
            f"(или укажите путь через --model)."
        )
    if not (model_path / "am").is_dir() or not (model_path / "conf").is_dir():
        raise SystemExit(
            f"Ошибка: в папке модели {model_path} отсутствуют подпапки am/ и conf/.\n"
            f"Проверьте, что архив распакован без лишней вложенной папки."
        )
    # Отключаем подробный системный вывод Kaldi/Vosk, чтобы не засорять консоль
    vosk.SetLogLevel(-1)
    t0 = time.perf_counter()
    model = vosk.Model(str(model_path))
    elapsed = time.perf_counter() - t0
    print(f"Модель Vosk загружена: {model_path.name} ({elapsed:.2f} с)")
    return model


def recognize_wav(wav_path: Path, model: vosk.Model, chunk_frames: int = 4000):
    """
    Распознаёт один WAV-файл локальной моделью Vosk.

    Ключевые требования методики:
    1. На каждый файл создаётся новый KaldiRecognizer (никакого переноса контекста).
    2. Кадры передаются потоком (chunk_frames = 4000 -> 0.25 с при 16 кГц).
    3. Все завершённые сегменты из AcceptWaveform -> Result() собираются в порядке
       произнесения, затем обязательно добавляется FinalResult() (конец фразы).
    4. Если слов не распознано, возвращается пустая строка "".
    """
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()

        if channels != EXPECTED_WAV_CHANNELS or sampwidth != EXPECTED_WAV_SAMPWIDTH or framerate != EXPECTED_WAV_RATE:
            raise ValueError(
                f"{wav_path}: неверный формат WAV "
                f"(channels={channels}, sampwidth={sampwidth}, rate={framerate})"
            )
        if nframes <= 0:
            raise ValueError(f"{wav_path}: WAV не содержит аудиокадров")

        recognizer = vosk.KaldiRecognizer(model, framerate)
        segments = []
        t0 = time.perf_counter()

        while True:
            data = wf.readframes(chunk_frames)
            if not data:
                break
            if recognizer.AcceptWaveform(data):
                part = json.loads(recognizer.Result()).get("text", "").strip()
                if part:
                    segments.append(part)

        # Обязательно дочитываем финальный незавершённый сегмент в конце файла
        final_part = json.loads(recognizer.FinalResult()).get("text", "").strip()
        if final_part:
            segments.append(final_part)

        elapsed = time.perf_counter() - t0
        duration = nframes / float(framerate)

    transcript = " ".join(segments).strip()
    return {
        "text": transcript,
        "segments": segments,
        "duration_sec": round(duration, 3),
        "asr_time_sec": round(elapsed, 3),
        "rtf": round(elapsed / duration, 3) if duration > 0 else 0.0,
    }


def run_probe_mode(probe_path: Path, model_path: Path):
    """Пробный запуск Vosk на одном WAV вне датасета (п. 5.4 методички)."""
    print("=== Пробная проверка WAV (раздел 5.4) ===")
    if not probe_path.exists():
        raise SystemExit(f"Пробный файл не найден: {probe_path}")
    info = inspect_wav_header(probe_path)
    print(f"Файл: {probe_path}")
    print(f"Формат: {info['channels']} канал(а), {info['bit_depth']} бит, "
          f"{info['framerate']} Гц, кадров={info['nframes']}, длительность={info['duration_sec']:.2f} с")
    model = load_vosk_model(model_path)
    res = recognize_wav(probe_path, model)
    print(f"Сегментов: {len(res['segments'])} -> {res['segments']}")
    print(f"Итоговый текст Vosk: '{res['text']}'")
    print(f"Время распознавания: {res['asr_time_sec']:.2f} с (RTF={res['rtf']:.2f})")


def transcribe_test_set(data_dir: Path, test_rows: list, model_path: Path):
    """Распознаёт все 16 тестовых WAV, сохраняя исходный текст Vosk (включая '')."""
    print("\n=== 3. Локальное распознавание тестовых WAV (Vosk) ===")
    model = load_vosk_model(model_path)

    asr_results = []
    total_audio = 0.0
    total_time = 0.0
    empty_count = 0

    for idx, row in enumerate(test_rows, start=1):
        clip_id = row["clip_id"].strip()
        wav_full = data_dir / Path(row["wav_path"].strip().replace("\\", "/"))
        res = recognize_wav(wav_full, model)
        total_audio += res["duration_sec"]
        total_time += res["asr_time_sec"]
        if res["text"] == "":
            empty_count += 1

        preview = res["text"] if len(res["text"]) <= 75 else res["text"][:72] + "..."
        print(f"  [{idx:02d}/{len(test_rows)}] {clip_id:<18} ({res['duration_sec']:4.1f} с, "
              f"ASR {res['asr_time_sec']:.2f} с): '{preview}'")
        asr_results.append({
            "clip_id": clip_id,
            "transcript_asr": res["text"],
            "duration_sec": res["duration_sec"],
            "asr_time_sec": res["asr_time_sec"],
            "segments_count": len(res["segments"]),
        })

    avg_rtf = total_time / total_audio if total_audio > 0 else 0.0
    print(f"\nИтого распознано: {len(test_rows)} WAV, суммарно {total_audio:.1f} с аудио "
          f"за {total_time:.2f} с (средний RTF={avg_rtf:.3f}).")
    print(f"Пустых автоматических расшифровок: {empty_count}")

    return asr_results, empty_count


# ==========================================================================
# ЧАСТЬ 4 из 5. Автор: Солдатенков Владимир (МТ-203)
# Единообразная нормализация, обучение TF-IDF + LogisticRegression на train,
# парный эксперимент на test (ручной vs Vosk), macro-F1, матрицы ошибок и
# предметный разбор трёх клипов с анализом вклада слов
# ==========================================================================

# %% 4. Нормализация, обучение классификатора и парная оценка
PUNCT_TO_SPACE_RX = re.compile(r"[^\w\s]|_", flags=re.UNICODE)
MULTI_SPACE_RX = re.compile(r"\s+")

# Настройки векторизатора и классификатора зафиксированы ДО проверки на test
TFIDF_PARAMS = dict(
    lowercase=False,          # нижний регистр уже выполнен в normalize_text()
    ngram_range=(1, 2),       # униграммы + биграммы для устойчивости на малом train (16 фраз)
    sublinear_tf=True,        # логарифмическое сглаживание частоты слов
    min_df=1,
    token_pattern=r"(?u)\b\w+\b",
)

LOGREG_PARAMS = dict(
    C=1.0,                    # стандартная L2-регуляризация без подгонки под test
    max_iter=1000,
    random_state=42,
)


def normalize_text(text: str) -> str:
    """
    Единая функция нормализации для ручных и автоматических расшифровок (п. 4.4):
    - нижний регистр;
    - замена знаков пунктуации пробелами;
    - удаление лишних пробелов.
    Пустая строка сохраняется пустой и передаётся модели без подмены.
    """
    if text is None:
        return ""
    s = str(text).lower()
    s = PUNCT_TO_SPACE_RX.sub(" ", s)
    s = MULTI_SPACE_RX.sub(" ", s).strip()
    return s


def explain_prediction(norm_text: str, target_class: str, vectorizer: TfidfVectorizer,
                       clf: LogisticRegression, top_n: int = 5):
    """
    Вычисляет вклад конкретных слов/биграмм текста в линейную оценку (логит)
    выбранного класса: contribution(j) = tfidf(j) * coef[class_idx, j].
    Позволяет объективно объяснить, какие слова повлияли на решение классификатора.
    """
    if not norm_text:
        return []
    vec = vectorizer.transform([norm_text])
    feature_names = vectorizer.get_feature_names_out()
    class_idx = list(clf.classes_).index(target_class)
    weights = clf.coef_[class_idx]

    nonzero_idx = vec.nonzero()[1]
    contribs = []
    for j in nonzero_idx:
        score = float(vec[0, j] * weights[j])
        contribs.append((feature_names[j], round(score, 4)))

    # Сортируем по положительному вкладу в пользу предсказанного класса
    contribs.sort(key=lambda item: item[1], reverse=True)
    return contribs[:top_n]


def select_three_clips_for_analysis(records: list):
    """
    Выбирает 3 тестовых клипа для разбора по правилу п. 4.7 методички:
    1) сначала клипы со сменой категории (pred_manual != pred_asr);
    2) затем клипы, где есть ошибка на автоматическом или ручном тексте;
    3) если таких меньше трёх — дополняем клипами с сохранённым верным предсказанием.
    """
    def priority_key(rec):
        changed = rec["pred_manual"] != rec["pred_asr"]
        err_asr = rec["pred_asr"] != rec["category"]
        err_man = rec["pred_manual"] != rec["category"]
        if changed and err_asr and not err_man:
            tier = 0  # ручной верен, ASR испортил категорию
        elif changed:
            tier = 1  # любая смена категории
        elif err_man or err_asr:
            tier = 2  # ошибка уже на ручном тексте (или на обоих)
        else:
            tier = 3  # верное совпадение
        return (tier, rec["clip_id"])

    ranked = sorted(records, key=priority_key)
    return ranked[:3]


def run_paired_experiment(train_rows: list, test_rows: list, asr_results: list, categories: list):
    """
    Обучает TF-IDF + LogisticRegression строго на ручных расшифровках train
    и выполняет парный эксперимент на одних и тех же 16 клипах test.
    """
    print("\n=== 4. Обучение модели и парный эксперимент (ручной текст vs Vosk) ===")

    # 4.1. Нормализация train (только ручные расшифровки)
    train_norm = [normalize_text(r["transcript_manual"]) for r in train_rows]
    y_train = [r["category"].strip() for r in train_rows]

    # 4.2. Обучение TF-IDF и логистической регрессии только на train
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vectorizer.fit_transform(train_norm)

    clf = LogisticRegression(**LOGREG_PARAMS)
    clf.fit(X_train, y_train)
    print(f"Обучено на {len(train_rows)} ручных расшифровках train; "
          f"размер словаря TF-IDF: {len(vectorizer.vocabulary_)} признаков.")

    # 4.3. Нормализация test: одинаковая функция для ручного и автоматического текста
    asr_by_clip = {r["clip_id"]: r["transcript_asr"] for r in asr_results}
    y_true = [r["category"].strip() for r in test_rows]
    test_manual_raw = [r["transcript_manual"].strip() for r in test_rows]
    test_asr_raw = [asr_by_clip[r["clip_id"].strip()] for r in test_rows]

    test_manual_norm = [normalize_text(t) for t in test_manual_raw]
    test_asr_norm = [normalize_text(t) for t in test_asr_raw]

    # 4.4. Применение того же TF-IDF (без повторного обучения!) и той же модели
    X_test_manual = vectorizer.transform(test_manual_norm)
    X_test_asr = vectorizer.transform(test_asr_norm)

    pred_manual = list(clf.predict(X_test_manual))
    pred_asr = list(clf.predict(X_test_asr))
    proba_manual = clf.predict_proba(X_test_manual)
    proba_asr = clf.predict_proba(X_test_asr)
    clf_classes = list(clf.classes_)

    # 4.5. Расчёт метрик на одних и тех же 16 клипах
    macro_f1_manual = float(f1_score(y_true, pred_manual, labels=categories, average="macro", zero_division=0))
    macro_f1_asr = float(f1_score(y_true, pred_asr, labels=categories, average="macro", zero_division=0))
    delta_f1 = macro_f1_asr - macro_f1_manual

    pr_man = precision_recall_fscore_support(y_true, pred_manual, labels=categories, zero_division=0)
    pr_asr = precision_recall_fscore_support(y_true, pred_asr, labels=categories, zero_division=0)

    cm_manual = confusion_matrix(y_true, pred_manual, labels=categories)
    cm_asr = confusion_matrix(y_true, pred_asr, labels=categories)

    changed_clips = []
    manual_error_clips = []
    asr_error_clips = []
    records = []

    for i, row in enumerate(test_rows):
        cid = row["clip_id"].strip()
        pm_conf = float(proba_manual[i][clf_classes.index(pred_manual[i])])
        pa_conf = float(proba_asr[i][clf_classes.index(pred_asr[i])])

        rec = {
            "clip_id": cid,
            "speaker_id": row["speaker_id"].strip(),
            "category": y_true[i],
            "transcript_manual": test_manual_raw[i],
            "transcript_asr": test_asr_raw[i],
            "norm_manual": test_manual_norm[i],
            "norm_asr": test_asr_norm[i],
            "pred_manual": pred_manual[i],
            "pred_asr": pred_asr[i],
            "conf_manual": round(pm_conf, 4),
            "conf_asr": round(pa_conf, 4),
            "top_words_manual": explain_prediction(test_manual_norm[i], pred_manual[i], vectorizer, clf),
            "top_words_asr": explain_prediction(test_asr_norm[i], pred_asr[i], vectorizer, clf),
        }
        records.append(rec)
        if pred_manual[i] != pred_asr[i]:
            changed_clips.append(rec)
        if pred_manual[i] != y_true[i]:
            manual_error_clips.append(rec)
        if pred_asr[i] != y_true[i]:
            asr_error_clips.append(rec)

    empty_asr_count = sum(1 for t in test_asr_norm if t == "")

    print(f"\nРезультаты на 16 тестовых клипах:")
    print(f"  Macro-F1 (ручной текст):          {macro_f1_manual:.4f}")
    print(f"  Macro-F1 (автоматический Vosk):   {macro_f1_asr:.4f}")
    print(f"  Разница (Vosk минус ручной):      {delta_f1:+.4f}")
    print(f"  Ошибок на ручном тексте:          {len(manual_error_clips)} из {len(test_rows)}")
    print(f"  Ошибок на автоматическом тексте:  {len(asr_error_clips)} из {len(test_rows)}")
    print(f"  Записей со сменой категории:      {len(changed_clips)}")
    print(f"  Пустых расшифровок Vosk:          {empty_asr_count}")

    print("\nF1 по каждому классу:")
    print(f"  {'Класс':<12} {'F1 (ручной)':>12} {'F1 (Vosk)':>12}")
    for idx, cat in enumerate(categories):
        print(f"  {cat:<12} {pr_man[2][idx]:>12.4f} {pr_asr[2][idx]:>12.4f}")

    def print_cm(title, cm):
        print(f"\n{title} (строки = истинный класс, столбцы = предсказанный):")
        header = f"  {'true \\ pred':<12} " + " ".join(f"{c:>10}" for c in categories)
        print(header)
        for idx, cat in enumerate(categories):
            vals = " ".join(f"{int(v):>10}" for v in cm[idx])
            print(f"  {cat:<12} {vals}")

    print_cm("Матрица ошибок — ручной текст", cm_manual)
    print_cm("Матрица ошибок — автоматический текст Vosk", cm_asr)

    selected_three = select_three_clips_for_analysis(records)
    print("\nОтобранные 3 клипа для разбора:")
    for rec in selected_three:
        status = "смена категории" if rec["pred_manual"] != rec["pred_asr"] else (
            "ошибка на обоих" if rec["pred_manual"] != rec["category"] else "предсказание сохранилось"
        )
        print(f"  - {rec['clip_id']} (истинный={rec['category']}, ручной={rec['pred_manual']}, "
              f"Vosk={rec['pred_asr']}) [{status}]")

    return {
        "vocab_size": len(vectorizer.vocabulary_),
        "macro_f1_manual": macro_f1_manual,
        "macro_f1_asr": macro_f1_asr,
        "delta_f1": delta_f1,
        "per_class_f1_manual": {c: float(pr_man[2][i]) for i, c in enumerate(categories)},
        "per_class_f1_asr": {c: float(pr_asr[2][i]) for i, c in enumerate(categories)},
        "cm_manual": cm_manual,
        "cm_asr": cm_asr,
        "records": records,
        "changed_clips": changed_clips,
        "manual_error_clips": manual_error_clips,
        "asr_error_clips": asr_error_clips,
        "empty_asr_count": empty_asr_count,
        "selected_three": selected_three,
    }


# ==========================================================================
# ЧАСТЬ 5 из 5. Автор: Барышников Георгий (МТ-201)
# Сохранение predictions.csv, confusion_manual.csv, confusion_asr.csv,
# формирование отчёта report.txt по шаблону и графика матриц ошибок
# ==========================================================================

# %% 5. Сохранение результатов и отчёта
def save_predictions_csv(out_path: Path, records: list):
    """Сохраняет predictions.csv строго в формате Шаблоны/predictions.csv (utf-8-sig)."""
    cols = ["clip_id", "category", "transcript_manual", "transcript_asr", "pred_manual", "pred_asr"]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in cols})


def save_confusion_csv(out_path: Path, cm: np.ndarray, categories: list):
    """Сохраняет матрицу ошибок строго по формату раздела 7 (первая ячейка true_category)."""
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_category"] + list(categories))
        for idx, cat in enumerate(categories):
            writer.writerow([cat] + [int(v) for v in cm[idx]])


def format_cm_text(cm: np.ndarray, categories: list) -> str:
    header = f"{'true_category':<14}" + "".join(f"{c:>12}" for c in categories)
    lines = [header, "-" * len(header)]
    for idx, cat in enumerate(categories):
        lines.append(f"{cat:<14}" + "".join(f"{int(v):>12}" for v in cm[idx]))
    return "\n".join(lines)


def format_top_words(contribs: list) -> str:
    if not contribs:
        return "нет совпадающих со словарём train признаков (или пустой текст)"
    return ", ".join(f"«{w}» ({score:+.3f})" for w, score in contribs)


def describe_cm_errors(cm: np.ndarray, categories: list) -> str:
    pairs = []
    for i, true_c in enumerate(categories):
        for j, pred_c in enumerate(categories):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), true_c, pred_c))
    if not pairs:
        return "ошибок классификации нет (все 16 тестовых записей распознаны в верный класс)."
    pairs.sort(reverse=True)
    return "; ".join(f"{true_c} -> {pred_c}: {cnt} шт." for cnt, true_c, pred_c in pairs)


def build_report_text(summary: dict, audit: dict, exp: dict, categories: list,
                      category_names: dict, model_path: Path) -> str:
    """Формирует report.txt строго по структуре Шаблоны/report.txt."""
    py_ver = sys.version.split()[0]
    counts = summary["counts_by_split"]
    speakers = summary["speakers_by_split"]
    n_train = sum(counts["train"].values())
    n_test = sum(counts["test"].values())

    lines = [
        "ЛР № 4. Голосовая диспетчерская",
        f"Группа и участники: {TEAM_INFO}",
        f"Номер и название варианта: {VARIANT_TITLE}",
        "",
        "1. Данные",
        f"Всего записей: {n_train + n_test} WAV (train: {n_train}, test: {n_test}).",
        "",
        "Количество записей по классам:",
        f"{'Код класса':<14} {'Категория':<24} {'train':>6} {'test':>6} {'Всего':>6}",
    ]
    for cat in categories:
        tr = counts["train"][cat]
        te = counts["test"][cat]
        lines.append(f"{cat:<14} {category_names.get(cat, cat):<24} {tr:>6} {te:>6} {tr + te:>6}")

    lines.append("")
    lines.append(f"Число дикторов: {len(summary['all_speakers'])} ({', '.join(summary['all_speakers'])}).")
    for spk in summary["all_speakers"]:
        lines.append(f"  - {spk}: train = {speakers['train'][spk]}, test = {speakers['test'][spk]}")

    durations = [s["duration_sec"] for s in audit["wav_stats"].values()]
    lines.extend([
        "",
        "Результаты аудита данных:",
        "  - Формат WAV: все 32 файла проверены модулем wave — PCM 16 бит, моно, 16 000 Гц, "
        f"ненулевая длина ({min(durations):.2f}–{max(durations):.2f} с, средняя {np.mean(durations):.2f} с).",
        "  - Полнота и структура: все 32 строки dataset.csv совпадают с plan.csv и cards.csv; "
        "clip_id и wav_path уникальны; speaker_id и transcript_manual заполнены без пропусков.",
        "  - Разбиение и баланс: в каждом из 4 классов ровно 4 записи train и 4 записи test; "
        "общих карточек между train и test нет (0 пересечений).",
        "",
        "2. Метод",
        f"Версия Python: {py_ver}; библиотеки: vosk==0.3.45, scikit-learn=={sklearn.__version__}.",
        f"Модель распознавания речи Vosk: {model_path.name} (локальное потоковое распознавание, "
        "новый KaldiRecognizer на каждый файл, объединение всех завершённых сегментов и финального сегмента).",
        "Правила нормализации (одинаково для ручных и автоматических расшифровок): "
        "приведение к нижнему регистру, замена пунктуации пробелами, схлопывание лишних пробелов; "
        "пустой ответ Vosk сохраняется пустой строкой и передаётся модели.",
        f"Настройки TF-IDF: ngram_range={TFIDF_PARAMS['ngram_range']}, "
        f"sublinear_tf={TFIDF_PARAMS['sublinear_tf']}, min_df={TFIDF_PARAMS['min_df']}, "
        f"token_pattern={TFIDF_PARAMS['token_pattern']!r} (размер словаря на train: {exp['vocab_size']}).",
        f"Настройки логистической регрессии: C={LOGREG_PARAMS['C']}, "
        f"max_iter={LOGREG_PARAMS['max_iter']}, random_state={LOGREG_PARAMS['random_state']}.",
        "Обучение: TF-IDF и логистическая регрессия обучены только на 16 ручных расшифровках train "
        "(вход — нормализованный текст обращения, целевая метка — код категории). "
        "К 16 тестовым записям (оба прогона) применён уже обученный TF-IDF без повторного обучения.",
        "",
        "3. Результаты на одних и тех же 16 клипах",
        f"Macro-F1 для ручного текста: {exp['macro_f1_manual']:.4f}",
        f"Macro-F1 для автоматического текста: {exp['macro_f1_asr']:.4f}",
        f"Разница (автоматический минус ручной): {exp['delta_f1']:+.4f}",
        f"Число записей со сменой категории: {len(exp['changed_clips'])}",
        f"Число пустых автоматических расшифровок: {exp['empty_asr_count']}",
        "",
        "Матрица ошибок — ручной текст (confusion_manual.csv):",
        format_cm_text(exp["cm_manual"], categories),
        f"Ошибки на ручном тексте: {describe_cm_errors(exp['cm_manual'], categories)}",
        "",
        "Матрица ошибок — автоматический текст Vosk (confusion_asr.csv):",
        format_cm_text(exp["cm_asr"], categories),
        f"Ошибки на автоматическом тексте: {describe_cm_errors(exp['cm_asr'], categories)}",
        "",
        "4. Разбор трёх клипов",
    ])

    for idx, rec in enumerate(exp["selected_three"], start=1):
        changed_str = "да (категория сменилась)" if rec["pred_manual"] != rec["pred_asr"] else "нет (предсказание сохранилось)"
        lines.extend([
            f"Клип {idx}: {rec['clip_id']} (диктор {rec['speaker_id']})",
            f"  Истинный класс: {rec['category']} ({category_names.get(rec['category'], rec['category'])})",
            f"  Ручной текст:         {rec['transcript_manual']}",
            f"  Автоматический текст: {rec['transcript_asr'] if rec['transcript_asr'] else '<ПУСТАЯ СТРОКА>'}",
            f"  Предсказания: ручной -> {rec['pred_manual']} (p={rec['conf_manual']:.2f}); "
            f"Vosk -> {rec['pred_asr']} (p={rec['conf_asr']:.2f}); смена категории: {changed_str}.",
            f"  Слова, повлиявшие на решение (ручной): {format_top_words(rec['top_words_manual'])}.",
            f"  Слова, повлиявшие на решение (Vosk):   {format_top_words(rec['top_words_asr'])}.",
            "",
        ])

    # Раздел 5. Вывод
    if exp["changed_clips"]:
        changed_desc = "; ".join(
            f"{r['clip_id']} (истинный {r['category']}: {r['pred_manual']} -> {r['pred_asr']})"
            for r in exp["changed_clips"]
        )
    else:
        changed_desc = "ни одна заявка не сменила категорию после распознавания Vosk."

    if exp["manual_error_clips"]:
        manual_err_desc = "; ".join(
            f"{r['clip_id']} (истинный {r['category']}, предсказано {r['pred_manual']})"
            for r in exp["manual_error_clips"]
        )
    else:
        manual_err_desc = "на ручном тексте ошибок классификации не возникло (все 16 клипов классифицированы верно)."

    if summary["overlap_speakers"]:
        speaker_conclusion = (
            f"Дикторы из test ({', '.join(sorted(speakers['test']))}) встречались в train "
            f"(пересечение: {', '.join(summary['overlap_speakers'])}). "
            "По такому эксперименту нельзя судить о качестве распознавания и классификации на новых голосах."
        )
    else:
        speaker_conclusion = (
            f"Обучающую часть записал диктор(ы) {', '.join(sorted(speakers['train']))}, "
            f"а тестовую — {', '.join(sorted(speakers['test']))}, без пересечения дикторов. "
            "Таким образом, проверка выполнена на новом голосе и независимой манере формулировок, "
            "хотя из-за малого числа дикторов (по 1 в каждой части) и небольшого объёма выборки "
            "(16 train / 16 test) оценки качества имеют высокий разброс и отражают работу модели на одном новом дикторе."
        )

    lines.extend([
        "5. Вывод",
        f"Смена категории после распознавания: {changed_desc}",
        f"Ошибки уже на ручном тексте: {manual_err_desc}",
        f"Влияние состава дикторов train/test: {speaker_conclusion}",
        "Общий итог: при малом размере обучающей выборки (по 4 примера на класс) линейный классификатор "
        "TF-IDF + логистическая регрессия опирается на ключевую предметную лексику каждой категории. "
        "Если Vosk сохраняет ключевые существительные и глаголы темы, предсказание остаётся устойчивым "
        "даже при отдельных ошибках в окончаниях и служебных словах; искажение или пропуск ключевых слов "
        "приводит к падению уверенности или смене класса.",
    ])

    return "\n".join(lines) + "\n"


def save_confusion_plot(out_path: Path, cm_manual: np.ndarray, cm_asr: np.ndarray, categories: list):
    """Опциональная визуализация двух матриц ошибок рядом (не падает без matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[!] matplotlib недоступен ({exc}) — график матриц ошибок пропускаем.")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=150, layout="constrained")
    vmax = max(int(cm_manual.max()), int(cm_asr.max()), 1)

    for ax, cm, title in (
        (axes[0], cm_manual, "Матрица ошибок (ручной текст)"),
        (axes[1], cm_asr, "Матрица ошибок (Vosk ASR)"),
    ):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(categories)))
        ax.set_yticks(range(len(categories)))
        ax.set_xticklabels(categories, rotation=25, ha="right", fontsize=8)
        ax.set_yticklabels(categories, fontsize=8)
        ax.set_xlabel("Предсказанный класс", fontsize=9)
        ax.set_ylabel("Истинный класс", fontsize=9)
        for i in range(len(categories)):
            for j in range(len(categories)):
                val = int(cm[i, j])
                color = "white" if val > vmax * 0.55 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main():
    args = parse_args()
    data_dir = Path(args.data)
    model_path = Path(args.model)
    out_dir = Path(args.out)

    # Специальный режим проверки пробного WAV (раздел 5.4 методички)
    if args.probe:
        run_probe_mode(Path(args.probe), model_path)
        return

    print(f"Python: {sys.version.split()[0]} | vosk: 0.3.45 | scikit-learn: {sklearn.__version__}")
    print(f"Папка данных: {data_dir.resolve()}")
    print(f"Модель Vosk:  {model_path.resolve()}")

    tables = load_tables(data_dir)
    categories = tables["categories"]
    category_names = tables["category_names"]

    summary = summarize_dataset(tables["dataset"], categories, category_names)
    audit = audit_dataset(data_dir, tables)
    if not audit["ok"]:
        raise SystemExit(
            "\nАудит датасета не пройден. Исправьте перечисленные ошибки и запустите lab4.py повторно."
        )

    train_rows = [r for r in tables["dataset"] if r["split"].strip() == "train"]
    test_rows = [r for r in tables["dataset"] if r["split"].strip() == "test"]

    asr_results, _ = transcribe_test_set(data_dir, test_rows, model_path)
    exp = run_paired_experiment(train_rows, test_rows, asr_results, categories)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    cm_man_path = out_dir / "confusion_manual.csv"
    cm_asr_path = out_dir / "confusion_asr.csv"
    report_path = out_dir / "report.txt"
    plot_path = out_dir / "confusion_matrices.png"

    save_predictions_csv(pred_path, exp["records"])
    save_confusion_csv(cm_man_path, exp["cm_manual"], categories)
    save_confusion_csv(cm_asr_path, exp["cm_asr"], categories)

    if args.write_report:
        report_text = build_report_text(summary, audit, exp, categories, category_names, model_path)
        report_path.write_text(report_text, encoding="utf-8")

    plotted = save_confusion_plot(plot_path, exp["cm_manual"], exp["cm_asr"], categories)

    print("\n=== 5. Сохранение результатов ===")
    print(f"  predictions.csv        -> {pred_path}")
    print(f"  confusion_manual.csv   -> {cm_man_path}")
    print(f"  confusion_asr.csv      -> {cm_asr_path}")
    if args.write_report:
        print(f"  report.txt             -> {report_path}")
    if plotted:
        print(f"  confusion_matrices.png -> {plot_path}")
    print("\nГотово.")


if __name__ == "__main__":
    main()
