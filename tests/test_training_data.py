"""El dataset sintético y el entrenamiento respetan el contrato de datos."""

import csv
from pathlib import Path

import pytest

from app.ml.dataset_contract import CHANNELS, COLUMNS, GROUPS
from training.check_realism import run_checks
from training.generate_synthetic_dataset import generate_rows, write_csv
from training.train_model import load_datasets

BACKEND_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_DATASET = BACKEND_ROOT / "data" / "alztest_synthetic_es_v2.csv"


def test_generated_rows_follow_the_contract(tmp_path):
    rows = generate_rows(participant_count=20, decline_share=0.6, seed=1)
    output = tmp_path / "sintetico.csv"
    write_csv(rows, output)

    with output.open(encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert tuple(table[0]) == COLUMNS
    assert {row["channel"] for row in table} <= set(CHANNELS)
    assert {row["group"] for row in table} <= set(GROUPS)


def test_generator_is_reproducible():
    assert generate_rows(10, 0.6, seed=3) == generate_rows(10, 0.6, seed=3)


def test_committed_synthetic_dataset_meets_every_realism_target():
    """Si alguien cambia el generador o los objetivos, el dataset del repo tiene que seguir cumpliendo."""
    results, summary = run_checks(COMMITTED_DATASET)
    failed = [f"{result.name}: {result.measured} (objetivo {result.expected})" for result in results if not result.passed]
    assert not failed, failed


def test_simulated_tests_are_left_out_of_training_unless_asked(tmp_path):
    rows = generate_rows(participant_count=30, decline_share=0.6, seed=5)
    for row in rows[:4]:
        row["group"], row["label"] = "simulado", 1
    dataset_path = tmp_path / "con_simulados.csv"
    write_csv(rows, dataset_path)

    default = load_datasets([dataset_path], "es")
    included = load_datasets([dataset_path], "es", include_simulated=True)
    assert default.skipped_simulated == 4
    assert len(included.labels) == len(default.labels) + 4 - (included.skipped_too_short - default.skipped_too_short)


def test_people_from_different_sources_are_not_mixed(tmp_path):
    rows = generate_rows(participant_count=10, decline_share=0.6, seed=9)
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(rows, first)
    write_csv([{**row, "source": "otra-fuente"} for row in rows], second)

    dataset = load_datasets([first, second], "es")
    assert len(set(dataset.groups)) == 2 * len({row["participant_id"] for row in rows if row["transcript"]})


@pytest.mark.parametrize("missing", ["participant_id", "transcript", "label"])
def test_csv_without_required_columns_is_rejected(tmp_path, missing):
    rows = generate_rows(participant_count=3, decline_share=0.6, seed=2)
    path = tmp_path / "incompleto.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        columns = [column for column in COLUMNS if column != missing]
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=missing):
        load_datasets([path], "es")
