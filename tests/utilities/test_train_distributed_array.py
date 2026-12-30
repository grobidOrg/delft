"""The commands scripts/train_distributed_array.sh gives its array tasks, from its dry runs and a fake sbatch."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "train_distributed_array.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def submit(tmp_path):
    """Run the script with only the settings given, on a directory of empty training files."""
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for model in ("header", "citation", "date"):
        (train_dir / f"{model}.train").touch()

    def run(*args, **settings):
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "DRY_RUN": "true", "TRAIN_DIR": str(train_dir)}
        env.update(settings)
        return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)

    return run


def commands(result):
    assert result.returncode == 0, result.stderr
    return [line.split("grobidTagger ")[1] for line in result.stdout.splitlines() if "grobidTagger " in line]


def test_grobid_uses_the_settings_of_the_table_and_chains_three_trainings(submit):
    first, second, third = commands(submit("grobid", TASKS="header:BidLSTM_CRF_FEATURES", OUTPUT_DIR="/out"))

    assert first.startswith("header train --architecture BidLSTM_CRF_FEATURES --embedding glove-840B --output /out ")
    assert "--batch-size 3 " in first and "--max-sequence-length 3000 " in first
    assert "--incremental" not in first
    assert second == f"{first} --incremental --input-model /out/iter0"
    assert third == f"{first} --incremental --input-model /out/iter1"


def test_grobid_tasks_keep_the_order_of_the_table(submit):
    lines = commands(submit("grobid", TASKS="citation:BidLSTM_CRF_FEATURES header", ITERATIONS="1", BATCH_SIZE="7"))

    assert [line.split(" --embedding")[0] for line in lines] == [
        "header train --architecture BidLSTM_ChainCRF_FEATURES",
        "header train --architecture BidLSTM_CRF_FEATURES",
        "citation train --architecture BidLSTM_CRF_FEATURES",
    ]
    assert all("--batch-size 7 " in line for line in lines)


@pytest.mark.parametrize(
    "profile, settings, message",
    [
        ("grobid", {"TASKS": "unknown"}, "matches 'unknown'"),
        ("grobid", {"MODELS": "header"}, "use TASKS"),
        ("grobid", {"ITERATION_DIR": "/out"}, "use OUTPUT_DIR"),
        ("grobid", {"INCREMENTAL": "true"}, "trains from scratch"),
        ("train", {"MODELS": "date", "TASKS": "header"}, "TASKS is not a setting of the train profile"),
        ("train", {"MODELS": "date", "OUTPUT_DIR": "/out"}, "OUTPUT_DIR is not a setting of the train profile"),
    ],
)
def test_settings_that_would_be_ignored_are_refused(submit, profile, settings, message):
    result = submit(profile, **settings)

    assert result.returncode == 2
    assert message in result.stderr


def test_the_other_profiles_keep_their_defaults(submit):
    (command,) = commands(submit("train", MODELS="date", ARCHITECTURES="BidLSTM_CRF"))

    assert command.startswith("date train --architecture BidLSTM_CRF --input ")
    assert "--output" not in command and "--batch-size" not in command


def test_a_submitted_task_runs_the_commands_of_the_dry_run(submit, tmp_path):
    """The task gets its settings as arguments: run it as sbatch would, with a python that prints its arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(
        "#!/bin/bash\n"
        'while [[ "$1" != *.sh ]]; do shift; done\n'
        'env -i PATH="$PATH" HOME="$HOME" SLURM_ARRAY_TASK_ID=1 bash "$@" >&2\n'
        "echo 1\n"
    )
    python = bin_dir / "python"
    out = tmp_path / "out"
    python.write_text(f'#!/bin/bash\nmkdir -p "{out}/header-BidLSTM_CRF_FEATURES"\n')
    sbatch.chmod(0o755)
    python.chmod(0o755)
    settings = {
        "TASKS": "header",
        "OUTPUT_DIR": str(out),
        "ITERATIONS": "2",
        "MAX_SEQUENCE_LENGTH": "2000",
        "EXTRA_ARGS": "--max-epoch 1",
        "PYTHON_BIN": str(python),
    }
    expected = commands(submit("grobid", **settings))[2:]

    result = submit("grobid", DRY_RUN="false", PATH=f"{bin_dir}:{os.environ['PATH']}", **settings)

    assert result.returncode == 0, result.stderr
    ran = [line.split("grobidTagger ")[1] for line in result.stderr.splitlines() if "grobidTagger " in line]
    assert ran == expected
    assert (out / "iter1" / "header-BidLSTM_CRF_FEATURES").is_dir()
