"""The commands scripts/train_distributed_array.sh gives its array tasks, from its dry runs and a fake sbatch.

The script is the same on dev (PyTorch) and on master (TensorFlow) apart from its line FRAMEWORK=, and so is this file:
both versions are tested on both branches."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CHECKOUT = Path(__file__).parents[2]
SCRIPT = CHECKOUT / "scripts" / "train_distributed_array.sh"


def bash_runs_the_script():
    """The script needs bash 4.4, macOS comes with bash 3.2."""
    if shutil.which("bash") is None:
        return False
    check = "((BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] >= 404))"
    return subprocess.run(["bash", "-c", check]).returncode == 0


pytestmark = pytest.mark.skipif(not bash_runs_the_script(), reason="needs bash 4.4 or later")


@pytest.fixture(params=["pytorch", "tensorflow"])
def framework(request):
    return request.param


@pytest.fixture
def submit(tmp_path, framework):
    """Run the script with only the settings given, on a directory of empty training files."""
    text, replaced = re.subn(r"^FRAMEWORK=\w+", f"FRAMEWORK={framework}", SCRIPT.read_text(), flags=re.MULTILINE)
    assert replaced == 1
    script = tmp_path / SCRIPT.name
    script.write_text(text)
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for model in ("header", "citation", "date"):
        (train_dir / f"{model}.train").touch()

    def run(*args, **settings):
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "DRY_RUN": "true", "TRAIN_DIR": str(train_dir)}
        env["CONTAINER_WORKDIR"] = str(CHECKOUT)
        env.update(settings)
        return subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True)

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


@pytest.mark.parametrize("profile, selection", [("grobid", "TASKS"), ("train", "MODELS")])
def test_input_is_the_training_file_of_one_model(submit, tmp_path, profile, selection):
    data = tmp_path / "header-new-261231.train"
    settings = {selection: "header", "TRAIN_DIR": "", "INPUT": str(data)}

    missing = submit(profile, **settings)
    data.touch()
    result = submit(profile, **settings)

    assert missing.returncode == 2 and str(data) in missing.stderr
    assert all(re.findall(r"--input (\S+)", command) == [str(data)] for command in commands(result))
    assert re.search(rf"^  header +{re.escape(str(data))}$", result.stdout, flags=re.MULTILINE)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"TASKS": "header citation", "TRAIN_DIR": ""}, "2 are selected"),
        ({"TASKS": "header"}, "INPUT and TRAIN_DIR both"),
        ({"TASKS": "header", "INPUT": "", "EXTRA_ARGS": "--max-epoch 1 --input /a.train"}, "use INPUT"),
        ({"TASKS": "header", "INPUT": "", "EXTRA_ARGS": "--input=/a.train"}, "use INPUT"),
    ],
)
def test_an_ambiguous_input_is_refused(submit, tmp_path, settings, message):
    result = submit("grobid", **{"INPUT": str(tmp_path / "train" / "header.train"), **settings})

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
        "TRAIN_DIR": "",
        "INPUT": str(tmp_path / "train" / "header.train"),
    }
    expected = commands(submit("grobid", **settings))[2:]

    result = submit("grobid", DRY_RUN="false", PATH=f"{bin_dir}:{os.environ['PATH']}", **settings)

    assert result.returncode == 0, result.stderr
    ran = [line.split("grobidTagger ")[1] for line in result.stderr.splitlines() if "grobidTagger " in line]
    assert ran == expected
    assert (out / "iter1" / "header-BidLSTM_CRF_FEATURES").is_dir()


def test_an_option_the_application_does_not_have_is_refused(submit):
    result = submit("train", MODELS="date", EXTRA_ARGS="--patience 3 --no-such-option 1")

    assert result.returncode == 2
    assert "has no option --no-such-option" in result.stderr


def test_the_models_of_a_sweep_are_kept_apart(submit, framework):
    if framework == "pytorch" and '"--suffix"' not in (CHECKOUT / "delft/applications/grobidTagger.py").read_text():
        pytest.skip("the tagger of this checkout has no --suffix")

    lines = commands(submit("sweep", "date", "--architecture", "BidLSTM_CRF", "--batch-size", "8,16", TRAIN_DIR=""))

    option = "--suffix " if framework == "pytorch" else "--output data/models/sequenceLabelling/"
    assert [line.split(option)[1] for line in lines] == ["batchsize8 --wandb", "batchsize16 --wandb"]


@pytest.mark.parametrize("framework", ["tensorflow"], indirect=True)
@pytest.mark.parametrize(
    "args, settings, message",
    [
        (["grobid"], {"TASKS": "header", "SUFFIX": "v2"}, "use another OUTPUT_DIR"),
        (["train"], {"MODELS": "date", "SUFFIX": "v2", "ITERATIONS": "2"}, "models without a suffix"),
        (["bert"], {"MODELS": "date", "ITERATIONS": "2"}, "models without a suffix"),
        (["license"], {"TRAIN_DIR": ""}, "always uses word embeddings"),
    ],
)
def test_what_tensorflow_cannot_do_is_refused(submit, args, settings, message):
    result = submit(*args, **settings)

    assert result.returncode == 2
    assert message in result.stderr


def test_every_iteration_is_evaluated_from_its_copy(submit, tmp_path, framework):
    (tmp_path / "header.test").touch()

    result = submit(
        "grobid", TASKS="header:BidLSTM_CRF_FEATURES", TEST_DIR=str(tmp_path), OUTPUT_DIR="/out", ITERATIONS="2"
    )

    test_file = tmp_path / "header.test"
    if framework == "pytorch":
        evaluation = "header eval --architecture BidLSTM_CRF_FEATURES --input {} --input-model /out/iter{}"
        expected = [evaluation.format(test_file, i) for i in range(2)]
    else:
        expected = [f"/out/iter{i} header-BidLSTM_CRF_FEATURES {test_file}" for i in range(2)]
    lines = [line for line in result.stdout.splitlines() if re.match(r" *0\.[01] ", line)]
    assert len(lines) == 4
    assert [line.endswith(end) for line, end in zip(lines[1::2], expected)] == [True, True], lines
