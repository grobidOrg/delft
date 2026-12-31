# Training on a cluster (SLURM)

`scripts/train_distributed_array.sh` is run on the login node of a SLURM cluster. It submits a
set of trainings as one job array: one task per experiment, one GPU per task, a limited number of
tasks at once.

```sh
./scripts/train_distributed_array.sh {train|train-eval|nfold|bert|bert-eval|license} [EMBEDDING]
./scripts/train_distributed_array.sh grobid [EMBEDDING]
./scripts/train_distributed_array.sh sweep MODEL [--flag value[,value...] ...]
```

It is the same script as on the `dev` branch, where DeLFT runs on PyTorch, apart from its line
`FRAMEWORK=`: the same command submits the same trainings from either checkout, except for the
[differences below](#differences-with-the-pytorch-version). **The training files of the two
branches can differ**: to compare the two, give both the same directory with `TRAIN_DIR`.

Every setting is an environment variable given in front of the command; the top of the script lists
them all. Start with `DRY_RUN=true`, which prints the settings, the training files and the command
of every task, and submits nothing.

The tasks run `.venv/bin/python` of the checkout the script is in (see
[Install DeLFT](Install-DeLFT.md)), so submit from a checkout of `master` to train with TensorFlow.

## Retraining the models of GROBID

```sh
# every model, or a selection of models and architectures
./scripts/train_distributed_array.sh grobid
TASKS="header citation:BidLSTM_CRF_FEATURES" ./scripts/train_distributed_array.sh grobid
```

The `grobid` profile trains the models that GROBID ships, each with its own architecture, batch
size and maximum sequence length, from the table `GROBID_TASKS` at the top of the script. A task
trains its model 3 times in a row with `glove-840B`: once from scratch, then twice with
`--incremental`, each time from the model of the previous training.

| Variable | Default | |
|---|---|---|
| `TASKS` | the whole table | tasks to run, as `<model>` for all its architectures or `<model>:<architecture>` |
| `BATCH_SIZE`, `MAX_SEQUENCE_LENGTH` | from the table | the ones of **every** selected task |
| `ITERATIONS` | `3` | trainings per task, the first one included |
| `OUTPUT_DIR` | `data/models/grobid-retrain-<timestamp>` | where the models are saved |
| `INPUT` | | the file to train on, whatever its name, when `TASKS` selects a single model |
| `TRAIN_DIR` | the latest `data/sequenceLabelling/grobid/<model>/<model>-YYMMDD.train` | directory of `<model>.train` files |
| `TEST_DIR` | | directory of `<model>.test` files, to evaluate every iteration |
| `EXTRA_ARGS` | | more options of `grobidTagger`, split on spaces: `"--max-epoch 80 --patience 10"` |
| `WANDB` | `false` | `true` to log the trainings to Weights & Biases |

- A model name is matched exactly: `header` does not select `header-article-light`. An
  architecture alone selects nothing: write `<model>:<architecture>` for each model.
- The tasks keep the order of the table. For another model or architecture, add a row.
- `master` has no training file for `patent-citation`, `header-article-light` and
  `header-article-light-ref`: their tasks fail unless you add one or give a `TRAIN_DIR`. The script
  says so, and stops when they are named in `TASKS`.

The model of iteration N is in `OUTPUT_DIR/iter<N>/<model>-<architecture>`, the name it has in
GROBID; the one directly in `OUTPUT_DIR` is the working copy.

```sh
cp -r data/models/grobid-retrain-headers/iter2/header-BidLSTM_CRF_FEATURES \
    /path/to/grobid/grobid-home/models/
```

To resume a run whose tasks failed or ran out of time, submit it again with the same settings and
its `OUTPUT_DIR`: every task goes on after the last iteration it finished. `ARRAY_SPEC` limits the
submission to some tasks, by the indexes `DRY_RUN=true` prints for the same `TASKS`:

```sh
ARRAY_SPEC=3,5 TASKS="header header-article-light header-article-light-ref" \
    OUTPUT_DIR=data/models/grobid-retrain-headers ./scripts/train_distributed_array.sh grobid
```

Use a new `OUTPUT_DIR` to train on other data or with other settings, as finished iterations are
not run again.

```sh
# one model on a file of any name, saved apart
INPUT=/path/to/reference-segmenter-new.train TASKS=reference-segmenter \
    OUTPUT_DIR=data/models/reference-segmenter-new ./scripts/train_distributed_array.sh grobid
```

## The other profiles

| Profile | Trains |
|---|---|
| `train` | the GROBID models with the four `BidLSTM_CRF` and `BidLSTM_ChainCRF` architectures, with and without features |
| `train-eval` | the same and `fulltext`, evaluated on a part of the data |
| `nfold` | the same as `train-eval`, with `FOLD_COUNT` folds (default: 10) |
| `bert`, `bert-eval` | the GROBID models with `BERT_CRF` and several transformers |
| `license` | the license classifier |
| `sweep` | one model, with every combination of the options given several values |

`MODELS`, `ARCHITECTURES` and `TRANSFORMERS` replace the lists of a profile. The word embeddings are
`none` unless one is named after the profile. `INCREMENTAL=true` continues the models already saved,
and `ITERATIONS=N` chains trainings in the `train` profile as in `grobid`. These profiles save in
`data/models/sequenceLabelling`: the script warns when that replaces a model committed in git.

```sh
MODELS="header citation" ./scripts/train_distributed_array.sh train glove-840B
ARCHITECTURES=gru ./scripts/train_distributed_array.sh license glove-840B
./scripts/train_distributed_array.sh sweep header --embedding glove-840B \
    --architecture BidLSTM_CRF_FEATURES,BidLSTM_ChainCRF_FEATURES --learning-rate 0.001,0.002
```

They replace the former scripts:

| Former script | Now |
|---|---|
| `grobid_retraining.sh` | `grobid`, with `ITERATIONS=3` for `INCREMENTAL_ITERATIONS=2` |
| `train_distributed_all_models.sh` | `train` |
| `train_distributed_all_models_incremental.sh` | `INCREMENTAL=true`, `train` |
| `train_distributed_citation.sh` | `MODELS=citation`, `train` |
| `train_eval_distributed_all_models.sh` | `train-eval` |
| `train_distributed_license_classifier.sh` | `license glove-840B` |

## Differences with the PyTorch version

- **Suffixes.** The TensorFlow models have no suffix in their name. With `SUFFIX`, in a sweep and with
  the `bert` profiles, a model is saved as
  `data/models/sequenceLabelling/<suffix>/<model>-<architecture>`, and `ITERATIONS` above 1 is
  refused. The `grobid` profile takes no `SUFFIX`: use another `OUTPUT_DIR`.
- **Options.** `grobidTagger` has no `--seed`, `--lr-schedule` nor `--clip-gradients`, and
  `licenseClassifier` has no training options at all. The script stops when it is given an option the
  application does not have.
- **`license`** must be given an embedding: without one the classifier would take `glove-840B`.
- **`bert`** leaves out ModernBERT, which has no TensorFlow version.
- **Time limit**: 3 days for every profile, rather than 1 for those other than `grobid`.

## Following a run

```sh
squeue -j <array id>                                       # tasks waiting and running
sacct -j <array id> --format=JobID,State,Elapsed           # how they ended
scancel <array id>_3                                       # stop task 3
grep '>>>' ~/slurm_logs/<run>/<array id>_0.log             # commands of task 0
```

- The validation F1 of the logs is measured on a tenth of the training file, and also decides when a
  training stops: to compare models, use `TEST_DIR`, or better an evaluation end to end in GROBID.
- The saved weights are those of the last epoch, `patience` epochs (5 by default) after the best one:
  early stopping does not restore the best weights.

## Adapting to your own cluster

The defaults are those of the cluster the script was written for.

| Variable | Default | |
|---|---|---|
| `CONTAINER_IMAGE` | an enroot image with TensorFlow 2.17 | empty to run without a container |
| `CONTAINER_WORKDIR` | the checkout of the script | working directory of the tasks |
| `CONTAINER_MOUNTS` | `/netscratch:/netscratch,$HOME:$HOME` | host paths mounted into the container |
| `PARTITIONS` | `V100-32GB,RTX3090,RTXA6000` | comma-separated partitions |
| `MAX_PARALLEL_JOBS` | `14` for `grobid`, else `4` | tasks running at once |
| `CPUS_PER_TASK`, `MEMORY`, `TIME_LIMIT` | `6`, `100G`, `3-00:00` | resources of a task |
| `SBATCH_EXTRA` | | any other `sbatch` option, as one string |
| `LOG_DIR` | `~/slurm_logs/<run>_array_<timestamp>` | where the logs go |
| `PYTHON_BIN` | `.venv/bin/python` | interpreter, relative to the checkout |
