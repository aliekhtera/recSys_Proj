# RecSys Version Compatibility Contract

## Purpose

This document defines the minimum requirements for independent model scripts to work with the RecSys Kaggle Runner V2. It preserves compatibility with earlier versions and supports both notebook-native and subprocess execution without restricting model design.

## 1. File Location and Independence

Each model version is a Python script at:

```text
versions/version_XXX.py
```

`XXX` is a zero-padded version number, such as `003`.

The runner downloads the selected script from the private GitHub repository and executes it as a standalone program. It must not depend on other version scripts or previously generated artifacts unless an external dependency has been explicitly configured and made available.

Standard Python libraries and additional dependencies available in the execution environment may be used. No specific model architecture, framework, or algorithm is required.

## 2. Required Command-Line Interface

Every version must accept the following arguments:

| Argument | Meaning |
| --- | --- |
| `--data` | Directory containing competition input files |
| `--output` | Directory for this run's generated outputs |
| `--mode` | `validate`, `submit`, or `both` |
| `--seed` | Reproducibility seed |

Versions may define any additional arguments. The runner forwards them through `extra_args`.

The script must be executable as a Python program, including when launched using `runpy.run_path(..., run_name="__main__")` inside a notebook kernel. Do not require notebook-only APIs for core model execution.

## 3. Competition Inputs

The directory provided by `--data` contains:

```text
data_train.csv
data_target_users_test.csv
alg_sample_submission.csv
```

Read input paths from `--data`, not from a fixed working directory. Retain the original user and item identifiers when preparing submissions.

## 4. Execution Modes

The model's `--mode` argument determines its task:

- `validate`: run model evaluation; submission output is not required.
- `submit`: produce a competition submission.
- `both`: evaluate and produce a submission.

The method used for splitting data, selecting models, tuning hyperparameters, or evaluating performance is the version's own choice. Document the evaluation protocol in metrics or logs so results can be interpreted and compared appropriately.

The runner's separate `execution` option selects how the script runs:

- `execution="notebook"`: executes in the active notebook kernel; supports native display and interactive progress output when the environment and script allow it.
- `execution="subprocess"`: executes in a separate Python process; live progress frames may be filtered, while regular logs and saved plots remain available.

**A version must remain functional in both execution environments.** Native widgets and real-time plots are optional enhancements, not mandatory dependencies.

## 5. Submission Contract

For `submit` and `both`, write:

```text
<output>/submission_vXXX.csv
```

Required format:

```csv
UserID,item_list
```

The submission must:

- Contain every target user exactly once and in the order of the sample submission.
- Include exactly 20 space-separated, distinct item IDs per user.
- Use valid original item identifiers from the competition data.
- Exclude items already observed for that user in the supplied training data.

The runner validates these requirements after execution.

## 6. Outputs, Metrics, and Visualizations

Save run-specific artifacts in the directory provided by `--output`. The runner creates a separate output directory for each invocation.

A metrics file is optional; the recommended name is:

```text
<output>/vXXX_metrics.json
```

Its schema is not fixed. When available, a `validation.trace` array with `cycle`, `NDCG@20`, and/or `Recall@20` fields enables the runner to generate a validation learning curve automatically. Other metrics and fields are unrestricted.

The runner also displays PNG files saved directly in `--output`. A version may optionally use Matplotlib, IPython display, or `tqdm.auto` for native notebook output. Such display features should not be required for successful training, evaluation, or submission generation.

## 7. Logs and Progress

Use readable, concise, English-language logs. Report meaningful milestones such as training stages, evaluation results, checkpoint/resume events when applicable, and failures.

Avoid emitting excessive progress output in subprocess mode. Progress-bar implementation and logging frequency are otherwise up to each version.

## 8. Checkpoints and Resume

Checkpointing is optional and implementation-specific. If used, keep its storage configurable, preserve compatibility between resumed runs, and avoid overwriting unrelated experiments.

The runner does not impose a checkpoint format or require checkpoint-related CLI arguments.

## 9. Language

All project source code, variable names, comments, docstrings, console messages, filenames, and Markdown documentation must be written in English.

## 10. Example Runner Calls

```python
result = run_version(
    version=3,
    mode="both",
    seed=20261220,
    execution="notebook",
)
```

```python
result = run_version(
    version=3,
    mode="both",
    seed=20261220,
    execution="subprocess",
    extra_args=[],
)
```

## Design Freedom

Beyond this interface and the competition's submission rules, there are no additional constraints on recommendation methods, model families, training approaches, feature engineering, hyperparameters, ensembling, evaluation experiments, or available compute resources.
