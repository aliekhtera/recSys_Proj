# RecSys Version Contract V2 — Monitoring and Runner Compatibility

## Purpose

This contract standardizes observability for new RecSys versions without prescribing model architecture or restricting experimentation.

## Runner interface

The Kaggle notebook runner exposes the existing function:

```python
result = run_version(
    version=5,
    mode="both",
    seed=20261220,
    extra_args=None,
    data_dir=None,
    git_ref="main",
    execution="notebook",
    show_plots=True,
    validate_submission=True,
)
```

New versions must remain compatible with this CLI contract:

```text
--data
--output
--mode
--seed
```

The runner downloads `versions/version_NNN.py` from the configured private GitHub repository and executes it in the active notebook kernel by default. Keep the existing function signature unchanged unless the project runner is deliberately migrated.

## Live monitor integration

The runner provides this import:

```python
from recsys_live_monitor import LiveMonitor
```

Each new iterative version should create one monitor after its output directory and run metadata are known:

```python
monitor = LiveMonitor(
    output_dir=args.output,
    version="V005",
    run_id=os.environ.get("RECSYS_RUN_ID"),
    refresh_seconds=8,
    patience=5,
    min_delta=1e-4,
)
```

### Batch reporting

Report a real training loss periodically (recommended every 20–50 batches):

```python
monitor.log_batch(
    step=global_step,
    train_loss=float(loss.detach().item()),
    learning_rate=current_lr,
    batches_per_second=current_batches_per_second,
    gpu_memory_mb=current_gpu_memory_mb,
)
```

Do not call the plotting refresh for every batch. The monitor throttles chart refresh and disk writes.

### Validation reporting

After each validation pass:

```python
record = monitor.log_validation(
    step=epoch,
    ndcg_at_20=val_ndcg,
    recall_at_20=val_recall,
    candidate_recall=val_candidate_recall,
    val_loss=val_loss,
    train_loss=epoch_train_loss,
    learning_rate=current_lr,
)
```

When the returned record has `record["is_best"] == True`, the model code must save its own best model checkpoint. The monitor does not save model weights.

After each validation pass, check:

```python
if monitor.should_stop:
    break
```

At the end of training, call:

```python
monitor.finalize()
```

Use `try/finally` around the training lifecycle so final logs and plots are flushed even if training exits early.

## Metrics

Report only metrics that are genuinely available and valid:

- `train_loss`
- `val_loss`
- `val_ndcg_at_20`
- `val_recall_at_20`
- `candidate_recall`
- `learning_rate`
- `batches_per_second`
- `gpu_memory_mb`
- `train_ndcg_at_20` and `train_recall_at_20` only when measured with a comparable protocol

Do not fabricate metrics. Do not compare training and validation NDCG as a generalization gap unless the populations, candidate sets, and evaluation protocol are comparable. Set `comparable_train_val=True` only in that case.

## Models without epochs

Closed-form models such as EASE/SLIM need not invent epochs. Report meaningful stages or trials and call `log_validation` whenever a comparable validation result is available. If there is no iterative training loss, omit it.

## Overfitting and checkpointing

- Select the best checkpoint using validation NDCG@20 by default.
- Early stopping is based on validation results, never training loss alone.
- Save both best and latest model states when useful.
- Checkpoint compatibility must include version, data fingerprint, model dimensions, and relevant hyperparameters.
- Keep validation split and seed fixed when comparing versions.
- Never use final holdout labels for training, feature generation, checkpoint selection, or hyperparameter tuning.

## Ranker and retrieval integrity

- Ranker training predictions must be generated out-of-fold.
- Validation must include all eligible users, including users with no positive candidate.
- Candidate Recall must be measured before ranking against the same held-out positives as the associated validation score.
- Record candidate-generation settings and validation population in the metrics report.

## Required outputs

Each run remains isolated under its own run directory and should write:

```text
outputs/
  submission_vNNN.csv
  training_history.csv
  metrics.json
  monitor_summary.json
  plots/
    live_dashboard.png
```

The runner may additionally save version-specific metrics JSON, validation charts, logs, and a run manifest.

## Language and compatibility

All source code, comments, logs, file names, and Markdown in the repository must be English.

V001–V004 remain unchanged. V005 and later should implement this contract. A legacy version may run without live curves; the runner must not invent or imply metrics that the version did not report.
