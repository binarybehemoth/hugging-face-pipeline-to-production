import optuna
from transformers import PrinterCallback, Trainer

from common import args, new_model, parts
from lantern import show

optuna.logging.set_verbosity(optuna.logging.WARNING)


def space(trial):
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-5, 2e-4, log=True),
        "per_device_train_batch_size": trial.suggest_categorical(
            "per_device_train_batch_size", [8, 16, 32]),
        "weight_decay": trial.suggest_float(
            "weight_decay", 0.0, 0.1)}


trainer = Trainer(model_init=new_model,   # new model each trial
                  args=args("search", eval_strategy="epoch"),
                  **parts)
trainer.remove_callback(PrinterCallback)
storage = optuna.storages.InMemoryStorage()
best = trainer.hyperparameter_search(
    hp_space=space, n_trials=6, direction="maximize",
    backend="optuna", storage=storage, study_name="router",
    compute_objective=lambda metrics: metrics["eval_macro_f1"],
    sampler=optuna.samplers.TPESampler(seed=0))
study = optuna.load_study(study_name="router", storage=storage)
show.table([[t.number, f"{t.params['learning_rate']:.1e}",
             t.params["per_device_train_batch_size"],
             f"{t.params['weight_decay']:.3f}", f"{t.value:.3f}"]
            for t in study.trials],
           headers=["trial", "lr", "batch", "decay",
                    f"macro-F1 (best: {best.run_id})"])
