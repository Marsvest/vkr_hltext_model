import optuna
from optuna.samplers import GridSampler
from optuna.trial import Trial
from typing import Any, Dict, List, Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def run_grid_search(
    param_grid: Dict[str, List[Any]],
    study_name: str = "grid_search_study",
    direction: str = "minimize",
    storage_url: Optional[str] = None,
    n_jobs: int = 1,
    n_epochs: int = 30,
) -> optuna.study.Study:

    def objective(trial: Trial) -> float:
        trial_values = {
            k: trial.suggest_categorical(name=k, choices=v)
            for k, v in param_grid.items()
        }
        from train import LearnInfrenece

        try:
            learn_inf = LearnInfrenece()

            best_val_loss: float = learn_inf.train(
                model_hidden_size=trial_values["model_hidden_size"],
                model_dropout_rate=trial_values["model_dropout_rate"],
                model_freeze_base_model=trial_values["model_freeze_base_model"],
                model_pooling_type=trial_values["model_pooling_type"],
                train_batch_size=trial_values["train_batch_size"],
                train_lr=trial_values["train_lr"],
                validate_threshold=trial_values["validate_threshold"],
                train_epochs=n_epochs,
            )

            return best_val_loss

        except Exception:
            import traceback

            traceback.print_exc()
            return 0.0

    sampler = GridSampler(search_space=param_grid, seed=42)

    if storage_url:
        study: optuna.Study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            sampler=sampler,
            storage=storage_url,
            load_if_exists=True,
        )
    else:
        study: optuna.Study = optuna.create_study(
            study_name=study_name, direction=direction, sampler=sampler
        )

    study.optimize(objective, n_trials=None, n_jobs=n_jobs, show_progress_bar=True)

    return study
