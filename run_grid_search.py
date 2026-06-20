import mlflow
from grid_search import run_grid_search


mlflow.set_tracking_uri(r"\\tsclient\C\Program Files\Project\hltext_model2\.mlruns")
mlflow.set_experiment("GridSearchOptimization")

param_grid = {
    "model_dropout_rate": [0.3, 0.5],
    "model_hidden_size": [512, 256, 768],
    "model_freeze_base_model": [True, False],
    "model_pooling_type": ["mean", "cls"],
    "train_lr": [0.0001, 0.001, 0.01],
    "train_batch_size": [2, 4, 6, 8],
    "validate_threshold": [0.1, 0.2, 0.3, 0.4, 0.5],
}

print("Начинаю Grid Search...")
print(f"Параметры для перебора: {param_grid}")

study = run_grid_search(
    param_grid=param_grid,
    study_name="model_grid_search",
    direction="minimize",
    n_epochs=5,
    n_jobs=1,
)

print("\\nGrid Search завершен!")
print(f"Лучшая метрика (F1 Score): {study.best_value:.4f}")
print(f"Лучшие параметры: {study.best_params}")

# Показываем топ-5 лучших трейлов
print("\\nТоп-5 лучших трейлов:")
sorted_trials = sorted(study.trials, key=lambda t: t.value, reverse=True)
for i, trial in enumerate(sorted_trials[:5]):
    print(f"{i + 1}. Значение: {trial.value:.4f}, Параметры: {trial.params}")
