"""
Script d'entraînement pour apprendre le MLOps avec MLflow sur Kubernetes.

Trois modes, contrôlés par la variable d'environnement TUNING_MODE :

- TUNING_MODE=single (défaut) : un seul entraînement avec les hyperparamètres
  fournis (N_ESTIMATORS, MAX_DEPTH).

- TUNING_MODE=grid : grid search exhaustif. Le script boucle sur toutes les
  combinaisons d'une grille de valeurs, entraîne un modèle par combinaison,
  et logue chaque combinaison comme un run MLflow "enfant", regroupé sous
  un run "parent" qui représente la recherche complète.

- TUNING_MODE=optuna : recherche bayésienne avec Optuna. Contrairement à la
  grille exhaustive, Optuna choisit intelligemment les prochaines valeurs à
  tester en fonction des essais précédents, ce qui converge généralement
  plus vite vers de bons hyperparamètres avec moins d'essais. Chaque essai
  (trial) est aussi loggé comme un run MLflow "enfant" imbriqué sous un
  run "parent" représentant l'étude complète.

Pour compatibilité avec l'ancien comportement, TUNING_MODE=true est encore
accepté comme alias de "grid".

Le tout tourne dans un pod Kubernetes du namespace `mlops`, et communique
avec le service MLflow déployé dans le même namespace.
"""

import os
import itertools
import mlflow
import mlflow.sklearn
import optuna
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# --- Configuration MLflow ---
# Grâce au DNS interne de Kubernetes, un pod du namespace "mlops" peut
# joindre le service "mlflow" simplement via son nom (pas besoin du FQDN complet).
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow.mlops.svc.cluster.local")
EXPERIMENT_NAME = "iris-classification"
RANDOM_STATE = 42

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# --- Mode simple (un seul run) ---
N_ESTIMATORS = int(os.environ.get("N_ESTIMATORS", 100))
MAX_DEPTH = int(os.environ.get("MAX_DEPTH", 5))

# --- Mode grid search ---
# Grille par défaut : 3 x 3 = 9 combinaisons. Modifiable via variables d'env
# (listes séparées par des virgules), pratique pour ajuster sans rebuild.
N_ESTIMATORS_GRID = [int(v) for v in os.environ.get("N_ESTIMATORS_GRID", "50,100,200").split(",")]
MAX_DEPTH_GRID = [int(v) for v in os.environ.get("MAX_DEPTH_GRID", "3,5,10").split(",")]

# --- Mode Optuna ---
OPTUNA_N_TRIALS = int(os.environ.get("OPTUNA_N_TRIALS", 20))
OPTUNA_N_ESTIMATORS_MIN = int(os.environ.get("OPTUNA_N_ESTIMATORS_MIN", 10))
OPTUNA_N_ESTIMATORS_MAX = int(os.environ.get("OPTUNA_N_ESTIMATORS_MAX", 300))
OPTUNA_MAX_DEPTH_MIN = int(os.environ.get("OPTUNA_MAX_DEPTH_MIN", 2))
OPTUNA_MAX_DEPTH_MAX = int(os.environ.get("OPTUNA_MAX_DEPTH_MAX", 20))

# --- Sélection du mode ---
_raw_mode = os.environ.get("TUNING_MODE", "single").lower()
TUNING_MODE = "grid" if _raw_mode == "true" else _raw_mode  # rétro-compatibilité


def load_data():
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def train_and_log(n_estimators, max_depth, X_train, X_test, y_train, y_test, log_model=True):
    """Entraîne un modèle avec les hyperparamètres donnés et logue tout dans le run actif."""
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("random_state", RANDOM_STATE)
    mlflow.log_param("model_type", "RandomForestClassifier")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)

    if log_model:
        mlflow.sklearn.log_model(model, "model")

    return accuracy, f1


def run_single():
    """Mode simple : un seul run avec les hyperparamètres fournis."""
    print(f"Connexion à MLflow sur {MLFLOW_TRACKING_URI}")
    print(f"Expérience : {EXPERIMENT_NAME}")

    X_train, X_test, y_train, y_test = load_data()

    with mlflow.start_run():
        print(f"Run ID : {mlflow.active_run().info.run_id}")
        accuracy, f1 = train_and_log(
            N_ESTIMATORS, MAX_DEPTH, X_train, X_test, y_train, y_test
        )
        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("Run terminé et loggé dans MLflow avec succès.")


def run_grid_search():
    """Mode grid search : boucle sur toutes les combinaisons, runs imbriqués."""
    print(f"Connexion à MLflow sur {MLFLOW_TRACKING_URI}")
    print(f"Expérience : {EXPERIMENT_NAME}")
    print(f"Grille n_estimators : {N_ESTIMATORS_GRID}")
    print(f"Grille max_depth    : {MAX_DEPTH_GRID}")

    X_train, X_test, y_train, y_test = load_data()
    combinations = list(itertools.product(N_ESTIMATORS_GRID, MAX_DEPTH_GRID))
    print(f"{len(combinations)} combinaisons à tester\n")

    best_accuracy = -1.0
    best_params = None

    # Le run parent regroupe toute la recherche dans l'UI MLflow.
    with mlflow.start_run(run_name="grid_search"):
        mlflow.set_tag("run_type", "grid_search_parent")
        mlflow.log_param("n_combinations", len(combinations))

        for n_est, depth in combinations:
            # nested=True : ce run apparaît comme "enfant" du run parent dans l'UI.
            with mlflow.start_run(nested=True, run_name=f"n{n_est}_d{depth}"):
                accuracy, f1 = train_and_log(
                    n_est, depth, X_train, X_test, y_train, y_test, log_model=False
                )
                print(f"n_estimators={n_est:>3} | max_depth={depth:>2} "
                      f"| accuracy={accuracy:.4f} | f1={f1:.4f}")

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_params = {"n_estimators": n_est, "max_depth": depth}

        # On ré-entraîne le meilleur modèle pour le logger en artefact sur le run parent,
        # afin de pouvoir directement l'enregistrer dans le Model Registry ensuite.
        print(f"\nMeilleure combinaison : {best_params} (accuracy={best_accuracy:.4f})")
        mlflow.log_param("best_n_estimators", best_params["n_estimators"])
        mlflow.log_param("best_max_depth", best_params["max_depth"])
        mlflow.log_metric("best_accuracy", best_accuracy)

        best_model = RandomForestClassifier(
            random_state=RANDOM_STATE, **best_params
        )
        best_model.fit(X_train, y_train)
        mlflow.sklearn.log_model(best_model, "model")

        print("Grid search terminé et loggé dans MLflow avec succès.")


def run_optuna_search():
    """Mode Optuna : recherche bayésienne, runs imbriqués sous un run parent."""
    print(f"Connexion à MLflow sur {MLFLOW_TRACKING_URI}")
    print(f"Expérience : {EXPERIMENT_NAME}")
    print(f"Nombre d'essais Optuna : {OPTUNA_N_TRIALS}")
    print(f"Plage n_estimators : [{OPTUNA_N_ESTIMATORS_MIN}, {OPTUNA_N_ESTIMATORS_MAX}]")
    print(f"Plage max_depth    : [{OPTUNA_MAX_DEPTH_MIN}, {OPTUNA_MAX_DEPTH_MAX}]\n")

    X_train, X_test, y_train, y_test = load_data()

    def objective(trial):
        # Optuna choisit les valeurs à tester lui-même, en s'appuyant sur les
        # résultats des essais précédents (contrairement à la grille fixe).
        n_estimators = trial.suggest_int(
            "n_estimators", OPTUNA_N_ESTIMATORS_MIN, OPTUNA_N_ESTIMATORS_MAX
        )
        max_depth = trial.suggest_int(
            "max_depth", OPTUNA_MAX_DEPTH_MIN, OPTUNA_MAX_DEPTH_MAX
        )

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            accuracy, f1 = train_and_log(
                n_estimators, max_depth, X_train, X_test, y_train, y_test, log_model=False
            )
            mlflow.set_tag("optuna_trial_number", trial.number)

        print(f"Trial {trial.number:>3} | n_estimators={n_estimators:>3} "
              f"| max_depth={max_depth:>2} | accuracy={accuracy:.4f}")

        return accuracy

    with mlflow.start_run(run_name="optuna_search"):
        mlflow.set_tag("run_type", "optuna_search_parent")
        mlflow.log_param("n_trials", OPTUNA_N_TRIALS)
        mlflow.log_param("n_estimators_min", OPTUNA_N_ESTIMATORS_MIN)
        mlflow.log_param("n_estimators_max", OPTUNA_N_ESTIMATORS_MAX)
        mlflow.log_param("max_depth_min", OPTUNA_MAX_DEPTH_MIN)
        mlflow.log_param("max_depth_max", OPTUNA_MAX_DEPTH_MAX)

        # On veut maximiser l'accuracy.
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=OPTUNA_N_TRIALS)

        best_params = study.best_params
        best_accuracy = study.best_value

        print(f"\nMeilleurs hyperparamètres trouvés : {best_params} "
              f"(accuracy={best_accuracy:.4f})")
        print(f"Trouvés en {OPTUNA_N_TRIALS} essais (trial n°{study.best_trial.number})")

        mlflow.log_param("best_n_estimators", best_params["n_estimators"])
        mlflow.log_param("best_max_depth", best_params["max_depth"])
        mlflow.log_metric("best_accuracy", best_accuracy)
        mlflow.log_metric("best_trial_number", study.best_trial.number)

        # Ré-entraînement du meilleur modèle pour le logger en artefact sur le parent.
        best_model = RandomForestClassifier(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            random_state=RANDOM_STATE,
        )
        best_model.fit(X_train, y_train)
        mlflow.sklearn.log_model(best_model, "model")

        print("Recherche Optuna terminée et loguée dans MLflow avec succès.")


def main():
    if TUNING_MODE == "grid":
        run_grid_search()
    elif TUNING_MODE == "optuna":
        run_optuna_search()
    else:
        run_single()


if __name__ == "__main__":
    main()
