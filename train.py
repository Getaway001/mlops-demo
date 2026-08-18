
"""
Script d'entraînement pour apprendre le MLOps avec MLflow sur Kubernetes.

Deux modes, contrôlés par la variable d'environnement TUNING_MODE :

- TUNING_MODE=false (défaut) : un seul entraînement avec les hyperparamètres
  fournis (N_ESTIMATORS, MAX_DEPTH). C'est le mode utilisé jusqu'ici.

- TUNING_MODE=true : grid search. Le script boucle sur une grille de valeurs
  d'hyperparamètres, entraîne un modèle par combinaison, et logue chaque
  combinaison comme un run MLflow "enfant", regroupé sous un run "parent"
  qui représente la recherche complète. Le parent logue en plus les
  meilleurs hyperparamètres trouvés, pour un accès rapide sans avoir à
  comparer manuellement tous les runs.

Le tout tourne dans un pod Kubernetes du namespace `mlops`, et communique
avec le service MLflow déployé dans le même namespace.
"""

import os
import itertools
import mlflow
import mlflow.sklearn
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
TUNING_MODE = os.environ.get("TUNING_MODE", "false").lower() == "true"
# Grille par défaut : 3 x 3 = 9 combinaisons. Modifiable via variables d'env
# (listes séparées par des virgules), pratique pour ajuster sans rebuild.
N_ESTIMATORS_GRID = [int(v) for v in os.environ.get("N_ESTIMATORS_GRID", "50,100,200").split(",")]
MAX_DEPTH_GRID = [int(v) for v in os.environ.get("MAX_DEPTH_GRID", "3,5,10").split(",")]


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


def main():
    if TUNING_MODE:
        run_grid_search()
    else:
        run_single()


if __name__ == "__main__":
    main()
