"""
Petit script d'entraînement pour apprendre le MLOps avec MLflow sur Kubernetes.

Ce script :
1. Charge le dataset Iris (classique, rapide, pas besoin de données externes)
2. Entraîne un modèle de classification (RandomForest)
3. Logue les hyperparamètres, métriques et le modèle dans MLflow
4. Le tout tourne dans un pod Kubernetes du namespace `mlops`,
   et communique avec le service MLflow déployé dans le même namespace.
"""

import os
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

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# --- Hyperparamètres (modifiables facilement pour tester différentes runs) ---
N_ESTIMATORS = int(os.environ.get("N_ESTIMATORS", 100))
MAX_DEPTH = int(os.environ.get("MAX_DEPTH", 5))
RANDOM_STATE = 42

def main():
    print(f"Connexion à MLflow sur {MLFLOW_TRACKING_URI}")
    print(f"Expérience : {EXPERIMENT_NAME}")

    # Chargement des données
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    with mlflow.start_run():
        print(f"Run ID : {mlflow.active_run().info.run_id}")

        # Log des hyperparamètres
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth", MAX_DEPTH)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("model_type", "RandomForestClassifier")

        # Entraînement
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y_train)

        # Évaluation
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1-score : {f1:.4f}")

        # Log des métriques
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        # Log du modèle entraîné (artefact MLflow, réutilisable ensuite)
        mlflow.sklearn.log_model(model, "model")

        print("Run terminé et loggé dans MLflow avec succès.")

if __name__ == "__main__":
    main()
