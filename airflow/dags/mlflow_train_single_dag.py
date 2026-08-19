"""
DAG minimal pour apprendre Airflow, connecté au projet MLflow existant.

Ce DAG contient une seule tâche : relancer l'entraînement `train.py` en mode
simple (un seul run, hyperparamètres fixes), exactement ce que faisait
`kubectl apply -f k8s/job.yaml` manuellement jusqu'ici.

Contrairement au Job Kubernetes statique, ici c'est Airflow (via le
KubernetesExecutor / KubernetesPodOperator) qui crée le pod à la demande,
au moment où le DAG est déclenché (manuellement ou selon un planning).

Pas de planning automatique pour l'instant (schedule=None) : le DAG se
déclenche uniquement à la main, depuis l'UI Airflow, le temps de valider
que le mécanisme fonctionne de bout en bout.
"""

from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator

with DAG(
    dag_id="mlflow_train_single",
    description="Relance train.py en mode simple (un seul run MLflow)",
    schedule=None,  # déclenchement manuel uniquement, pour ce premier DAG
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["mlops", "mlflow", "training"],
) as dag:

    train_task = KubernetesPodOperator(
        task_id="train_single_run",
        name="airflow-train-single",
        namespace="mlops",
        image="mlflow-demo:latest",
        image_pull_policy="Never",  # image locale chargée via `minikube image load`
        cmds=["python", "train.py"],
        env_vars={
            "MLFLOW_TRACKING_URI": "http://mlflow.mlops.svc.cluster.local",
            "N_ESTIMATORS": "100",
            "MAX_DEPTH": "5",
        },
        # get_logs=True : les logs du pod remontent directement dans l'UI Airflow,
        # pas besoin d'aller les chercher avec `kubectl logs` séparément.
        get_logs=True,
        # is_delete_operator_pod=True : le pod est nettoyé automatiquement après
        # exécution (réussie ou non), pour ne pas accumuler des pods terminés.
        is_delete_operator_pod=True,
    )