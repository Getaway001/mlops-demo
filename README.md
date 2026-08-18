# MLflow MLOps Demo — Entraînement sur Kubernetes (minikube)

Petit projet pour apprendre le MLOps : un job Kubernetes qui entraîne un modèle
scikit-learn (dataset Iris) et logue tout (params, métriques, modèle) dans MLflow,
déployé dans le même namespace `mlops`.

## Prérequis

- minikube démarré avec le driver `docker`
- MLflow déjà déployé dans le namespace `mlops` (via Helm, comme fait précédemment)
- Docker installé sur ta machine Windows

## Étapes de déploiement

### 1. Construire l'image DANS le docker de minikube

Comme minikube utilise le driver Docker, il a son propre daemon Docker séparé de
celui de Windows. Il faut pointer ton terminal PowerShell vers ce daemon avant de
build, sinon Kubernetes ne trouvera pas l'image.

```powershell
& minikube -p minikube docker-env | Invoke-Expression
```

⚠️ Cette commande ne s'applique qu'à la session PowerShell courante. Si tu ouvres
un nouveau terminal, il faut la relancer.

### 2. Construire l'image

Depuis le dossier du projet (`mlflow-mlops-demo/`) :

```powershell
docker build -t mlflow-demo:latest .
```

Vérifie que l'image existe bien dans le docker de minikube :

```powershell
docker images | Select-String mlflow-demo
```

### 3. Lancer le job Kubernetes

```powershell
kubectl apply -f k8s/job.yaml
```

### 4. Suivre l'exécution

```powershell
kubectl get pods -n mlops -l app=mlflow-demo
kubectl logs -n mlops -l app=mlflow-demo -f
```

Tu devrais voir les logs d'entraînement (accuracy, f1-score, etc.) et
la confirmation que le run a été loggé dans MLflow.

### 5. Visualiser le résultat dans l'UI MLflow

```powershell
kubectl port-forward svc/mlflow -n mlops 5000:80
```

Puis ouvre `http://localhost:5000` — tu devrais voir l'expérience
`iris-classification` avec un run contenant tes métriques et le modèle loggé.

## Relancer avec d'autres hyperparamètres

Modifie les valeurs `N_ESTIMATORS` / `MAX_DEPTH` dans `k8s/job.yaml`, puis :

```powershell
kubectl delete job mlflow-training-job -n mlops
kubectl apply -f k8s/job.yaml
```

Chaque nouvelle exécution crée un nouveau run dans MLflow, ce qui te permet de
comparer plusieurs entraînements dans l'UI (onglet "Compare").

## Pour aller plus loin (prochaines étapes MLOps)

- Automatiser le déclenchement du job (CronJob, Kubeflow Pipelines)
- Enregistrer le meilleur modèle dans le "Model Registry" de MLflow
- Déployer le modèle loggé comme un service d'inférence (ex: `mlflow models serve`,
  ou un déploiement Kubernetes dédié qui charge le modèle depuis MLflow)
- Ajouter un pipeline CI/CD qui rebuild l'image et relance le job automatiquement
