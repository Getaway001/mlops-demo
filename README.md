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

## Recherche d'hyperparamètres (`TUNING_MODE`)

Le script `train.py` supporte trois modes, contrôlés par la variable
d'environnement `TUNING_MODE` :

| Mode | Valeur | Description |
|---|---|---|
| Simple | `single` (défaut) | Un seul run avec `N_ESTIMATORS` / `MAX_DEPTH` fixes |
| Grid search | `grid` | Teste exhaustivement toutes les combinaisons d'une grille |
| Optuna | `optuna` | Recherche bayésienne, converge plus vite qu'une grille |

### Grid search

```powershell
kubectl apply -f k8s/grid-search-job.yaml
kubectl logs -n mlops -l run-type=grid-search -f
```

### Optuna

```powershell
kubectl apply -f k8s/optuna-job.yaml
kubectl logs -n mlops -l run-type=optuna-search -f
```

Contrairement au grid search qui teste toutes les combinaisons à l'aveugle,
Optuna oriente intelligemment ses essais suivants en fonction des résultats
précédents (recherche bayésienne, sampler TPE). Avec `OPTUNA_N_TRIALS=20`
(20 essais), il trouve généralement un résultat aussi bon ou meilleur que le
grid search à 9 combinaisons, et cette différence se creuse encore plus si tu
élargis les plages de recherche (`OPTUNA_N_ESTIMATORS_MIN/MAX`,
`OPTUNA_MAX_DEPTH_MIN/MAX` dans `k8s/optuna-job.yaml`) — une grille exhaustive
deviendrait vite trop coûteuse, alors qu'Optuna s'adapte avec le même budget
d'essais.

Dans l'UI MLflow, tu retrouveras un run parent `optuna_search` avec un essai
enfant par trial (`trial_0`, `trial_1`, ...), exactement comme pour le grid
search — tu peux comparer les deux approches sur les mêmes graphiques.

## Pour aller plus loin (prochaines étapes MLOps)

- Automatiser le déclenchement du job (CronJob, Kubeflow Pipelines)
- Enregistrer le meilleur modèle dans le "Model Registry" de MLflow
- Déployer le modèle loggé comme un service d'inférence (ex: `mlflow models serve`,
  ou un déploiement Kubernetes dédié qui charge le modèle depuis MLflow)
- Ajouter un pipeline CI/CD qui rebuild l'image et relance le job automatiquement
