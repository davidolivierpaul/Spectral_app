# Spectral App

Application web de visualisation et modelisation de données spectrales
(Raman, IR, UV-Vis...) construite avec Streamlit, Plotly et scikit-learn.

## Fonctionnalités

**Chargement** : CSV, Excel, JCAMP-DX (.jdx) avec validation et gestion des métadonnées
**Prétraitement** : baseline (polynomiale, ALS), normalisation (SNV, MSC, min-max),
lissage Savitzky-Golay, dérivées 1ère/2ème, sélection de région
**Visualisation interactive** (zoom, pan, hover) : spectres, heatmaps, scores/loadings PCA
**Modélisation** : PCA, régression PLS, classification SVM / Random Forest,
validation croisée et métriques (R², RMSE, Q², exactitude, F1)
**Export** : CSV et Excel multi-feuilles
**Monitoring** : logs rotatifs (console + fichier)

## Structure du projet

```
spectral-app/
|--- app.py                             # Application Streamlit
|--- config.py                          # Constantes de configuration
|--- generate_sample_data.py            # Générateur de données synthétiques
|--- requirements.txt
|--- Dockerfile
|--- docker-compose.yml
|--- .github/workflows/ci.yml
|--- src/
|       |--- data_loader.py             # SpectralDataLoader
|       |--- preprocessing.py           # SpectralPreprocessor
|       |--- visualization.py           # Graphiques Plotly
|       |--- modeling.py                # SpectralModeler
|       |--- utils.py                   # Validation, export, logging
|--- tests/                             # Tests pytest
```

## Installation locale

```bash
git clone <url-du-depot> spectral-app && cd spectral-app
python -m venv venv
source venv/bin/activate                # Windows : venv\Scripts\activate
pip install -r requirements.txt

# Générer des données d'exemple
python generate_sample_data.py --output data/sample_spectra.csv

# Lancer l'application
streamlit run app.py
```
L'application est accessible sur http://localhost:8502.

## Format des données

Un fichier CSV/Excel où :
- les colonnes dont le **nom est numérique** (ex. `600.5`, `1004.0`) sont les spectres,
- les autres colonnes sont des **métadonnées** : `sample_id`,
cibles numériques
    (régression PLS), colonnes catégorielles (classification).

| sample_id | concentration | classe | 600.00 | 600.01 | ... |
|-----------|---------------|--------|--------|--------|-----|
| S0001     | 4.2           | A      | 0.21   | 0.22   | ... |

## Tests

```bash
pytest tests/ -v
pytest tests/ --cov=src --cov-report=term-missing
```

## Déploiement

### 1. Docker (local)

```bash
docker build -t spectral-app .
docker run -p 8502:8502 spectral-app
# ou
docker compose up --build
```

### 2. Streamlit Community Cloud

1. Pousser le dépôt sur GitHub (public ou privé).
2. Sur https://share.streamlit.io, cliquer **New app**.
3. Sélectionner le dépôt, la branche `main` et le fichier principal
`app.py`.
4. Déployer : `requirements.txt` est détecté automatiquement.

### 3. Azure App Service (conteneur)

```bash
# Connexion et création des ressources
az login
az group create --name rg-spectral --location westeurope 
az acr create --resource-group rg-spectral --name <monacr> --sku Basic --admin-enabled true

# Build et push de l'image dans Azure Container Registry
az acr build --registry <monacr> --image spectral-app:latest .

# Plan et application web
az appservice plan create --name plan-spectral --resource-group rg-spectral --is-linux --sku B2
az webapp create --resource-group rg-spectral --plan plan-spectral --name <mon-app-spectral> --deployment-container-image-name <monacr>.azurecr.io/spectral-app:latest

# Port exposé par Streamlit
az webapp config appsettings set --resource-group rg-spectral --name <mon-app-spectral> --settings WEBSITES_PORT=8501
```

L'application est disponible sur `https://<mon-app-spectral>.azurewebsites.net`

### 4. Heroku (conteneur)

```bash
heroku login
heroku create mon-app-spectral
heroku stack:set container -a mon-app-spectral
```

Créer un fichier `heroku.yml` à la racine :

```yaml
build:
    docker:
        web: Dockerfile
run:
    web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```
Puis :

```bash
git push heroku main
heroku open
```

### 5. Docker + VM (Linux)

```bash
# Sur la VM (Ubuntu) : installer Docker
sudo apt update && sudo apt install -y docker.io docker-compose-plugin
sudo systemctl enable --now docker

# Récupérer le code puis lancer 
git clone <url-du-depot> && cd spectral-app
sudo docker compose up -d --build

# Vérifier
sudo docker compose ps 
curl http://localhost:8502/_stcore/health
```
Recommandations de production : placer un reverse proxy (Nginx/Traefik) avec
HTTPS (Let's Encrypt) devant le port 8502, restreindre l'accès via pare-feu/VPN
et activer l'authentification selon la politique de sécurité de l'organisation.

## CI/CD

Le workflow `.github/workflows/ci.yml` exécute à chaque push / pull request :
1. les tests pytest (Python 3.10 et 3.11) avec couverture,
2. le build de l'image Docker et un test de démarrage (health check).

## Monitoring

Les logs sont écrits dans `logs/spectral_app.log` (rotation 5 Mo * 3) et sur la
console. Le niveau est configurable via la variable d'environnement
`LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`,`ERROR`).

## Bonnes pratiques

- Les données sensibles/confidentielles ne doivent pas être déployées sur des
plateformes publiques (Streamlit Cloud, Heroku).
- Pour un usage réglementé (GXP), appliquer les procédures de validation
logicielle de votre organisation avant utilisation en production.

## Licence

À définir
