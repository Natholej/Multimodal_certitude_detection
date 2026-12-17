# Multimodal Certitude Detection

## Description du projet et des fonctionnalités

L'objectif de ce projet est de développer un système capable d'analyser la certitude d'une réponse humaine en se basant :  
- dans un premier temps sur **l'analyse textuelle** des réponses,  
- dans un second temps sur **l'analyse audio**,  
- et finalement sur **l'analyse vidéo** des expressions faciales, gestes et langage corporel de la personne filmée.  

Nous avons d'abord développé séparément des modèles spécialistes utilisant chacun de leurs côté divers extracteurs d'embeddings pour les données complèxes que nous avons utilisé : le texte, l'audio et la vidéo. Puis nous avons combiné ces modalités via des modèles de fusion.

En parallèle, pour évaluer l'efficacité de nos productions, nous avons testé plusieurs modèles considérés comme état de l'art (ImageBind et QWEN) mais aussi des approches issues d'articles essayant de répondre à des problèmatiques similaires (Detecting deception in political debates).

Par ailleurs, nous avons créé un pipeline pour la création d'un dataset, il s'agit du notebook PipelinePreprocessing.ipynb. Il permet, à partir d'un enregistrement vidéo d'entretien et du fichiers csv contenant les questions posées lors de l'entretien, de créer un dataset au même format que le notre. 

Concrètement, il fonctionne en 5 étapes :
1) Extraction et Segmentation Audio
2) Contrôle Qualité (Recommandé si la méthodologie n'est pas strictement respectée)
3) Segmentation Vidéo Synchronisée à l'Audio
4) Transcription Automatisée
5) Mise à jour du csv

Nous avons aussi automatisé l'extraction de caractéristiques multimodales, à partir du découpage obtenu après le preprocessing, via le pipeline PipelineFeatureExtraction.ipynb.

## Installation et Utilisation du dépôt

### Environnement nécessaire

Avant toutes choses nous avons utilisé différentes ressources pour mener à bien ce projet. Il faudra installer quelques outils systèmes comme ffmpeg. 

```
sudo apt update

sudo apt install -y ffmpeg 
```

Nous vous conseillons aussi d'utiliser un environnement virtuel python vierge et d'y installer toutes les librairies nécessaires en utilisant le requirements.txt. 

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Pour reproduire les tests fait dans le dossier baselines il faut installer tout ça :

```
sudo apt update
sudo apt install -y ffmpeg libsndfile1 wget git build-essential
wget https://github.com/audeering/opensmile/releases/download/v3.0.1/opensmile-3.0.1-linux-x86_64.tar.gz
tar -zxvf opensmile-3.0.1-linux-x86_64.tar.gz
curl -fsSL https://ollama.com/install.sh | sh
```

Le notebook DetectingDeceptionInPoliticalDebates.ipynb demande les chemins des fichier open smile de configurations et binaires. Il faut donc adapter les chemins des constantes dans ce fichier pour que celà fonctionne.

Le repository ImageBind installé devra être placé dans le dossier baselines pour être utilisé. Pour ce faire, voici les commandes à exécuter avant de lancer le notebook ImageBind.ipynb.

```
cd baselines
git clone https://github.com/facebookresearch/ImageBind.git
pip install -e ./ImageBind
```

### Utilisation de nos données 

Pour exécuter le code, des données sont nécessaires, les données utilisées pour ce projet ont été mises en privé (17/12/2026) pour des raisons de confidentialité. 
A la place, vous pouvez créer vos propres données, correspondant à des vidéos face caméra d'un locuteur s'exprimant à l'oral. Notre pipeline automatisé découpera la vidéo selon les temps de pauses entre deux phrase/réponses et produira automatiquement les fichiers segmentées pour ensuite alimenter la base de données. Les fichiers vidéos sont à placer dans le répertoire "Documents".

### Contenu et Fonctionnement

Dans ce repository, vous trouverez, un dossier pipelines dans lequel se trouve un premier notebook (nommé PipelinePreprocessing.ipynb) permettant de créer un jeu de données au format d'entrée demandé par nos programmes à partir d'une banque de questions au format .csv et d'une vidéo d'entretien pour le cas où vous souhaiteriez créer vous même votre dataset. Il vous suffira uniquement de définir les constantes dans la première cellule et de suivre les indications du notebook.

Vous en trouverez aussi un autre permettant de génèrer les embeddings à partir des données de vidéos et d'audio extraites par PipelinePreprocessing. Celui ci doit donc être exécuté après le premier et est nommé PipelineFeaturesExtraction.ipynb. 

Dans ce même dossier pipelines, vous trouverez le sous dossier preprocessing qui contient les script .py utilisés pour le découpage par le pipeline mais aussi d'autres scripts qui ont été utilisé durant le projet pour le prétraitement mais qui sont obsolètes et ont été remplacés par l'utilisation du pipeline. 

Le dossier pipelines contient aussi le sous-dossier featureExtraction qui contient les scripts utilisés par PipelineFeatureExtraction.

A la racine, dans le fichier AnalyseMultimodale.ipynb vous trouverez l'essentiel des modèles développés que nous avons utilisé et testé ainsi que l'analyse et la comparaison des résultats des différents modèles développés.

Dans le dossier, baselines, il y a les approches issues d'autres articles ou l'utilisation de modèles existants pour les comparer aux modèles que nous avons développés. Ce sont aussi des notebooks détaillés dans lesquels les markdown présents explique ce que fait chaque cellule. 

Le dossier Documents, comme son nom l'indique, contient les documents nécessaires au bon fonctionnement du projet : Documentation, Dataset en .csv, les fichiers d'audios et de videos doivent aussi se trouver là pour exécuter notre code.

Le dossier VideoFeatures contient le travail de recherche itératif fait tout au long du projet sur l'analyse video.

## Résultats et analyses

Au cours du projet, nous avons mis en oeuvre beaucoup de modèles et nous les avons chacun testé sur la prédiction de certitude réelle (défini par la personne qui répond) et la certitude observée (perçu par un pannel d'annotateurs).

Premièrement, nous avons d'abord développés plusieurs modèles spécialisé à chacune des modalités. 

Voici les performances des meilleurs ayant été obtenus pour chacune d'entre elles : 

| Modalité | Meilleure Méthode | MAE réel | MSE réel | R² réel | MAE obs. | MSE obs. | R² obs. |
|-----|-----|-----|-----|-----|-----|-----|-----|
| Texte | CamemBERT | **0,5186** | **0,4346** | **0,5224** | **0,5543** | **0,5065** | **0,5008** |
| Audio | Steffens et al. | 0,74 | 0,76 | 0,15 | 0,70 | 0,76 | 0,24 |
| Vidéo | MediaPipe Face Mesh | 0,78 | 0,84 | 0,07 | 0,80 | 0,89 | 0,12 |

On constate de bien meilleures performances du modèle basé uniquement sur l'analyse textuelle via l'utilisation des embeddings CamemBERT. On peut en déduire que la certitude est plus facilement identifié par de mots de vocabulaire que par la prosodie ou les expressions faciales.

Nous avons ensuite testé plusieurs approches de fusion multimodale : 
| Méthode de fusion | MAE réel | MSE réel | R^2 réel | MAE obs. | MSE obs. | R² obs. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Feature-level fusion | 0.59 | 0.65 | 0.27 | 0.69 | 0.80 | 0.20 |
| Decision-level fusion | 0.60 | 0.66 | 0.26 | 0.68 | 0.78 | 0.22 |
| Graphical fusion | 0.85 | 0.92 | -0.01 | 0.85 | 0.95 | 0.05 |
| Attention-based fusion | **0.56** | **0.47** | **0.47** | **0.55** | **0.46** | **0.53** |

Ici, le modèle attention-based obtient les meilleures performances parmi les modèles de fusion multimodales notamment car il limite l'impact des modalités moins importantes dans la détection de certitude. Néanmoins on constate que ses performances sont légèrement inférieurs à celles de notre premier modèle basé sur le texte ce qui peut s'expliquer par l'injection de bruit lors de l'introduction des autres modalités.

Voici les résultats obtenu avec notre modèle multimodal utilisant les 3 modalités le plus puissant en comparaison avec les outils state of the art testés.

| Modèle | Modalités utilisées | Type de tâche | Métriques principales | Résultats |
|-----|-----|-----|-----|-----|
| Fusion par Attention | Texte + Audio + Vidéo | Régression (1-4) | MAE / MSE | 0.56 / **0.47** |
| Kopev et al. | Texte (BERT & TF-IDF) + Audio | Classification (0-2) | Accuracy / F1-Score | 75.69% / 0.82 (Cert.)|
| Qwen | Texte + Audio + Vidéo | Labellisation (1-4) | MAE/MSE | **0.419**/0.531 |
| ImageBind | Texte + Audio + Vidéo | Régression (1-4) | MAE / R² | 0.712 / 0.312|

Ici, seul le modèle QWEN rivalise avec notre meilleur modèle. Celui-ci est plus précis en moyenne (meilleure MAE) mais moins stable que l'attention-based (moins bonne MSE). 
D'autre part, notre approche présente un avantage important, là où Qwen nécessite une infrastructure plus lourde et un temps de calcul plus élevé, notre modèle de fusion est moins gourmand en ressources et entraine un temps d'inférence moins élevé.
