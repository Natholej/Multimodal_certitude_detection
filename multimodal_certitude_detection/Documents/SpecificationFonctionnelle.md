# Spécification Fonctionnelle 

## Présentation

L'objectif de ce projet est de créer un modèle capable de détecter automatiquement le niveau de certitude d'une réponse humaine. L'idée ici ne sera pas d'évaluer directement la véracité de ce qui est dit mais la confiance de la personne qui répond en ce qu'elle dit. Ce document nous sert de support pour définir précisément le périmètre et les objectifs du projets. 

## Jeu de données

La certitude n'étant pas présente dans les jeux de données disponibles en ligne et difficilement évaluable, nous devons constituer notre propre jeu de données composé de vidéos enregistrés de nous répondant à des questions de culture en utilisant le protocole suivant.

### Protocole de réponse

1. Une question de type culture générale est posée à l’interviewé.  
2. Celui-ci répond en précisant son intuition lorsqu’il en a une et essaye d’être le plus transparent possible.  
3. Après chaque réponse, l’interviewé **évalue lui-même son niveau de certitude** via l’échelle suivante :  
   - **1** : "Aucune idée, j’ai répondu au hasard"  
   - **2** : "Vraiment pas sûr"  
   - **3** : "Presque sûr"  
   - **4** : "Certain"  
Une personne ayant assisté à l'entretien évalue aussi la certitude de la réponse.

### Description du jeu de données

Le jeu de données sera conçu de manière à ce qu'une entrée corresponde à une réponse. Pour chacune d'entre elles nous aurons : la réponse dans les trois formats que nous souhaitons analyser (texte, audio et vidéo), l'intitulé de la question, la date de l'enregistrement, la véracité de la réponse, l'identité de la personne qui répond et le label (y) représentant la certitude. 

## Version minimal 

La première version du projet consistera à analyser uniquement les données textuelles. Ce modèle devra être capable d'attribuer un score de certitude uniquement à partir des données textuelles. Celui-ci calculera donc un score qui évoluera au fur et à mesure de l'analyse, le résultat final sera classé dans une des quatres catégories préalablement définies.

## Version optimale 

Le but final de ce projet serait de développer un modèle multimodal capable d'identifier la certitude d'une réponse humaine via l'analyse audio et textuelle. Pour se faire nous développerons un premier modèle d'analyse textuelle (définit comme version minimale) puis un second d'analyse audio. Le modèle final sera issue d'une fusion entre eux.
Une fois ceci fait, nous nous concentrerons sur une interface d'analyse permettant de suivre l'évolution du score de certitude en cours de prédiction. 
Nous évaluerons aussi la corrélation entre la certitude et la véracité d'une réponse.
Finalement, si le temps nous le permet, nous ajouterons l'analyse vidéo.