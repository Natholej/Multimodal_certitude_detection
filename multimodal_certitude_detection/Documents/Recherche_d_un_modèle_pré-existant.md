# Recherches d'un modèle pré-entrainé existant :

## BERTweet-Hedhge : 
https://huggingface.co/ChrisLiewJY/BERTweet-Hedge?utm_source=chatgpt.com
- Détecte les "hedges" (mots caractéristiques d'une incertitude en linguistique)
- Problèmes : 
-> Labels seulement 0 ou 1, ce qui n'est pas ce que l'on souhaite
-> Anglais uniquement


## Alora uncertainty : 
https://huggingface.co/ibm-granite/granite-3.2-8b-alora-uncertainty
- Modèle fait pour analyser les incertitudes
- Problèmes :
-> Anglais uniquement


Trouvé aucun autre modèle, et surtout aucun en français, nous nous rabattrons donc sur un modèle de langue français classique que nous allons entraîner sur nos questions/réponses.
