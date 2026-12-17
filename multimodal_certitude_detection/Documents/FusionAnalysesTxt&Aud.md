# Recherche de méthodes de fusion des résultats d'analyses textuelles et audios

## Detecting Deception in Political Debates Using Acoustic and Textual Features
Dans l'article Detecting Deception in Political Debates Using Acoustic and Textual Features [1], une approche utilisant un réseau de neuronnes feed-forward à entrée multiples est détaillée (section 5.3). Toutes les features sont prises en une fois, avec, pour chacune, une fully connected hidden layer de taille 16. Les outputs sont ensuite concaténées et passées dans une autre hidden layer de taille 32, suivi d'une output layer. ReLu est utilisé pour toutes les connections, à part la dernière qui est softmax. Le réseau a été entrainé sur 512 epochs avec un learning rate de 0.005 et un dropout de 0.5. Pour l'entrainement, les auteurs ont utilisé une régression logisitique avec une fonction de cross-entropy.

Les scores obtenus sont : 
- Une MAE de 0.67
- Une MMAE de 0.69
- Une Accuracy de 51.04
- Un F1 de 45.07
- Un MAR de 47.25.
Les scores de MAE, Acc, F1 et MAR sont supérieurs à trois autres sytèmes similaires nommés Copenhagen, FACTR et UPV-INAOE-AUtoritas présentés au CLEF-2018 CheckThat!
Un git est disponible avec le code.

## Multimodal Alignment and Fusion: A Survey

Cet article [2] décrit les récentes avancées dans le domaine du multimodal mais plus précisément sur la fusion d'images et de textes. La section 5 apporte plus de détails sur la fusion multimodale en décrivant plusieurs techniques :
- Encoder-Decoder Fusion : 3 types de fusions sont à distinguer selon les données utilisées. Le premier niveau est la Data-level fusion, utilisant les fichiers bruts (textes/images/audio/vidéos) sont utilisés (=raw), ensuite se situe la feature-level fusion, lorsque les features des fichiers sont extraites (embeddings pour le texte et des encoder pour image/audio/video), puis enfin la model-level fusion avec les output respectifs (Decoder pour chacun des types de fichiers).
- Kernel-based fusion : cette méthode est notamment utilisée pour la reconnaissance d'émotions bimodal. Elle trouve des transformations optimales pour représenter les schémas couplés entre différents ensembles de features.
- Graphical fusion : Les modèles graphiques offrent une méthode puissante pour représenter et fusionner les données multimodales car ils saisissent les relations complexes entre les différentes sources d'information. Ces modèles sont utiles pour gérer les données multimodales incomplètes.
- Attention-based Fusion : cette méthode combine les informations de différentes sources en utilisant des mécanismes d'attention. Cela permet aux modèles de se concentrer dynamiquement sur les parties les plus importantes des données durant le traitement. Elle est donc utile pour la fusion multimodale où nous cherchons à intégrer plusieurs types d'informations.


Les termes "early fusion" et "late fusion" sont utilisés afin de distinguer respectivement les fusions de features ou d'outputs. Ces deux termes donnent naissance à la fusion hybride (Hybrid fusion) lorsque les méthodes d'early fusion et de late fusion sont utilisés en même temps.

## Références
[1] Detecting Deception in Political Debates Using Acoustic and Textual Features (Kopev et al., 2019)

[2] Multimodal Alignment and Fusion: A Survey (Songtao et al. 2024)

[3]
