# 📘 RÉSUMÉ COMPLET DU PROJET — Home Credit Default Risk
# (Version finale avec ACP + Clustering + SMOTE)

---

## 🎯 C'est quoi ce projet ?

On analyse les données de **Home Credit** (institution financière).
But : **comprendre qui rembourse et qui fait défaut**, puis segmenter les clients.

| Fichier | Contenu | Taille |
|---------|---------|--------|
| `current_app.csv` | Demandes de crédit actuelles | 307 511 × 122 |
| `previous_app.csv` | Anciennes demandes | ~1.67M × 37 |

---

## 🏗️ STRUCTURE DU CODE — 4 PARTIES

```
PARTIE 1 ─ Nettoyage + EDA (current)      ← lignes 1-200
PARTIE 2 ─ EDA (previous)                 ← lignes 200-320
PARTIE 3 ─ Analyse Multivariée (ACP+KMeans) ← lignes 320-530  ← NOUVEAU
PARTIE 4 ─ SMOTE + Modélisation            ← lignes 530-700  ← NOUVEAU
```

---

## 🧹 PARTIE 1 — Nettoyage & EDA (current)

### 1.1 Nettoyage

| Action | Détail |
|--------|--------|
| Colonnes > 50% NA supprimées | 122 → 84 colonnes |
| `DAYS_BIRTH` → âge en années | `-9461 jours ÷ 365.25 = 25.9 ans` |
| `DAYS_EMPLOYED` valeur 365243 | C'est un code pour "retraité/chômeur" → remplacé par 0 |
| Split par TARGET | appdf0 (non-défaillants 91.9%) / appdf1 (défaillants 8.1%) |

### 1.2 Ce qu'on observe dans les graphiques

| Graphique | Observation clé |
|-----------|-----------------|
| Pie chart TARGET | **91.9% vs 8.1%** — dataset très déséquilibré |
| Boxplot AMT_INCOME | Un type gagne 117M, la majorité < 300k |
| Barplot CODE_GENDER | Plus de femmes, et elles font **moins défaut** |
| Barplot EDUCATION | "Secondary" domine. "Higher education" = moins de défaut |
| Barplot HOUSING | Propriétaires = moins de défaut que locataires |
| Histogramme DAYS_BIRTH | Les défaillants sont **légèrement plus jeunes** |
| Corrélation | AMT_CREDIT ↔ AMT_GOODS_PRICE : **r = 0.99** (redondant) |

---

## 📊 PARTIE 2 — EDA (previous)

| Observation | Détail |
|-------------|--------|
| "Cash loans" + "Consumer loans" dominent | "Revolving" et "XNA" sont rares |
| Demandes refusées | Montants **plus élevés** que les approuvées |
| Pas d'effet jour de la semaine | Les demandes sont uniformes sur la semaine |
| AMT_ANNUITY a 22% de NA | → on utilise `complete.cases()` avant les scatter plots |

---

## 🔬 PARTIE 3 — Analyse Multivariée (ACP + Clustering) ← NOUVEAU

### 3.1 Pourquoi on fait l'ACP ?

On a **11 variables numériques**. L'ACP les résume en **2-3 axes** qui capturent l'essentiel de l'information.

### 3.2 Les 11 variables choisies pour l'ACP

```
AMT_INCOME_TOTAL       → Revenu du client
AMT_CREDIT             → Montant du crédit demandé
AMT_ANNUITY            → Annuité mensuelle
AMT_GOODS_PRICE        → Prix du bien financé
DAYS_BIRTH             → Âge (en années)
DAYS_EMPLOYED          → Ancienneté emploi (en années)
CNT_CHILDREN           → Nombre d'enfants
CNT_FAM_MEMBERS        → Taille de la famille
REGION_POPULATION_RELATIVE → Densité de population
EXT_SOURCE_2           → Score de risque externe 2
EXT_SOURCE_3           → Score de risque externe 3
```

### 3.3 Pourquoi on échantillonne ?

307k lignes c'est **trop lourd** pour l'ACP. On prend **10 000 lignes** en gardant les mêmes proportions (91.9% / 8.1%). C'est un **échantillonnage stratifié**.

### 3.4 Résultats de l'ACP — Les 3 axes

| Axe | Nom | Variables dominantes | Ce que ça veut dire |
|-----|-----|---------------------|---------------------|
| **Axe 1** | Capacité financière | AMT_CREDIT (+), AMT_GOODS_PRICE (+), AMT_ANNUITY (+) | Sépare les gros crédits des petits |
| **Axe 2** | Profil socio-démo | DAYS_BIRTH (+), DAYS_EMPLOYED (+) vs CNT_CHILDREN (−) | Oppose les vieux stables aux jeunes familles |
| **Axe 3** | Scoring externe | EXT_SOURCE_2 (+), EXT_SOURCE_3 (+) | Capture le score de risque des bureaux de crédit |

### 3.5 Comment lire les graphiques de l'ACP

**Scree Plot** : montre combien de % de variance chaque axe explique.
On garde les axes avec valeur propre > 1 (règle de Kaiser).

**Cercle de corrélation** :
- Flèche longue = variable bien représentée
- Flèches dans la même direction = variables corrélées positivement
- Flèches opposées = corrélation négative
- Flèches perpendiculaires = pas de corrélation

**Biplot individus** : chaque point = un client.
Coloré par TARGET : on voit si les défaillants sont dans une zone spécifique.

### 3.6 Clustering (K-Means + CAH)

**Étape 1 — Combien de clusters ?**
Deux méthodes :
- **Méthode du coude** : on trace l'inertie intra-classe pour k = 1 à 10. Le "coude" = bon k.
- **Silhouette** : score de 0 à 1. Plus c'est haut, mieux les clusters sont séparés. On choisit le k avec le score max.

**Étape 2 — K-Means final**
On lance K-Means avec le meilleur k. Chaque client est assigné à un cluster.

**Étape 3 — CAH (dendrogramme)**
On fait une Classification Ascendante Hiérarchique avec la méthode de Ward.
Le dendrogramme montre comment les groupes se forment.
On coupe à la même hauteur que K-Means pour comparer.

### 3.7 Analyse combinée (ACP + Clusters)

Le **graphique clé** du projet : on projette les clusters sur les axes de l'ACP.
- Les ellipses montrent chaque cluster
- On peut voir quelles variables caractérisent chaque groupe
- On calcule le **taux de défaut par cluster** → certains clusters sont plus risqués

**Profils des clusters** (exemple type) :

| Cluster | Profil | Taux défaut |
|---------|--------|-------------|
| C1 | Gros crédits, clients aisés | ~5% (faible) |
| C2 | Petits crédits, jeunes familles | ~12% (élevé) |
| C3 | Clients âgés, stables, bons scores | ~3% (très faible) |

*(Les vrais chiffres dépendent de l'exécution)*

---

## ⚖️ PARTIE 4 — Rééchantillonnage & Modélisation ← NOUVEAU

### 4.1 Le problème du déséquilibre

```
Avant :  TARGET=0 : 283 253 (91.9%)    TARGET=1 : 24 825 (8.1%)
```

Un modèle qui prédit TOUJOURS "non-défaillant" aurait **91.9% de précision** mais serait **inutile** car il ne détecte aucun défaillant.

### 4.2 Solution 1 — Undersampling

**Principe** : on réduit la classe majoritaire pour qu'elle ait le même effectif que la minoritaire.

```
Après :  TARGET=0 : 24 825 (50%)    TARGET=1 : 24 825 (50%)
```

**Avantage** : simple, rapide
**Inconvénient** : on perd 258 428 observations (90% des données !)

### 4.3 Solution 2 — ROSE/SMOTE

**Principe** : ROSE (Random Over-Sampling Examples) crée des **observations synthétiques** de la classe minoritaire en interpolant entre les vrais défaillants.

```
Après :  TARGET=0 : ~25 000 (50%)    TARGET=1 : ~25 000 (50%)
```

**Avantage** : pas de perte de données, points synthétiques réalistes
**Inconvénient** : peut créer du bruit si les données sont très dispersées

### 4.4 Modélisation — Régression Logistique

On entraîne **3 modèles identiques** (régression logistique) sur :
1. Données originales (déséquilibrées)
2. Données undersamplées
3. Données ROSE/SMOTE

Puis on les évalue sur le **même test set** (non modifié) avec :

**Courbe ROC** : plus la courbe est en haut à gauche, mieux c'est.
**AUC** (Area Under Curve) : score de 0 à 1. AUC > 0.7 = bon modèle.

### 4.5 Comment lire la matrice de confusion

```
                 Réel = 0    Réel = 1
Prédit = 0       VN           FN        ← FN = défaillants non détectés (DANGER)
Prédit = 1       FP           VP        ← VP = défaillants détectés (BIEN)
```

- **VN** (Vrais Négatifs) : bons payeurs correctement identifiés ✅
- **VP** (Vrais Positifs) : défaillants correctement détectés ✅
- **FP** (Faux Positifs) : bons payeurs classés défaillants par erreur ⚠️
- **FN** (Faux Négatifs) : défaillants non détectés → **LE PLUS DANGEREUX** ❌

### 4.6 Importance des variables

Le graphique montre quelles variables pèsent le plus dans la prédiction :

| Variable | Effet sur le défaut |
|----------|---------------------|
| `EXT_SOURCE_2` ↑ | **Réduit** le risque (coefficient négatif) |
| `EXT_SOURCE_3` ↑ | **Réduit** le risque |
| `DAYS_BIRTH` ↑ (plus vieux) | **Réduit** le risque |
| `AMT_CREDIT` ↑ | **Augmente** le risque |
| `CNT_CHILDREN` ↑ | **Augmente** le risque |

---

## 📦 PACKAGES UTILISÉS

| Package | Rôle |
|---------|------|
| `ggplot2` | Tous les graphiques |
| `gridExtra` | 2 graphiques côte à côte |
| `reshape2` | Matrice de corrélation en format long |
| `dplyr` / `tidyr` | Manipulation de données |
| `FactoMineR` | ACP (Analyse en Composantes Principales) |
| `factoextra` | Visualisation ACP + clusters (scree, biplot, silhouette) |
| `cluster` | Algorithme silhouette |
| `corrplot` | Matrice de corrélation stylée |
| `dendextend` | Dendrogramme coloré pour la CAH |
| `ROSE` | Rééchantillonnage SMOTE |
| `caret` | Machine learning utilities |
| `pROC` | Courbes ROC et calcul AUC |
| `scales` | Formatage des axes |

---

## 🔧 ERREURS CORRIGÉES

| Erreur | Cause | Solution |
|--------|-------|----------|
| `cannot pop the top-level viewport` | Mélange `par(mfrow)` + ggplot2 | `grid.arrange()` partout |
| `xlim()` standalone | N'existe pas en ggplot2 | `coord_cartesian(xlim=...)` |
| `UseMethod("depth") : NULL` | `AMT_ANNUITY` a 22% NA → `geom_smooth` crash | `complete.cases()` avant le plot |
| `aes_string()` deprecated | Ancienne syntaxe ggplot2 | `aes(.data[[var]])` |
| `size=` deprecated | ggplot2 ≥ 3.4 | `linewidth=` |
| `DAYS_EMPLOYED = 365243` | Valeur sentinelle "retraité" non gérée | Remplacée par 0 |

---

## 💡 CONCLUSIONS FINALES (7 points)

1. **Dataset très déséquilibré** (91.9% vs 8.1%) → SMOTE ou undersampling obligatoire

2. **Les femmes font moins défaut** que les hommes proportionnellement

3. **Éducation = facteur protecteur** → Higher education = moins de défaut

4. **Clients plus jeunes = plus de risque**

5. **AMT_CREDIT ≈ AMT_GOODS_PRICE** (r = 0.99) → redondance confirmée par l'ACP

6. **EXT_SOURCE_2 et EXT_SOURCE_3** sont les variables **les plus prédictives** du défaut

7. **L'ACP + K-Means** identifie des clusters avec des taux de défaut significativement différents → utile pour la segmentation opérationnelle de Home Credit
