# ==========================================================================================
# ANALYSE BIVARIÉE EN PYTHON
# Compatible Python 3.10+
# MUHINDO KISUMBA Abdiel
# Objectif :
# - Variables numériques
# - Variables catégorielles
# - Variables mixtes
# - Corrélations
# - Tests statistiques
# - Visualisations
#
# Installation :
# pip install pandas numpy scipy matplotlib seaborn statsmodels
# ==========================================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import (
    pearsonr,
    spearmanr,
    kendalltau,
    chi2_contingency,
    ttest_ind,
    f_oneway
)

from statsmodels.formula.api import ols
import statsmodels.api as sm

# ==========================================================================================
# CHARGEMENT DES DONNÉES
# ==========================================================================================

# Remplacer par votre fichier
# df = pd.read_csv("donnees.csv")

# Exemple de données

np.random.seed(10)

df = pd.DataFrame({

    "Age": np.random.randint(18, 60, 200),

    "Salaire": np.random.randint(300, 2500, 200),

    "Experience": np.random.randint(0, 25, 200),

    "Sexe": np.random.choice(["Homme", "Femme"], 200),

    "Departement": np.random.choice(
        ["IT", "Finance", "RH", "Marketing"],
        200
    ),

    "Satisfaction": np.random.choice(
        ["Faible", "Moyenne", "Élevée"],
        200
    )

})

print("=" * 80)
print("APERÇU DES DONNÉES")
print("=" * 80)

print(df.head())

# ==========================================================================================
# VARIABLES NUMÉRIQUES
# ==========================================================================================

variables_numeriques = df.select_dtypes(include=np.number).columns

print("\n")
print("=" * 80)
print("CORRÉLATION DE PEARSON")
print("=" * 80)

corr = df[variables_numeriques].corr(method="pearson")

print(corr)

# Heatmap

plt.figure(figsize=(8,6))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    linewidths=.5
)

plt.title("Matrice de Corrélation (Pearson)")
plt.show()

# ==========================================================================================
# TESTS DE CORRÉLATION
# ==========================================================================================

print("\n")
print("=" * 80)
print("TESTS DE CORRÉLATION")
print("=" * 80)

num = list(variables_numeriques)

for i in range(len(num)):
    for j in range(i+1, len(num)):

        x = num[i]
        y = num[j]

        p, pv = pearsonr(df[x], df[y])
        s, sv = spearmanr(df[x], df[y])
        k, kv = kendalltau(df[x], df[y])

        print(f"\n{x} <-> {y}")

        print(f"Pearson  : {p:.4f}  p-value={pv:.4f}")
        print(f"Spearman : {s:.4f}  p-value={sv:.4f}")
        print(f"Kendall  : {k:.4f}  p-value={kv:.4f}")

# ==========================================================================================
# NUAGES DE POINTS
# ==========================================================================================

print("\nCréation des ScatterPlots...")

sns.pairplot(df[variables_numeriques])

plt.show()

# ==========================================================================================
# VARIABLE CATÉGORIELLE vs CATÉGORIELLE
# ==========================================================================================

print("\n")
print("=" * 80)
print("TEST DU CHI²")
print("=" * 80)

variables_cat = df.select_dtypes(include="object").columns

for i in range(len(variables_cat)):
    for j in range(i+1, len(variables_cat)):

        a = variables_cat[i]
        b = variables_cat[j]

        table = pd.crosstab(df[a], df[b])

        chi2, p, ddl, expected = chi2_contingency(table)

        print(f"\n{a} vs {b}")

        print(table)

        print(f"Chi² = {chi2:.3f}")
        print(f"p-value = {p:.4f}")

# ==========================================================================================
# VARIABLE NUMÉRIQUE vs CATÉGORIELLE
# ==========================================================================================

print("\n")
print("=" * 80)
print("BOXPLOTS")
print("=" * 80)

for cat in variables_cat:

    for num in variables_numeriques:

        plt.figure(figsize=(7,5))

        sns.boxplot(
            data=df,
            x=cat,
            y=num
        )

        plt.title(f"{num} selon {cat}")

        plt.show()

# ==========================================================================================
# TEST T (2 GROUPES)
# ==========================================================================================

print("\n")
print("=" * 80)
print("TEST T DE STUDENT")
print("=" * 80)

if "Sexe" in df.columns:

    groupes = df["Sexe"].unique()

    if len(groupes) == 2:

        g1 = df[df["Sexe"] == groupes[0]]
        g2 = df[df["Sexe"] == groupes[1]]

        for variable in variables_numeriques:

            stat, p = ttest_ind(
                g1[variable],
                g2[variable]
            )

            print(f"\nVariable : {variable}")

            print(f"T = {stat:.3f}")

            print(f"p-value = {p:.4f}")

# ==========================================================================================
# ANOVA
# ==========================================================================================

print("\n")
print("=" * 80)
print("ANOVA")
print("=" * 80)

for cat in variables_cat:

    if df[cat].nunique() > 2:

        for variable in variables_numeriques:

            groupes = [
                g[variable].values
                for _, g in df.groupby(cat)
            ]

            stat, p = f_oneway(*groupes)

            print(f"\n{variable} selon {cat}")

            print(f"F = {stat:.3f}")

            print(f"p-value = {p:.4f}")

# ==========================================================================================
# RÉGRESSION LINÉAIRE SIMPLE
# ==========================================================================================

print("\n")
print("=" * 80)
print("RÉGRESSION LINÉAIRE")
print("=" * 80)

modele = ols(
    "Salaire ~ Experience",
    data=df
).fit()

print(modele.summary())

# Graphique

sns.lmplot(
    data=df,
    x="Experience",
    y="Salaire",
    height=6
)

plt.title("Régression Linéaire")

plt.show()

# ==========================================================================================
# MATRICE DE DISPERSION
# ==========================================================================================

print("\nCréation de la matrice de dispersion...")

pd.plotting.scatter_matrix(
    df[variables_numeriques],
    figsize=(10,10)
)

plt.show()

# ==========================================================================================
# HEATMAP DES VARIABLES CATÉGORIELLES
# ==========================================================================================

for cat1 in variables_cat:

    for cat2 in variables_cat:

        if cat1 != cat2:

            table = pd.crosstab(
                df[cat1],
                df[cat2]
            )

            plt.figure(figsize=(6,4))

            sns.heatmap(
                table,
                annot=True,
                fmt="d",
                cmap="Blues"
            )

            plt.title(f"{cat1} vs {cat2}")

            plt.show()

# ==========================================================================================
# INTERPRÉTATION AUTOMATIQUE DES CORRÉLATIONS
# ==========================================================================================

print("\n")
print("=" * 80)
print("INTERPRÉTATION DES CORRÉLATIONS")
print("=" * 80)

corr = df[variables_numeriques].corr()

for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):

        valeur = corr.iloc[i, j]

        if abs(valeur) >= 0.80:
            interpretation = "Très forte"

        elif abs(valeur) >= 0.60:
            interpretation = "Forte"

        elif abs(valeur) >= 0.40:
            interpretation = "Modérée"

        elif abs(valeur) >= 0.20:
            interpretation = "Faible"

        else:
            interpretation = "Très faible"

        print(
            f"{corr.columns[i]} <-> {corr.columns[j]} : "
            f"{valeur:.3f} ({interpretation})"
        )

# ==========================================================================================
# EXPORT DES MATRICES
# ==========================================================================================

corr.to_csv("correlation.csv", index=True)

print("\nLa matrice de corrélation a été exportée : correlation.csv")

# ==========================================================================================
# FIN
# ==========================================================================================

print("\nAnalyse bivariée terminée avec succès.")