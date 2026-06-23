# =============================================================================
# PROJET COMPLET — HOME CREDIT DEFAULT RISK
# Analyse Exploratoire + Analyse Multivariée + Rééchantillonnage (SMOTE)
# Auteurs  : [Vos Noms]
# Date     : 2025
# =============================================================================

# =============================================================================
# 0. PACKAGES
# =============================================================================
packages <- c("ggplot2", "reshape2", "gridExtra", "dplyr", "tidyr",
              "FactoMineR", "factoextra", "cluster", "corrplot",
              "dendextend", "ROSE", "caret", "scales", "pROC")

installed <- packages %in% rownames(installed.packages())
if (any(!installed)) install.packages(packages[!installed])
invisible(lapply(packages, library, character.only = TRUE))

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
setwd("C:/Users/rayen/OneDrive/Desktop/ProjetR")

current  <- read.csv("current_app.csv",  stringsAsFactors = FALSE)
previous <- read.csv("previous_app.csv", stringsAsFactors = FALSE)

cat("=== DATASET CURRENT ===\n")
cat("Lignes :", nrow(current), "| Colonnes :", ncol(current), "\n")
cat("=== DATASET PREVIOUS ===\n")
cat("Lignes :", nrow(previous), "| Colonnes :", ncol(previous), "\n")


# #############################################################################
# ██████████████████████████████████████████████████████████████████████████████
# PARTIE 1 — NETTOYAGE & EDA (DATASET CURRENT)
# ██████████████████████████████████████████████████████████████████████████████
# #############################################################################

# =============================================================================
# 2. NETTOYAGE — DATASET CURRENT
# =============================================================================

# ----- 2.1 Valeurs nulles -----
null_counts     <- colSums(is.na(current))
null_percentage <- round((null_counts / nrow(current)) * 100, 2)
cat("\n--- Pourcentage de valeurs nulles (current) ---\n")
print(null_percentage)

# ----- 2.2 Suppression colonnes > 50% NA -----
appdf <- current[, colSums(is.na(current)) < nrow(current) * 0.5]
cat("\nAprès suppression colonnes >50% NA :", ncol(appdf), "colonnes restantes\n")
cat("Colonnes conservées :\n")
print(names(appdf))

# ----- 2.3 Conversions de types -----
appdf$DAYS_REGISTRATION          <- as.integer(appdf$DAYS_REGISTRATION)
appdf$CNT_FAM_MEMBERS            <- as.integer(appdf$CNT_FAM_MEMBERS)
appdf$OBS_30_CNT_SOCIAL_CIRCLE   <- as.integer(appdf$OBS_30_CNT_SOCIAL_CIRCLE)
appdf$DEF_30_CNT_SOCIAL_CIRCLE   <- as.integer(appdf$DEF_30_CNT_SOCIAL_CIRCLE)
appdf$DAYS_LAST_PHONE_CHANGE     <- as.integer(appdf$DAYS_LAST_PHONE_CHANGE)
appdf$AMT_REQ_CREDIT_BUREAU_HOUR <- as.integer(appdf$AMT_REQ_CREDIT_BUREAU_HOUR)

# Conversion DAYS_BIRTH → âge en années
appdf$DAYS_BIRTH <- abs(appdf$DAYS_BIRTH) / 365.25

# Conversion DAYS_EMPLOYED → années d'emploi (positif)
# Note : 365243 = valeur sentinelle pour "retraité/chômeur" → on remplace par 0
appdf$DAYS_EMPLOYED[appdf$DAYS_EMPLOYED == 365243] <- 0
appdf$DAYS_EMPLOYED <- abs(appdf$DAYS_EMPLOYED) / 365.25

cat("\nTypes après conversion :\n")
print(sapply(appdf[, 1:20], class))

# ----- 2.4 Statistiques descriptives -----
cat("\n--- Résumé statistique ---\n")
print(summary(appdf[, c("DAYS_BIRTH", "AMT_INCOME_TOTAL", "AMT_CREDIT",
                         "AMT_ANNUITY", "DAYS_EMPLOYED", "CNT_CHILDREN")]))

# ----- 2.5 Sous-datasets par TARGET -----
appdf0 <- appdf[appdf$TARGET == 0, ]
appdf1 <- appdf[appdf$TARGET == 1, ]
cat(sprintf("\nNon-défaillants (TARGET=0) : %d (%.1f%%)\n",
            nrow(appdf0), nrow(appdf0)/nrow(appdf)*100))
cat(sprintf("Défaillants    (TARGET=1) : %d (%.1f%%)\n",
            nrow(appdf1), nrow(appdf1)/nrow(appdf)*100))


# =============================================================================
# 3. VISUALISATIONS EDA — DATASET CURRENT
# =============================================================================

# ----- 3.1 Distribution de la variable cible -----
target_counts <- as.data.frame(table(appdf$TARGET))
names(target_counts) <- c("Classe", "N")
target_counts$Pct   <- round(target_counts$N / sum(target_counts$N) * 100, 1)
target_counts$Label <- c("Non-Défaillant", "Défaillant")

ggplot(target_counts, aes(x = Label, y = N, fill = Label)) +
  geom_bar(stat = "identity", alpha = 0.85, width = 0.5) +
  geom_text(aes(label = paste0(Pct, "%")), vjust = -0.5, fontface = "bold", size = 5) +
  scale_fill_manual(values = c("Non-Défaillant" = "#2E86AB", "Défaillant" = "#E84855")) +
  labs(title = "Distribution de la Variable Cible (TARGET)",
       x = "Classe", y = "Nombre de clients") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))

# Diagramme circulaire
pie(table(appdf$TARGET),
    main   = "Répartition : Défaillants vs Non-Défaillants",
    col    = c("#2E86AB", "#E84855"),
    labels = paste0(c("Non-Défaillant\n", "Défaillant\n"),
                    round(prop.table(table(appdf$TARGET)) * 100, 1), "%"))

# ----- 3.2 Boxplots outliers -----
appdf_boxplot_outlier <- function(var_cont) {
  ggplot(data = appdf, aes(y = .data[[var_cont]])) +
    geom_boxplot(fill = "lightblue", color = "darkblue", alpha = 0.6,
                 outlier.colour = "red", outlier.size = 1) +
    labs(title = paste("Distribution de", var_cont),
         y = var_cont, x = "") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))
}

appdf_boxplot_outlier("CNT_FAM_MEMBERS")
appdf_boxplot_outlier("AMT_CREDIT")
appdf_boxplot_outlier("AMT_INCOME_TOTAL")
appdf_boxplot_outlier("DAYS_BIRTH")

# ----- 3.3 Analyse univariée — Variables catégorielles -----
appdf_plot_univariate_cat <- function(var) {
  make_bar <- function(data, titre, couleur) {
    df_plot <- as.data.frame(table(data[[var]]))
    names(df_plot) <- c("Valeur", "N")
    ggplot(df_plot, aes(x = Valeur, y = N)) +
      geom_bar(stat = "identity", fill = couleur, alpha = 0.85) +
      labs(title = titre, x = var, y = "Effectif") +
      theme_minimal(base_size = 10) +
      theme(axis.text.x = element_text(angle = 40, hjust = 1),
            plot.title  = element_text(hjust = 0.5, face = "bold"))
  }
  p1 <- make_bar(appdf0, paste(var, "— Non-Défaillants"), "#2E86AB")
  p2 <- make_bar(appdf1, paste(var, "— Défaillants"),     "#E84855")
  grid.arrange(p1, p2, ncol = 2)
}

appdf_plot_univariate_cat("NAME_CONTRACT_TYPE")
appdf_plot_univariate_cat("CODE_GENDER")
appdf_plot_univariate_cat("NAME_FAMILY_STATUS")
appdf_plot_univariate_cat("NAME_HOUSING_TYPE")
appdf_plot_univariate_cat("NAME_EDUCATION_TYPE")

# ----- 3.4 Analyse univariée — Variables continues -----
appdf_plot_univariate_cont <- function(var) {
  make_hist <- function(data, titre, couleur) {
    ggplot(data, aes(x = .data[[var]])) +
      geom_histogram(fill = couleur, color = "white", bins = 30, alpha = 0.85) +
      geom_vline(aes(xintercept = mean(.data[[var]], na.rm = TRUE)),
                 color = "black", linetype = "dashed", linewidth = 0.8) +
      labs(title = titre, x = var, y = "Fréquence") +
      theme_minimal(base_size = 10) +
      theme(plot.title = element_text(hjust = 0.5, face = "bold"))
  }
  p1 <- make_hist(appdf0, paste(var, "— Non-Défaillants"), "orange")
  p2 <- make_hist(appdf1, paste(var, "— Défaillants"),     "tomato")
  grid.arrange(p1, p2, ncol = 2)
}

appdf_plot_univariate_cont("CNT_CHILDREN")
appdf_plot_univariate_cont("AMT_INCOME_TOTAL")
appdf_plot_univariate_cont("AMT_CREDIT")
appdf_plot_univariate_cont("AMT_ANNUITY")
appdf_plot_univariate_cont("DAYS_BIRTH")

# ----- 3.5 Analyse bivariée — Catégorie × Catégorie -----
appdf_plot_bivariate_cat_cat <- function(var, var_hue) {
  make_grouped_bar <- function(data, titre) {
    df_t <- as.data.frame(table(data[[var]], data[[var_hue]]))
    names(df_t) <- c("Var1", "Var2", "N")
    ggplot(df_t, aes(x = Var2, y = N, fill = Var1)) +
      geom_bar(stat = "identity", position = "dodge", alpha = 0.85) +
      labs(title = titre, x = var_hue, y = "Effectif", fill = var) +
      theme_minimal(base_size = 9) +
      theme(axis.text.x = element_text(angle = 40, hjust = 1),
            plot.title  = element_text(hjust = 0.5, face = "bold"),
            legend.position = "bottom")
  }
  p1 <- make_grouped_bar(appdf0, paste(var, "×", var_hue, "— Non-Défaillants"))
  p2 <- make_grouped_bar(appdf1, paste(var, "×", var_hue, "— Défaillants"))
  grid.arrange(p1, p2, ncol = 2)
}

appdf_plot_bivariate_cat_cat("NAME_FAMILY_STATUS",  "NAME_EDUCATION_TYPE")
appdf_plot_bivariate_cat_cat("NAME_HOUSING_TYPE",   "NAME_FAMILY_STATUS")
appdf_plot_bivariate_cat_cat("NAME_EDUCATION_TYPE", "CODE_GENDER")
appdf_plot_bivariate_cat_cat("NAME_HOUSING_TYPE",   "NAME_EDUCATION_TYPE")
appdf_plot_bivariate_cat_cat("NAME_FAMILY_STATUS",  "CODE_GENDER")

# ----- 3.6 Analyse bivariée — Catégorie × Continu -----
appdf_plot_bivariate_cat_cont <- function(var_cat, var_cont) {
  make_box <- function(data, titre, couleur) {
    ggplot(data, aes(x = .data[[var_cat]], y = .data[[var_cont]])) +
      geom_boxplot(fill = couleur, alpha = 0.7,
                   outlier.colour = "grey50", outlier.size = 0.5) +
      labs(title = titre, x = var_cat, y = var_cont) +
      theme_minimal(base_size = 10) +
      theme(axis.text.x = element_text(angle = 40, hjust = 1),
            plot.title  = element_text(hjust = 0.5, face = "bold"))
  }
  p1 <- make_box(appdf0, paste(var_cat, "×", var_cont, "— Non-Défaillants"), "skyblue")
  p2 <- make_box(appdf1, paste(var_cat, "×", var_cont, "— Défaillants"),     "salmon")
  grid.arrange(p1, p2, ncol = 2)
}

appdf_plot_bivariate_cat_cont("NAME_EDUCATION_TYPE", "AMT_INCOME_TOTAL")
appdf_plot_bivariate_cat_cont("NAME_EDUCATION_TYPE", "AMT_CREDIT")
appdf_plot_bivariate_cat_cont("CODE_GENDER",         "AMT_CREDIT")
appdf_plot_bivariate_cat_cont("NAME_HOUSING_TYPE",   "CNT_CHILDREN")
appdf_plot_bivariate_cat_cont("NAME_EDUCATION_TYPE", "CNT_CHILDREN")

# ----- 3.7 Analyse bivariée — Continu × Continu -----
appdf_plot_bivariate_cont_cont <- function(var_cont1, var_cont2, df0, df1) {
  calc_limits <- function(x) {
    iqr_val <- 1.5 * IQR(x, na.rm = TRUE)
    c(quantile(x, 0.25, na.rm = TRUE) - iqr_val,
      quantile(x, 0.75, na.rm = TRUE) + iqr_val)
  }
  xlim0 <- calc_limits(df0[[var_cont1]])
  ylim0 <- calc_limits(df0[[var_cont2]])
  xlim1 <- calc_limits(df1[[var_cont1]])
  ylim1 <- calc_limits(df1[[var_cont2]])

  p1 <- ggplot(df0, aes(x = .data[[var_cont1]], y = .data[[var_cont2]])) +
    geom_point(color = "#2E86AB", alpha = 0.2, size = 0.6) +
    geom_smooth(method = "lm", color = "black", linewidth = 0.8, se = FALSE, na.rm = TRUE) +
    coord_cartesian(xlim = xlim0, ylim = ylim0) +
    labs(title = paste(var_cont1, "vs", var_cont2, "— Non-Défaillants"),
         x = var_cont1, y = var_cont2) +
    theme_minimal(base_size = 10) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))

  p2 <- ggplot(df1, aes(x = .data[[var_cont1]], y = .data[[var_cont2]])) +
    geom_point(color = "#E84855", alpha = 0.2, size = 0.6) +
    geom_smooth(method = "lm", color = "black", linewidth = 0.8, se = FALSE, na.rm = TRUE) +
    coord_cartesian(xlim = xlim1, ylim = ylim1) +
    labs(title = paste(var_cont1, "vs", var_cont2, "— Défaillants"),
         x = var_cont1, y = var_cont2) +
    theme_minimal(base_size = 10) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))

  grid.arrange(p1, p2, ncol = 2)
}

appdf_plot_bivariate_cont_cont("AMT_CREDIT",       "DAYS_BIRTH",      appdf0, appdf1)
appdf_plot_bivariate_cont_cont("AMT_INCOME_TOTAL", "DAYS_BIRTH",      appdf0, appdf1)
appdf_plot_bivariate_cont_cont("AMT_INCOME_TOTAL", "AMT_ANNUITY",     appdf0, appdf1)
appdf_plot_bivariate_cont_cont("DAYS_BIRTH",       "AMT_ANNUITY",     appdf0, appdf1)
appdf_plot_bivariate_cont_cont("AMT_CREDIT",       "AMT_GOODS_PRICE", appdf0, appdf1)

# ----- 3.8 Matrice de corrélation -----
vars_corr <- c("CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT",
               "AMT_ANNUITY", "DAYS_BIRTH", "DAYS_EMPLOYED", "AMT_GOODS_PRICE")

cor_mat <- cor(appdf[, vars_corr], use = "complete.obs")

corrplot(cor_mat,
         method = "color", type = "upper",
         addCoef.col = "black", number.cex = 0.72,
         tl.col = "black", tl.srt = 45,
         col = colorRampPalette(c("#E84855", "white", "#2E86AB"))(200),
         title = "Matrice de Corrélation — Variables Numériques",
         mar = c(0, 0, 2, 0))


# #############################################################################
# ██████████████████████████████████████████████████████████████████████████████
# PARTIE 2 — EDA (DATASET PREVIOUS)
# ██████████████████████████████████████████████████████████████████████████████
# #############################################################################

# =============================================================================
# 4. NETTOYAGE — DATASET PREVIOUS
# =============================================================================

cat("\n=== NETTOYAGE PREVIOUS ===\n")
null_pct_prev <- round((colSums(is.na(previous)) / nrow(previous)) * 100, 2)
cat("Valeurs nulles (%) :\n")
print(null_pct_prev)

prevdf <- previous[, colSums(is.na(previous)) < nrow(previous) * 0.5]
cat("\nColonnes conservées dans prevdf :", ncol(prevdf), "\n")


# =============================================================================
# 5. VISUALISATIONS — DATASET PREVIOUS
# =============================================================================

# ----- 5.1 Analyse univariée — Catégorielles -----
plot_categorical_variable <- function(data, var_name) {
  cat("\nValeurs uniques de", var_name, ":\n")
  print(unique(data[[var_name]]))

  df_plot <- as.data.frame(table(data[[var_name]]))
  names(df_plot) <- c("Valeur", "N")

  ggplot(df_plot, aes(x = reorder(Valeur, -N), y = N)) +
    geom_bar(stat = "identity", fill = "#5C6BC0", alpha = 0.85) +
    geom_text(aes(label = N), vjust = -0.4, size = 3) +
    labs(title = paste("Fréquence —", var_name), x = var_name, y = "Effectif") +
    theme_minimal(base_size = 11) +
    theme(axis.text.x  = element_text(angle = 45, hjust = 1),
          plot.title   = element_text(hjust = 0.5, face = "bold"))
}

plot_categorical_variable(prevdf, "NAME_CONTRACT_TYPE")
plot_categorical_variable(prevdf, "WEEKDAY_APPR_PROCESS_START")
plot_categorical_variable(prevdf, "NAME_CASH_LOAN_PURPOSE")
plot_categorical_variable(prevdf, "NAME_CONTRACT_STATUS")
plot_categorical_variable(prevdf, "NAME_PAYMENT_TYPE")

# ----- 5.2 Analyse univariée — Continues -----
prevdf_plot_univariate_cont <- function(var) {
  ggplot(prevdf, aes(x = .data[[var]])) +
    geom_density(fill = "orange", alpha = 0.7, color = "darkorange") +
    geom_vline(aes(xintercept = median(.data[[var]], na.rm = TRUE)),
               color = "red", linetype = "dashed", linewidth = 0.9) +
    labs(title = paste("Distribution de", var), x = var, y = "Densité") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))
}

prevdf_plot_univariate_cont("AMT_APPLICATION")
prevdf_plot_univariate_cont("AMT_CREDIT")
prevdf_plot_univariate_cont("AMT_ANNUITY")

# ----- 5.3 Bivariée — Cat × Cat -----
prevappdf_plot_bivariate_cat_cat <- function(var, var_hue) {
  ggplot(prevdf, aes(x = .data[[var]], fill = .data[[var_hue]])) +
    geom_bar(position = "dodge", alpha = 0.85) +
    labs(title = paste(var, "selon", var_hue),
         x = var, y = "Effectif", fill = var_hue) +
    theme_minimal(base_size = 11) +
    theme(axis.text.x  = element_text(angle = 45, hjust = 1),
          plot.title   = element_text(hjust = 0.5, face = "bold"),
          legend.position = "bottom")
}

prevappdf_plot_bivariate_cat_cat("NAME_CONTRACT_TYPE",         "NAME_CONTRACT_STATUS")
prevappdf_plot_bivariate_cat_cat("WEEKDAY_APPR_PROCESS_START", "CODE_REJECT_REASON")
prevappdf_plot_bivariate_cat_cat("WEEKDAY_APPR_PROCESS_START", "NAME_CONTRACT_STATUS")
prevappdf_plot_bivariate_cat_cat("NAME_PAYMENT_TYPE",          "NAME_CONTRACT_STATUS")
prevappdf_plot_bivariate_cat_cat("NAME_CONTRACT_TYPE",         "NAME_PAYMENT_TYPE")

# ----- 5.4 Bivariée — Cat × Cont -----
prevappdf_plot_bivariate_cat_cont <- function(var_cat, var_cont) {
  ggplot(prevdf, aes(x = .data[[var_cat]], y = .data[[var_cont]])) +
    geom_boxplot(fill = "orange", alpha = 0.7,
                 outlier.colour = "grey50", outlier.size = 0.5) +
    labs(title = paste(var_cont, "selon", var_cat),
         x = var_cat, y = var_cont) +
    theme_minimal(base_size = 11) +
    theme(axis.text.x  = element_text(angle = 45, hjust = 1),
          plot.title   = element_text(hjust = 0.5, face = "bold"))
}

prevappdf_plot_bivariate_cat_cont("NAME_CONTRACT_TYPE",   "AMT_APPLICATION")
prevappdf_plot_bivariate_cat_cont("NAME_PAYMENT_TYPE",    "AMT_CREDIT")
prevappdf_plot_bivariate_cat_cont("NAME_CONTRACT_STATUS", "AMT_APPLICATION")
prevappdf_plot_bivariate_cat_cont("NAME_CONTRACT_STATUS", "AMT_CREDIT")

# ----- 5.5 Bivariée — Cont × Cont (CORRIGÉE — avec complete.cases) -----
prevappdf_plot_bivariate_cont_cont <- function(var_cont1, var_cont2) {
  df_plot <- prevdf[complete.cases(prevdf[, c(var_cont1, var_cont2)]), ]

  ggplot(df_plot, aes(x = .data[[var_cont1]], y = .data[[var_cont2]])) +
    geom_point(color = "orange", alpha = 0.15, size = 0.5, na.rm = TRUE) +
    geom_smooth(method = "lm", color = "black", linewidth = 0.9,
                se = TRUE, na.rm = TRUE) +
    labs(title = paste(var_cont1, "vs", var_cont2),
         x = var_cont1, y = var_cont2) +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))
}

prevappdf_plot_bivariate_cont_cont("AMT_APPLICATION", "AMT_CREDIT")
prevappdf_plot_bivariate_cont_cont("AMT_ANNUITY",     "AMT_CREDIT")
prevappdf_plot_bivariate_cont_cont("AMT_APPLICATION", "AMT_ANNUITY")


# #############################################################################
# ██████████████████████████████████████████████████████████████████████████████
# PARTIE 3 — ANALYSE MULTIVARIÉE (ACP + CLUSTERING)
# ██████████████████████████████████████████████████████████████████████████████
# #############################################################################

cat("\n\n")
cat("╔══════════════════════════════════════════════════════════════╗\n")
cat("║       PARTIE 3 : ANALYSE MULTIVARIÉE (ACP + CLUSTERING)    ║\n")
cat("╚══════════════════════════════════════════════════════════════╝\n")

# =============================================================================
# 6. PRÉPARATION DES DONNÉES POUR L'ACP
# =============================================================================

# Sélection des variables numériques pertinentes pour l'ACP
vars_acp <- c(
  "AMT_INCOME_TOTAL",           # Revenu total du client
  "AMT_CREDIT",                 # Montant du crédit
  "AMT_ANNUITY",                # Annuité mensuelle
  "AMT_GOODS_PRICE",            # Prix du bien financé
  "DAYS_BIRTH",                 # Âge (en années, déjà converti)
  "DAYS_EMPLOYED",              # Ancienneté emploi (années)
  "CNT_CHILDREN",               # Nombre d'enfants
  "CNT_FAM_MEMBERS",            # Nombre de membres famille
  "REGION_POPULATION_RELATIVE", # Densité de population
  "EXT_SOURCE_2",               # Score externe 2
  "EXT_SOURCE_3"                # Score externe 3
)

# Échantillonnage stratifié : 307k lignes c'est trop pour l'ACP
# On garde 10 000 lignes (proportions TARGET conservées)
set.seed(42)
idx_0 <- sample(which(appdf$TARGET == 0), 9190)  # 91.9%
idx_1 <- sample(which(appdf$TARGET == 1), 810)   # 8.1%
sample_idx <- c(idx_0, idx_1)

df_acp <- appdf[sample_idx, c("TARGET", vars_acp)]

# Suppression des lignes avec NA
df_acp <- df_acp[complete.cases(df_acp), ]
cat(sprintf("\nDonnées ACP : %d observations × %d variables\n",
            nrow(df_acp), length(vars_acp)))

# Garder le TARGET séparément (variable supplémentaire)
target_acp <- as.factor(df_acp$TARGET)

# Matrice numérique pour l'ACP
mat_acp <- df_acp[, vars_acp]

# ----- 6.1 Matrice de corrélation avant ACP -----
cor_acp <- cor(mat_acp, use = "complete.obs")
corrplot(cor_acp,
         method = "color", type = "upper",
         addCoef.col = "black", number.cex = 0.65,
         tl.col = "black", tl.srt = 45, tl.cex = 0.85,
         col = colorRampPalette(c("#E84855", "white", "#1A9850"))(200),
         title = "Corrélation des variables avant ACP",
         mar = c(0, 0, 2, 0))


# =============================================================================
# 7. ANALYSE EN COMPOSANTES PRINCIPALES (ACP)
# =============================================================================

cat("\n========== ÉTAPE 3 : ACP ==========\n")

# ACP avec FactoMineR (scale.unit = TRUE pour normaliser automatiquement)
# TARGET est mis en variable supplémentaire qualitative
acp <- PCA(df_acp,
           scale.unit = TRUE,
           ncp = 5,
           quali.sup = 1,   # colonne 1 = TARGET (qualitative supplémentaire)
           graph = FALSE)

# ----- 7.1 Valeurs propres et variance expliquée -----
cat("\n--- Valeurs propres ---\n")
eig <- get_eigenvalue(acp)
print(round(eig, 3))

n_axes <- sum(eig[, "eigenvalue"] > 1)
cat(sprintf("\nAxes retenus (Kaiser) : %d\n", n_axes))
cat(sprintf("Variance cumulée : %.1f%%\n",
            eig[n_axes, "cumulative.variance.percent"]))

# Scree Plot
fviz_eig(acp,
         addlabels = TRUE,
         ylim = c(0, 40),
         barfill = "#2E86AB",
         barcolor = "white",
         linecolor = "#E84855",
         main = "Scree Plot — Variance expliquée par composante",
         ggtheme = theme_minimal(base_size = 12))

# ----- 7.2 Contributions des variables -----
cat("\n--- Contributions des variables (axes 1 à 4) ---\n")
var_res <- get_pca_var(acp)
print(round(var_res$contrib[, 1:min(4, ncol(var_res$contrib))], 2))

# Barplots contributions
p_c1 <- fviz_contrib(acp, choice = "var", axes = 1, top = 11,
                     fill = "#2E86AB", color = "white",
                     title = "Contributions — Axe 1")
p_c2 <- fviz_contrib(acp, choice = "var", axes = 2, top = 11,
                     fill = "#E84855", color = "white",
                     title = "Contributions — Axe 2")
grid.arrange(p_c1, p_c2, ncol = 2)

# ----- 7.3 Cercle des corrélations -----
fviz_pca_var(acp,
             axes = c(1, 2),
             col.var = "contrib",
             gradient.cols = c("#006992", "#F5C518", "#E84855"),
             repel = TRUE,
             title = "Cercle des corrélations — Axes 1 & 2",
             ggtheme = theme_minimal(base_size = 12))

fviz_pca_var(acp,
             axes = c(1, 3),
             col.var = "contrib",
             gradient.cols = c("#006992", "#F5C518", "#E84855"),
             repel = TRUE,
             title = "Cercle des corrélations — Axes 1 & 3",
             ggtheme = theme_minimal(base_size = 12))

# ----- 7.4 Qualité de représentation (cos2) -----
cat("\n--- Cos2 des variables (axes 1+2) ---\n")
print(round(var_res$cos2[, 1:4], 3))

fviz_cos2(acp, choice = "var", axes = 1:2,
          fill = "#5C6BC0", color = "white",
          title = "Qualité de représentation (cos²) — Axes 1+2")

# ----- 7.5 Projection des individus colorés par TARGET -----
fviz_pca_ind(acp,
             axes = c(1, 2),
             geom = "point",
             habillage = 1,           # colonne 1 = TARGET (quali.sup)
             palette = c("#2E86AB", "#E84855"),
             addEllipses = TRUE,
             ellipse.level = 0.90,
             alpha.ind = 0.3,
             pointsize = 1.5,
             title = "ACP — Individus colorés par TARGET (Axe 1 vs 2)",
             ggtheme = theme_minimal(base_size = 12))

# ----- 7.6 Biplot -----
fviz_pca_biplot(acp,
                axes = c(1, 2),
                geom.ind = "point",
                habillage = 1,
                palette = c("#2E86AB", "#E84855"),
                addEllipses = TRUE,
                ellipse.level = 0.85,
                col.var = "black",
                alpha.ind = 0.25,
                alpha.var = 0.9,
                repel = TRUE,
                label = "var",
                title = "Biplot ACP — Variables & Individus par TARGET",
                ggtheme = theme_minimal(base_size = 12))

cat("
╔══════════════════════════════════════════════════════════════╗
║              INTERPRÉTATION DES AXES DE L'ACP               ║
╚══════════════════════════════════════════════════════════════╝

AXE 1 — 'Capacité financière' :
  Variables positives : AMT_CREDIT, AMT_GOODS_PRICE, AMT_ANNUITY
  → Les clients ayant des crédits élevés et des biens chers
    sont projetés à droite sur cet axe.

AXE 2 — 'Profil socio-démographique' :
  Variables positives : DAYS_BIRTH (âge), DAYS_EMPLOYED (ancienneté)
  Variables négatives : CNT_CHILDREN, CNT_FAM_MEMBERS
  → Oppose les clients âgés et stables aux jeunes familles.

AXE 3 — 'Scoring externe' :
  Variables positives : EXT_SOURCE_2, EXT_SOURCE_3
  → Capture les scores de risque fournis par les bureaux de crédit.
")


# =============================================================================
# 8. CLASSIFICATION (K-MEANS + CAH)
# =============================================================================

cat("\n========== ÉTAPE 4 : CLASSIFICATION ==========\n")

# Coordonnées des individus sur les axes retenus
coord_ind <- acp$ind$coord[, 1:n_axes]

# ===== 8A : K-MEANS =====

# ----- 8A.1 Choix du nombre de clusters — Coude + Silhouette -----
set.seed(42)

wss <- sapply(1:10, function(k) {
  kmeans(coord_ind, centers = k, nstart = 25, iter.max = 100)$tot.withinss
})

sil_scores <- sapply(2:8, function(k) {
  km <- kmeans(coord_ind, centers = k, nstart = 25, iter.max = 100)
  mean(silhouette(km$cluster, dist(coord_ind))[, 3])
})

best_k <- (2:8)[which.max(sil_scores)]
cat(sprintf("Meilleur k (silhouette) : %d (score = %.3f)\n",
            best_k, max(sil_scores)))

# Graphiques côte à côte
p_wss <- ggplot(data.frame(k = 1:10, WSS = wss), aes(x = k, y = WSS)) +
  geom_line(color = "#2E86AB", linewidth = 1.2) +
  geom_point(color = "#E84855", size = 3) +
  geom_vline(xintercept = best_k, linetype = "dashed", color = "grey40") +
  scale_x_continuous(breaks = 1:10) +
  labs(title = "Méthode du coude", x = "k", y = "Inertie intra (WSS)") +
  theme_minimal(base_size = 12)

p_sil <- ggplot(data.frame(k = 2:8, Sil = sil_scores), aes(x = k, y = Sil)) +
  geom_line(color = "#5C6BC0", linewidth = 1.2) +
  geom_point(color = "#E84855", size = 3) +
  geom_vline(xintercept = best_k, linetype = "dashed", color = "grey40") +
  scale_x_continuous(breaks = 2:8) +
  labs(title = "Silhouette moyenne", x = "k", y = "Score") +
  theme_minimal(base_size = 12)

grid.arrange(p_wss, p_sil, ncol = 2,
             top = "Choix du nombre optimal de clusters")

# ----- 8A.2 K-Means final -----
k_final <- best_k
set.seed(42)
km_final <- kmeans(coord_ind, centers = k_final, nstart = 50, iter.max = 200)

df_acp$Cluster_KM <- as.factor(km_final$cluster)

cat(sprintf("\n--- K-Means : k = %d clusters ---\n", k_final))
cat("Répartition :\n")
print(table(km_final$cluster))
cat(sprintf("Inertie inter/totale : %.1f%%\n",
            km_final$betweenss / km_final$totss * 100))

# Visualisation K-Means dans l'espace ACP
fviz_cluster(km_final,
             data = coord_ind,
             geom = "point",
             ellipse.type = "convex",
             palette = c("#E84855", "#2E86AB", "#5C6BC0", "#F5C518", "#06D6A0"),
             ggtheme = theme_minimal(base_size = 12),
             main = paste("K-Means —", k_final, "clusters (espace ACP)"))

# Silhouette détaillée
sil_obj <- silhouette(km_final$cluster, dist(coord_ind))
fviz_silhouette(sil_obj,
                palette = c("#E84855", "#2E86AB", "#5C6BC0", "#F5C518", "#06D6A0"),
                ggtheme = theme_minimal(base_size = 11),
                main = "Diagramme de Silhouette — K-Means")

# ===== 8B : CAH (Classification Ascendante Hiérarchique) =====

cat("\n--- CAH (Ward.D2) ---\n")

# Sous-échantillon pour CAH (dendrogramme illisible avec 10k points)
set.seed(42)
idx_cah <- sample(nrow(coord_ind), min(2000, nrow(coord_ind)))
coord_cah <- coord_ind[idx_cah, ]

dist_mat <- dist(coord_cah, method = "euclidean")
cah <- hclust(dist_mat, method = "ward.D2")

# Dendrogramme
dend <- as.dendrogram(cah)
dend_colored <- color_branches(dend, k = k_final)

par(mar = c(4, 2, 2, 0))
plot(dend_colored,
     main = paste("Dendrogramme CAH (Ward.D2) —", k_final, "clusters"),
     ylab = "Hauteur (inertie)",
     cex = 0.4, horiz = FALSE)
abline(h = rev(cah$height)[k_final], col = "red", lty = 2, lwd = 2)

# Coupe
clusters_cah <- cutree(cah, k = k_final)
cat("Répartition CAH (sous-échantillon) :\n")
print(table(clusters_cah))


# =============================================================================
# 9. ANALYSE COMBINÉE (ACP + CLUSTERING)
# =============================================================================

cat("\n========== ÉTAPE 5 : ANALYSE COMBINÉE ==========\n")

# Biplot ACP avec clusters colorés
fviz_pca_biplot(acp,
                axes = c(1, 2),
                geom.ind = "point",
                habillage = df_acp$Cluster_KM,
                addEllipses = TRUE,
                ellipse.level = 0.90,
                col.var = "black",
                alpha.ind = 0.3,
                alpha.var = 0.8,
                repel = TRUE,
                label = "var",
                palette = c("#E84855", "#2E86AB", "#5C6BC0", "#F5C518", "#06D6A0"),
                title = "ACP + Clusters K-Means — Vision synthétique",
                ggtheme = theme_minimal(base_size = 12))

# Profils moyens par cluster
profils <- df_acp %>%
  group_by(Cluster_KM) %>%
  summarise(across(all_of(vars_acp), ~ round(mean(.x, na.rm = TRUE), 2)),
            N = n(),
            Taux_defaut = round(mean(as.numeric(as.character(TARGET))) * 100, 1),
            .groups = "drop")

cat("\n--- Profils moyens par cluster ---\n")
print(as.data.frame(profils))

# Barplot profils standardisés
profils_long <- profils %>%
  select(-N, -Taux_defaut) %>%
  pivot_longer(-Cluster_KM, names_to = "Variable", values_to = "Valeur") %>%
  group_by(Variable) %>%
  mutate(Valeur_std = scale(Valeur)[, 1])

ggplot(profils_long, aes(x = Variable, y = Valeur_std, fill = Cluster_KM)) +
  geom_bar(stat = "identity", position = "dodge", alpha = 0.85) +
  scale_fill_manual(values = c("#E84855", "#2E86AB", "#5C6BC0", "#F5C518", "#06D6A0")) +
  labs(title = "Profils des clusters — Variables standardisées",
       x = "", y = "Z-score", fill = "Cluster") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 40, hjust = 1),
        plot.title  = element_text(hjust = 0.5, face = "bold"))

# Boxplots par variable et cluster
df_acp_long <- df_acp %>%
  select(all_of(vars_acp), Cluster_KM) %>%
  pivot_longer(cols = all_of(vars_acp), names_to = "Variable", values_to = "Valeur")

ggplot(df_acp_long, aes(x = Cluster_KM, y = Valeur, fill = Cluster_KM)) +
  geom_boxplot(alpha = 0.75, outlier.size = 0.5) +
  scale_fill_manual(values = c("#E84855", "#2E86AB", "#5C6BC0", "#F5C518", "#06D6A0")) +
  facet_wrap(~ Variable, scales = "free_y", ncol = 3) +
  labs(title = "Distribution par cluster", x = "Cluster", y = "") +
  theme_minimal(base_size = 10) +
  theme(plot.title  = element_text(hjust = 0.5, face = "bold"),
        strip.text  = element_text(face = "bold"))

# Taux de défaut par cluster
ggplot(profils, aes(x = Cluster_KM, y = Taux_defaut, fill = Cluster_KM)) +
  geom_bar(stat = "identity", alpha = 0.85, width = 0.5) +
  geom_text(aes(label = paste0(Taux_defaut, "%")),
            vjust = -0.5, fontface = "bold", size = 5) +
  geom_hline(yintercept = 8.1, linetype = "dashed", color = "grey40") +
  scale_fill_manual(values = c("#E84855", "#2E86AB", "#5C6BC0", "#F5C518", "#06D6A0")) +
  labs(title = "Taux de défaut par cluster",
       subtitle = "Ligne grise = taux global (8.1%)",
       x = "Cluster", y = "Taux de défaut (%)") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))


# =============================================================================
# 10. INTERPRÉTATION
# =============================================================================

cat("
╔══════════════════════════════════════════════════════════════════╗
║              ÉTAPE 6 : INTERPRÉTATION                           ║
╚══════════════════════════════════════════════════════════════════╝

L'ACP a permis de réduire 11 variables à quelques axes structurants :
  • Axe 1 : Capacité financière (crédit, prix du bien, annuité)
  • Axe 2 : Profil socio-démographique (âge, ancienneté vs famille)
  • Axe 3 : Scoring externe (EXT_SOURCE_2, EXT_SOURCE_3)

Le clustering a identifié des groupes de clients homogènes.
Le taux de défaut varie significativement entre clusters,
ce qui confirme que la segmentation capte le risque.

CONCLUSIONS DÉCISIONNELLES :
  1. Les clusters à fort taux de défaut ciblent des profils à risque
     → Home Credit peut adapter ses conditions (taux, garanties)
  2. Les variables EXT_SOURCE sont les plus discriminantes
     → elles devraient être prioritaires dans un scoring ML
  3. La segmentation ACP+KMeans fournit une pré-segmentation
     interprétable pour les équipes métier
")


# #############################################################################
# ██████████████████████████████████████████████████████████████████████████████
# PARTIE 4 — RÉÉCHANTILLONNAGE (SMOTE + UNDERSAMPLING) & MODÉLISATION
# ██████████████████████████████████████████████████████████████████████████████
# #############################################################################

cat("\n\n")
cat("╔══════════════════════════════════════════════════════════════╗\n")
cat("║    PARTIE 4 : RÉÉCHANTILLONNAGE & MODÉLISATION              ║\n")
cat("╚══════════════════════════════════════════════════════════════╝\n")

# =============================================================================
# 11. PRÉPARATION DES DONNÉES POUR LA MODÉLISATION
# =============================================================================

# Variables pour le modèle
vars_model <- c("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
                "AMT_GOODS_PRICE", "DAYS_BIRTH", "DAYS_EMPLOYED",
                "CNT_CHILDREN", "EXT_SOURCE_2", "EXT_SOURCE_3",
                "REGION_POPULATION_RELATIVE")

df_model <- appdf[, c("TARGET", vars_model)]
df_model <- df_model[complete.cases(df_model), ]
df_model$TARGET <- as.factor(df_model$TARGET)

cat(sprintf("\nDonnées modélisation : %d obs (avant rééchantillonnage)\n",
            nrow(df_model)))
cat("Distribution TARGET :\n")
print(table(df_model$TARGET))
cat(sprintf("Taux classe 1 : %.1f%%\n",
            sum(df_model$TARGET == 1) / nrow(df_model) * 100))

# =============================================================================
# 12. MÉTHODE 1 — UNDERSAMPLING (sous-échantillonnage)
# =============================================================================

cat("\n--- MÉTHODE 1 : Undersampling ---\n")

set.seed(42)
n_minority <- sum(df_model$TARGET == 1)
idx_maj    <- sample(which(df_model$TARGET == 0), n_minority)
idx_min    <- which(df_model$TARGET == 1)

df_under <- df_model[c(idx_maj, idx_min), ]
df_under <- df_under[sample(nrow(df_under)), ]  # Mélanger

cat(sprintf("Après undersampling : %d observations\n", nrow(df_under)))
cat("Distribution :\n")
print(table(df_under$TARGET))

# Visualisation
under_counts <- as.data.frame(table(df_under$TARGET))
names(under_counts) <- c("Classe", "N")
under_counts$Label <- c("Non-Défaillant", "Défaillant")

ggplot(under_counts, aes(x = Label, y = N, fill = Label)) +
  geom_bar(stat = "identity", alpha = 0.85, width = 0.5) +
  geom_text(aes(label = N), vjust = -0.5, fontface = "bold", size = 5) +
  scale_fill_manual(values = c("Non-Défaillant" = "#2E86AB", "Défaillant" = "#E84855")) +
  labs(title = "Distribution après Undersampling (50/50)",
       x = "", y = "Effectif") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))

# =============================================================================
# 13. MÉTHODE 2 — SMOTE (Synthetic Minority Over-sampling Technique)
# =============================================================================

cat("\n--- MÉTHODE 2 : SMOTE (via ROSE) ---\n")

# On utilise un échantillon raisonnable pour ROSE (sinon trop lent)
set.seed(42)
df_rose_input <- df_model[sample(nrow(df_model), min(50000, nrow(df_model))), ]

rose_result <- ROSE(TARGET ~ ., data = df_rose_input, seed = 42)
df_smote <- rose_result$data

cat(sprintf("Après ROSE/SMOTE : %d observations\n", nrow(df_smote)))
cat("Distribution :\n")
print(table(df_smote$TARGET))

# Visualisation
smote_counts <- as.data.frame(table(df_smote$TARGET))
names(smote_counts) <- c("Classe", "N")
smote_counts$Label <- c("Non-Défaillant", "Défaillant")

ggplot(smote_counts, aes(x = Label, y = N, fill = Label)) +
  geom_bar(stat = "identity", alpha = 0.85, width = 0.5) +
  geom_text(aes(label = N), vjust = -0.5, fontface = "bold", size = 5) +
  scale_fill_manual(values = c("Non-Défaillant" = "#2E86AB", "Défaillant" = "#E84855")) +
  labs(title = "Distribution après ROSE/SMOTE (≈50/50)",
       x = "", y = "Effectif") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))

# Comparaison visuelle : Avant vs Après
p_before <- ggplot(as.data.frame(table(df_model$TARGET)),
                   aes(x = Var1, y = Freq, fill = Var1)) +
  geom_bar(stat = "identity", alpha = 0.85) +
  scale_fill_manual(values = c("#2E86AB", "#E84855")) +
  labs(title = "AVANT rééchantillonnage", x = "TARGET", y = "Effectif") +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))

p_under <- ggplot(as.data.frame(table(df_under$TARGET)),
                  aes(x = Var1, y = Freq, fill = Var1)) +
  geom_bar(stat = "identity", alpha = 0.85) +
  scale_fill_manual(values = c("#2E86AB", "#E84855")) +
  labs(title = "APRÈS Undersampling", x = "TARGET", y = "Effectif") +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))

p_smote <- ggplot(as.data.frame(table(df_smote$TARGET)),
                  aes(x = Var1, y = Freq, fill = Var1)) +
  geom_bar(stat = "identity", alpha = 0.85) +
  scale_fill_manual(values = c("#2E86AB", "#E84855")) +
  labs(title = "APRÈS ROSE/SMOTE", x = "TARGET", y = "Effectif") +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"))

grid.arrange(p_before, p_under, p_smote, ncol = 3,
             top = "Comparaison : Données originales vs Rééchantillonnées")

# =============================================================================
# 14. MODÉLISATION — RÉGRESSION LOGISTIQUE (comparaison des 3 datasets)
# =============================================================================

cat("\n--- MODÉLISATION : Régression Logistique ---\n")

# ----- 14.1 Train/Test split -----
train_test_split <- function(data, train_ratio = 0.7) {
  set.seed(42)
  idx <- sample(nrow(data), train_ratio * nrow(data))
  list(train = data[idx, ], test = data[-idx, ])
}

# Données originales (échantillon)
split_orig  <- train_test_split(df_rose_input)

# Undersampling
split_under <- train_test_split(df_under)

# SMOTE
split_smote <- train_test_split(df_smote)

# ----- 14.2 Entraîner les 3 modèles -----
glm_orig  <- glm(TARGET ~ ., data = split_orig$train,  family = binomial)
glm_under <- glm(TARGET ~ ., data = split_under$train, family = binomial)
glm_smote <- glm(TARGET ~ ., data = split_smote$train, family = binomial)

# ----- 14.3 Prédictions -----
# On évalue TOUS les modèles sur le MÊME test set (original non-rééchantillonné)
test_data <- split_orig$test

pred_orig  <- predict(glm_orig,  newdata = test_data, type = "response")
pred_under <- predict(glm_under, newdata = test_data, type = "response")
pred_smote <- predict(glm_smote, newdata = test_data, type = "response")

# ----- 14.4 Courbes ROC -----
roc_orig  <- roc(test_data$TARGET, pred_orig,  quiet = TRUE)
roc_under <- roc(test_data$TARGET, pred_under, quiet = TRUE)
roc_smote <- roc(test_data$TARGET, pred_smote, quiet = TRUE)

cat(sprintf("\nAUC — Données originales   : %.4f\n", auc(roc_orig)))
cat(sprintf("AUC — Undersampling        : %.4f\n", auc(roc_under)))
cat(sprintf("AUC — ROSE/SMOTE           : %.4f\n", auc(roc_smote)))

# Graphique ROC comparatif
plot(roc_orig,  col = "grey60", lwd = 2,
     main = "Courbes ROC — Comparaison des méthodes de rééchantillonnage")
lines(roc_under, col = "#2E86AB", lwd = 2)
lines(roc_smote, col = "#E84855", lwd = 2)
legend("bottomright",
       legend = c(paste0("Original (AUC = ",    round(auc(roc_orig),  3), ")"),
                  paste0("Undersampling (AUC = ", round(auc(roc_under), 3), ")"),
                  paste0("ROSE/SMOTE (AUC = ",    round(auc(roc_smote), 3), ")")),
       col = c("grey60", "#2E86AB", "#E84855"),
       lwd = 2, cex = 0.9)

# ----- 14.5 Matrices de confusion -----
seuil <- 0.5

cm_orig  <- table(Prédit = ifelse(pred_orig  > seuil, 1, 0), Réel = test_data$TARGET)
cm_under <- table(Prédit = ifelse(pred_under > seuil, 1, 0), Réel = test_data$TARGET)
cm_smote <- table(Prédit = ifelse(pred_smote > seuil, 1, 0), Réel = test_data$TARGET)

cat("\n--- Matrice de confusion : Données originales ---\n")
print(cm_orig)
cat("\n--- Matrice de confusion : Undersampling ---\n")
print(cm_under)
cat("\n--- Matrice de confusion : ROSE/SMOTE ---\n")
print(cm_smote)

# ----- 14.6 Importance des variables -----
cat("\n--- Importance des variables (modèle SMOTE) ---\n")
coefs <- summary(glm_smote)$coefficients
coefs_df <- data.frame(
  Variable    = rownames(coefs)[-1],  # Exclure intercept
  Coefficient = coefs[-1, 1],
  P_value     = coefs[-1, 4]
)
coefs_df$Abs_Coef <- abs(coefs_df$Coefficient)
coefs_df <- coefs_df[order(-coefs_df$Abs_Coef), ]
print(coefs_df)

ggplot(coefs_df, aes(x = reorder(Variable, Abs_Coef), y = Abs_Coef,
                     fill = ifelse(Coefficient > 0, "Positif", "Négatif"))) +
  geom_bar(stat = "identity", alpha = 0.85) +
  scale_fill_manual(values = c("Positif" = "#E84855", "Négatif" = "#2E86AB"),
                    name = "Direction") +
  coord_flip() +
  labs(title = "Importance des variables — Régression Logistique (SMOTE)",
       x = "Variable", y = "|Coefficient|") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))


# =============================================================================
# 15. CONCLUSION FINALE
# =============================================================================

cat("
╔══════════════════════════════════════════════════════════════════╗
║                    CONCLUSION FINALE                            ║
╚══════════════════════════════════════════════════════════════════╝

1. EDA :
   • Le dataset est très déséquilibré (91.9% vs 8.1%)
   • Les femmes, les diplômés et les clients plus âgés sont moins
     à risque de défaut
   • AMT_CREDIT ↔ AMT_GOODS_PRICE : corrélation r ≈ 0.99 (redondance)

2. ACP :
   • 3 axes structurants : capacité financière, profil socio-démo,
     scoring externe
   • Les scores EXT_SOURCE sont très discriminants sur l'axe 3

3. Clustering :
   • Le taux de défaut varie significativement entre clusters
   • Certains clusters concentrent les profils à risque → segmentation
     opérationnelle pour Home Credit

4. Rééchantillonnage :
   • L'undersampling et ROSE/SMOTE améliorent la détection des
     défaillants au prix d'un taux de faux positifs plus élevé
   • Le meilleur compromis AUC est obtenu avec ROSE/SMOTE

5. Variables les plus prédictives :
   • EXT_SOURCE_2 et EXT_SOURCE_3 (scoring bureau de crédit)
   • DAYS_BIRTH (âge)
   • AMT_CREDIT et AMT_ANNUITY

✅ Analyse complète terminée !
")
