# Regression ----
# Model selection/comparison & analysis

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)

# Handle conflicts
tidymodels_prefer()

##----tbl-02-results----

# load models
load(here("02_attempt/results/lm_3_base.rda"))
load(here("02_attempt/results/en_3a.rda"))

load(here("02_attempt/results/svm_poly_3a.rda"))
load(here("02_attempt/results/svm_rbf_3a.rda"))


load(here("02_attempt/results/rf_3b.rda"))
load(here("02_attempt/results/bt_3b.rda"))

load(here("02_attempt/results/nn_3c.rda"))
load(here("02_attempt/results/knn_3c.rda"))
load(here("02_attempt/results/mars_3c.rda"))


#bind tictoc results


runtime <- bind_rows(tictoc_lm_3_base,
                     tictoc_en_3a,
                     tictoc_svm_poly_3a,
                     tictoc_svm_rbf_3a,
                     tictoc_nn_3c,
                     tictoc_knn_3c,
                     tictoc_mars_3c,
                     tictoc_rf_3b,
                     tictoc_bt_3b) %>%
  select(model, runtime)

#select best of both
get_best <- function(tuned_model, name) {
  show_best(tuned_model, metric = "mae", n=1) %>%
    mutate(model = name) %>%
    select(model, mean, std_err)
}

lm_3_base <- get_best(lm_fit_3, "lm-3-base")

en_3a <- get_best(tune_en_3a, "en-3a")

svm_poly_3a <- get_best(tune_svm_poly_3a, "svm-poly-3a")

svm_rbf_3a <- get_best(tune_svm_rbf_3a, "svm-rbf-3a")




rf_3b <- get_best(tune_rf_3b, "rf-3b")

bt_3b <- get_best(tune_bt_3b, "bt-3b")

nn_3c <- get_best(tune_nn_3c, "nn-3c")

knn_3c <- get_best(tune_knn_3c, "knn-3c")

mars_3c <- get_best(tune_mars_3c, "mars-3c")

#combine best and runtime
bind_rows(lm_3_base,
          en_3a,
          svm_poly_3a,
          svm_rbf_3a,
          rf_3b,
          bt_3b,
          nn_3c,
          knn_3c,
          mars_3c
) %>%
  left_join(runtime) %>%
  knitr::kable(digits = 4)

##----autoplot----
autoplot(tune_rf_3b, metric = "mae")
autoplot(tune_svm_rbf_3a, metric = "mae")
autoplot(tune_bt_3b, metric = "mae")
autoplot(tune_knn_3c, metric = "mae")
autoplot(tune_nn_3c, metric = "mae")
autoplot(tune_mars_3c, metric = "mae")
