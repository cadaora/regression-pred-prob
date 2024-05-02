# Regression ----
# Model selection/comparison & analysis

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)

# Handle conflicts
tidymodels_prefer()

##----analysis----

# load models
load(here("01_attempt/results/null_fit.rda"))

load(here("01_attempt/results/en_2a.rda"))
load(here("01_attempt/results/en_3a.rda"))

load(here("01_attempt/results/svm_poly_2a.rda"))
#load(here("01_attempt/results/svm_rbf_2a.rda"))
load(here("01_attempt/results/log_2a.rda"))


load(here("01_attempt/results/rf_2b.rda"))
load(here("01_attempt/results/bt_2b.rda"))

load(here("01_attempt/results/nn_2c.rda"))
load(here("01_attempt/results/knn_2c.rda"))
load(here("01_attempt/results/mars_2c.rda"))


#bind tictoc results


runtime <- bind_rows(tictoc_null,
                     tictoc_svm_poly_2a,
                     #tictoc_svm_rbf_2a,
                     tictoc_log_2a,
                     tictoc_nn_2c,
                     tictoc_knn_2c,
                     tictoc_mars_2c,
                     tictoc_rf_2b,
                     tictoc_bt_2b) %>%
  select(model, runtime)

#select best of both
get_best <- function(tuned_model, name) {
  show_best(tuned_model, metric = "mae", n=1) %>%
    mutate(model = name) %>%
    select(model, mean, std_err)
}
get_best_log <- function(tuned_model, name) {
  show_best(tuned_model, metric = "mae", n = 1) %>%
    mutate(model = name) %>%
    slice_head(n = 1) %>%
    select(model, mean, std_err)
}

null <- get_best(null_fit, "null")

en_2a <- get_best(tune_en_2a, "en-2a")
en_3a <- get_best_log(tune_en_3a, "en-3a")

svm_poly_2a <- get_best(tune_svm_poly_2a, "svm-poly-2a")

#svm_rbf_2a <- get_best(tune_svm_rbf_2a, "svm-rbf-2a")

log_2a <- get_best(tune_log_2a, "log-2a")



rf_2b <- get_best(tune_rf_2b, "rf-2b")

bt_2b <- get_best(tune_bt_2b, "bt-2b")

nn_2c <- get_best(tune_nn_2c, "nn-2c")

knn_2c <- get_best(tune_knn_2c, "knn-2c")

mars_2c <- get_best(tune_mars_2c, "mars-2c")

#combine best and runtime
bind_rows(null,
          svm_poly_2a,
          # svm_rbf_2a,
          rf_2b,
          bt_2b,
          log_2a,
          nn_2c,
          knn_2c,
          mars_2c
) %>%
  left_join(runtime) %>%
  knitr::kable()

##----autoplot----
autoplot(tune_rf_2b, metric = "roc_auc")
autoplot(tune_svm_rbf_2a, metric = "roc_auc")
autoplot(tune_bt_2b, metric = "roc_auc")
autoplot(tune_knn_2c, metric = "roc_auc")
autoplot(tune_nn_2c, metric = "roc_auc")
autoplot(tune_mars_2c, metric = "roc_auc")
