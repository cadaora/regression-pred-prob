# Classification ----
# Predict values for test set using final models

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)
library(gmp)

# Handle conflicts
tidymodels_prefer()

# load models
load(here("results/rf_2b.rda"))
load(here("results/bt_final.rda"))
load(here("results/svm_rbf_final.rda"))

#load data
load(here("data-splitting/bnb_train.rda"))
load(here("data-splitting/bnb_test.rda"))

#finalize workflows
rf_wflow <- tune_rf_2b %>%
  extract_workflow(tune_rf_2b) %>%
  finalize_workflow(select_best(tune_rf_2b, metric = "roc_auc"))

bt_wflow <- tune_bt_final %>%
  extract_workflow(tune_bt_final) %>%
  finalize_workflow(select_best(tune_bt_final, metric = "roc_auc"))

knn_wflow <- tune_knn_2b %>%
  extract_workflow(tune_knn_2b) %>%
  finalize_workflow(select_best(tune_knn_2b, metric = "roc_auc"))

svm_rbf_wflow <- tune_svm_rbf_final %>%
  extract_workflow(tune_svm_rbf_final) %>%
  finalize_workflow(select_best(tune_svm_rbf_final, metric = "roc_auc"))

svm_poly_wflow <- tune_svm_poly_2a %>%
  extract_workflow(tune_svm_poly_2a) %>%
  finalize_workflow(select_best(tune_svm_poly_2a, metric = "roc_auc"))
# fit models
set.seed(1323)
rf_fit <- fit(rf_wflow, bnb_train)
bt_fit <- fit(bt_wflow, bnb_train)
knn_fit <- fit(knn_wflow, bnb_train)
svm_rbf_fit <- fit(svm_rbf_wflow, bnb_train)
svm_poly_fit <- fit(svm_poly_wflow, bnb_train)
#preds
get_preds <- function(fit) {
  bnb_test %>%
    bind_cols(predict(fit, 
                      bnb_test)) %>%
    select(id, .pred_class) %>%
    mutate(predicted = as.numeric(.pred_class) - 1,
           .keep = "unused")
}

####----rf predicts----

pred_rf <- get_preds(rf_fit)
pred_bt <- get_preds(bt_fit)
pred_knn <- get_preds(knn_fit)
pred_svm_rbf <- get_preds(svm_rbf_fit)
pred_svm_poly <- get_preds(svm_poly_fit)
#save results
write.csv(pred_rf, here("results/pred_rf.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_bt, here("results/pred_bt.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_knn, here("results/pred_knn.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_svm_rbf, here("results/pred_svm_rbf.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_svm_poly, here("results/pred_svm_poly.csv"), row.names = FALSE, quote = FALSE)
