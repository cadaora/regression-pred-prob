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
load(here("01_attempt/results/bt_2b.rda"))
load(here("01_attempt/results/bt_final.rda"))

load(here("01_attempt/results/en_2a.rda"))

#load data
load(here("data-splitting/bnb_train.rda"))
load(here("data-splitting/bnb_test.rda"))

#finalize workflows
rf_wflow <- tune_rf_2b %>%
  extract_workflow(tune_rf_2b) %>%
  finalize_workflow(select_best(tune_rf_2b, metric = "mae"))

bt_wflow <- tune_bt_2b %>%
  extract_workflow(tune_bt_2b) %>%
  finalize_workflow(select_best(tune_bt_2b, metric = "mae"))

bt_final_wflow <- tune_bt_final %>%
  extract_workflow(tune_bt_final) %>%
  finalize_workflow(select_best(tune_bt_final, metric = "mae"))

knn_wflow <- tune_knn_2b %>%
  extract_workflow(tune_knn_2b) %>%
  finalize_workflow(select_best(tune_knn_2b, metric = "mae"))

svm_rbf_wflow <- tune_svm_rbf_final %>%
  extract_workflow(tune_svm_rbf_final) %>%
  finalize_workflow(select_best(tune_svm_rbf_final, metric = "mae"))

en_wflow <- tune_en_2a %>%
  extract_workflow(tune_en_2a) %>%
  finalize_workflow(select_best(tune_en_2a, metric = "mae"))
# fit models
set.seed(1323)
rf_fit <- fit(rf_wflow, bnb_train)
bt_fit <- fit(bt_wflow, bnb_train)
bt_final_fit <- fit(bt_final_wflow, bnb_train)
knn_fit <- fit(knn_wflow, bnb_train)
svm_rbf_fit <- fit(svm_rbf_wflow, bnb_train)
en_fit <- fit(en_wflow, bnb_train)
#preds
get_preds <- function(fit) {
  bnb_test %>%
    bind_cols(predict(fit, 
                      bnb_test)) %>%
    select(id, .pred) %>%
    mutate(predicted = as.numeric(.pred) - 1,
           .keep = "unused")
}

####----rf predicts----

pred_rf <- get_preds(rf_fit)
pred_bt <- get_preds(bt_fit)
pred_bt_final <- get_preds(bt_final_fit)
pred_knn <- get_preds(knn_fit)
pred_svm_rbf <- get_preds(svm_rbf_fit)
pred_en <- get_preds(en_fit)

#save results
write.csv(pred_rf, here("results/pred_rf.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_bt, here("submissions/pred_bt_2b.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_bt_final, here("submissions/pred_bt_2b_final.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_knn, here("results/pred_knn.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_svm_rbf, here("results/pred_svm_rbf.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_en, here("submissions/pred_en.csv"), row.names = FALSE, quote = FALSE)
