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
load(here("02_attempt/results/bt_3b.rda"))

load(here("02_attempt/results/svm_poly_3a.rda"))

#load data
load(here("data-splitting/bnb_log_train.rda"))
load(here("data-splitting/bnb_test.rda"))

#finalize workflows

bt_wflow <- tune_bt_3b %>%
  extract_workflow(tune_bt_3b) %>%
  finalize_workflow(select_best(tune_bt_3b, metric = "mae"))


svm_poly_wflow <- tune_svm_poly_3a %>%
  extract_workflow(tune_svm_poly_3a) %>%
  finalize_workflow(select_best(tune_svm_poly_3a, metric = "mae"))


# fit models
set.seed(1323)
bt_fit <- fit(bt_wflow, bnb_log_train)
svm_poly_fit <- fit(svm_poly_wflow, bnb_log_train)

#preds
get_preds <- function(fit) {
  bnb_test %>%
    bind_cols(predict(fit, 
                      bnb_test)) %>%
    select(id, .pred) %>%
    mutate(predicted = 10^as.numeric(.pred),
           .keep = "unused")
}

####----rf predicts----


pred_bt <- get_preds(bt_fit)
pred_svm_poly <- get_preds(svm_poly_fit)


#save results

write.csv(pred_bt, here("submissions/pred_bt_3b.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_svm_poly, here("submissions/pred_svm_poly_3a.csv"), row.names = FALSE, quote = FALSE)
