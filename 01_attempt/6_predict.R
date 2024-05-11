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


#load data
load(here("data-splitting/bnb_train.rda"))
load(here("data-splitting/bnb_test.rda"))

#finalize workflows


bt_wflow <- tune_bt_2b %>%
  extract_workflow(tune_bt_2b) %>%
  finalize_workflow(select_best(tune_bt_2b, metric = "mae"))

bt_final_wflow <- tune_bt_final %>%
  extract_workflow(tune_bt_final) %>%
  finalize_workflow(select_best(tune_bt_final, metric = "mae"))


# fit models
set.seed(1323)
bt_fit <- fit(bt_wflow, bnb_train)
bt_final_fit <- fit(bt_final_wflow, bnb_train)

#preds
get_preds <- function(fit) {
  bnb_test %>%
    bind_cols(predict(fit, 
                      bnb_test)) %>%
    select(id, .pred) %>%
    mutate(predicted = as.numeric(.pred),
           .keep = "unused")
}

####---- predicts----

pred_bt <- get_preds(bt_fit)
pred_bt_final <- get_preds(bt_final_fit)


#save results

write.csv(pred_bt, here("submissions/pred_bt_2b.csv"), row.names = FALSE, quote = FALSE)
write.csv(pred_bt_final, here("submissions/pred_bt_2b_final.csv"), row.names = FALSE, quote = FALSE)
