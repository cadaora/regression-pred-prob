# regression ----
# Boosted tree recipe 2b (FINAL)

## load packages ----
library(tidyverse)
library(tidymodels)
library(tictoc)
library(here)
library(doMC)

# handle common conflicts
tidymodels_prefer()

# parallel processing ----
num_cores <- parallel::detectCores(logical = TRUE)
registerDoMC(cores = num_cores)

# load resamples ----
load(here("data-splitting/bnb_folds.rda"))

# load preprocessing/recipe ----
load(here("recipes/recipe_2b.rda"))
# model specifications ----

bt_spec <- boost_tree(mode = "regression",
                      trees = tune(),
                      min_n = tune(),
                      mtry = tune(),
                      learn_rate = tune()) %>%
  set_engine("xgboost")


# define workflows ----
bt_wflow <- workflow() %>%
  add_model(bt_spec) %>%
  add_recipe(recipe_2b)

# hyperparameter tuning values ----
# check ranges for hyperparameters
hardhat::extract_parameter_set_dials(bt_spec)

# change hyperparameter ranges
bt_params <- hardhat::extract_parameter_set_dials(bt_spec) %>%
  update(mtry = mtry(c(10, 15)),
         learn_rate = learn_rate(c(-1.75,-1.05)),
         trees = trees(c(800, 1200)),
         min_n = min_n(c(1L, 2L)))


#build grid
bt_grid <- grid_regular(bt_params, levels = c(
  "mtry" = 6,
  "learn_rate" = 6,
  "trees" = 6,
  "min_n" = 2
))

tic.clearlog() # clear log
tic("bt-final") # start clock


#set seed
set.seed(1234)
#fit model
tune_bt_final <- bt_wflow %>%
  tune_grid(
    bnb_folds, 
    grid = bt_grid, 
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE)
# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_final <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(
  tune_bt_final,
  tictoc_bt_final,
  file = here("01_attempt/results/bt_final.rda")
)
