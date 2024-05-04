# regression ----
# Boosted tree recipe 2b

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
                      min_n = tune(),
                      mtry = tune(),
                      learn_rate = tune(),
                      trees = tune()) %>%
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
  update(mtry = mtry(c(1,14)),
         learn_rate = learn_rate(c(-5,-0.2)),
         trees = trees(c(500, 1000)))


#build grid
bt_grid <- grid_regular(bt_params, levels = 6)

tic.clearlog() # clear log
tic("bt-2b") # start clock


#set seed
set.seed(1234)
#fit model
tune_bt_2b <- bt_wflow %>%
  tune_grid(
    bnb_folds, 
    grid = bt_grid, 
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE)
# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_2b <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(
  tune_bt_2b,
  tictoc_bt_2b,
  file = here("01_attempt/results/bt_2b.rda")
)
