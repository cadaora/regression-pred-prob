# Regression  ----
# Random forest model recipe 2b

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
rf_spec <- 
  rand_forest(
    mode = "regression",
    trees = 1000,
    min_n = tune(),
    mtry = tune()
  ) |> 
  set_engine("ranger")

# define workflows ----
rf_wflow <- workflow() %>%
  add_model(rf_spec) %>%
  add_recipe(recipe_2b)

# hyperparameter tuning values ----
# check ranges for hyperparameters
hardhat::extract_parameter_set_dials(rf_spec)

# change hyperparameter ranges
rf_params <- hardhat::extract_parameter_set_dials(rf_spec) %>% 
  update(mtry = mtry(c(1, 14)))

# build tuning grid
rf_grid <- grid_regular(rf_params, levels = 5)


# fit workflows/models ----
tic.clearlog() # clear log
tic("rf-2b") # start clock
set.seed(1234)
#fit tuned
tune_rf_2b <- rf_wflow %>% 
  tune_grid(
    bnb_folds, 
    grid = rf_grid, 
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE)
# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf_2b <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(
  tune_rf_2b,
  tictoc_rf_2b,
  file = here("01_attempt/results/rf_2b.rda")
)