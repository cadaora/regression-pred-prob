# regression ----
# Single layer neural net tuning, recipe 2c ----

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(tictoc)
library(here)
library(doMC)
# Handle conflicts
tidymodels_prefer()

# parallel processing ----
num_cores <- parallel::detectCores(logical = TRUE)
registerDoMC(cores = num_cores)

# load resamples ----
load(here("data-splitting/bnb_folds.rda"))

# load preprocessing/recipe ----
load(here("recipes/recipe_2c.rda"))

# model specifications ----
nn_model <- mlp(
  mode = "regression", # or regression
  hidden_units = tune(),
  penalty = tune(),
) %>%
  set_engine("nnet", MaxNWts = 100000)

# define workflow ----
nn_2c_wflow <-
  workflow() %>%
  add_model(nn_model) %>%
  add_recipe(recipe_2c)

# hyperparameter tuning values ----
nn_params <- hardhat::extract_parameter_set_dials(nn_model)

rec_params <- hardhat::extract_parameter_set_dials(recipe_2c) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(nn_params, rec_params)

#build grid
nn_2c_grid <- grid_regular(all_params, levels = c(
  "hidden_units" = 5,
  "penalty" = 5,
  "num_comp" = 4
))

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("nn-2c") # start clock

# tuning code in here
set.seed(1234)
tune_nn_2c <- nn_2c_wflow %>%
  tune_grid(
    resamples = bnb_folds,
    grid = nn_2c_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn_2c <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(
  tune_nn_2c,
  tictoc_nn_2c,
  file = here("01_attempt/results/nn_2c.rda")
)
