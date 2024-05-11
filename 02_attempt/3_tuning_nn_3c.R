# regression ----
# Single layer neural net tuning, recipe 3c ----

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
load(here("data-splitting/bnb_log_folds.rda"))

# load preprocessing/recipe ----
load(here("recipes/recipe_3c.rda"))

# model specifications ----
nn_model <- mlp(
  mode = "regression", # or regression
  hidden_units = tune(),
  penalty = tune(),
) %>%
  set_engine("nnet", MaxNWts = 100000)

# define workflow ----
nn_3c_wflow <-
  workflow() %>%
  add_model(nn_model) %>%
  add_recipe(recipe_3c)

# hyperparameter tuning values ----
nn_params <- hardhat::extract_parameter_set_dials(nn_model)

rec_params <- hardhat::extract_parameter_set_dials(recipe_3c) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(nn_params, rec_params)

#build grid
nn_3c_grid <- grid_regular(all_params, levels = c(
  "hidden_units" = 5,
  "penalty" = 5,
  "num_comp" = 4
))

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("nn-3c") # start clock

# tuning code in here
set.seed(1234)
tune_nn_3c <- nn_3c_wflow %>%
  tune_grid(
    resamples = bnb_log_folds,
    grid = nn_3c_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn_3c <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(
  tune_nn_3c,
  tictoc_nn_3c,
  file = here("02_attempt/results/nn_3c.rda")
)
