# regression ----
# Define and fit svm radial model, recipe 2a ----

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
load(here("recipes/recipe_2a.rda"))

# model specifications ----
svm_rbf_spec <-
  svm_rbf(
    cost = tune(),
    rbf_sigma = tune()
  ) %>%
  set_mode("regression") %>%
  set_engine("kernlab")

# define workflows ----
svm_rbf_wflow <-
  workflow() %>%
  add_model(svm_rbf_spec) %>%
  add_recipe(recipe_2a)

# hyperparameter tuning values ----
svm_rbf_params <- hardhat::extract_parameter_set_dials(svm_rbf_spec)
rec_params <- hardhat::extract_parameter_set_dials(recipe_2a) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(svm_rbf_params, rec_params)

# fit workflow/model ----
tic("svm-rbf-2a") # start clock
# tuning code in here

svm_rbf_grid <- grid_regular(all_params, levels = c(
  "cost" = 4, 
  "rbf_sigma" = 5,
  "num_comp" = 4))
set.seed(1234)
tune_svm_rbf_2a <- svm_rbf_wflow %>%
  tune_grid(
    resamples = bnb_folds,
    grid = svm_rbf_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_rbf_2a <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(
  tune_svm_rbf_2a,
  tictoc_svm_rbf_2a,
  file = here("01_attempt/results/svm_rbf_2a.rda")
)