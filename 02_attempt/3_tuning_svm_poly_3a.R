# regression ----
# Define and fit svm poly model, recipe 3a ----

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
load(here("recipes/recipe_3a.rda"))

# model specifications ----
svm_poly_spec <-
  svm_poly(
    cost = tune(),
    degree = tune(),
    scale_factor = tune()
  ) %>%
  set_mode("regression") %>%
  set_engine("kernlab")



# define workflows ----
svm_poly_wflow <-
  workflow() %>%
  add_model(svm_poly_spec) %>%
  add_recipe(recipe_3a)

# hyperparameter tuning values ----
svm_poly_params <- hardhat::extract_parameter_set_dials(svm_poly_spec)

rec_params <- hardhat::extract_parameter_set_dials(recipe_3a) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(svm_poly_params, rec_params)

# fit workflow/model ----
tic("svm-poly-3a") # start clock
# tuning code in here

svm_poly_grid <- grid_regular(all_params, levels = c(
  "cost" = 4, 
  "degree" = 3, 
  "scale_factor" = 5,
  "num_comp" = 4))
set.seed(1234)
tune_svm_poly_3a <- svm_poly_wflow %>%
  tune_grid(
    resamples = bnb_log_folds,
    grid = svm_poly_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_poly_3a <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(
  tune_svm_poly_3a,
  tictoc_svm_poly_3a,
  file = here("02_attempt/results/svm_poly_3a.rda")
)
