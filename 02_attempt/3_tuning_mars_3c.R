# regression ----
# mars tuning, recipe 3c ----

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
mars_spec <- mars(
  num_terms = tune(),
  prod_degree = tune(),
) %>%
  set_mode("regression") %>%
  set_engine("earth")

# define workflow ----
mars_wflow <-
  workflow() %>%
  add_model(mars_spec) %>%
  add_recipe(recipe_3c)

# hyperparameter tuning values ----
mars_params <- hardhat::extract_parameter_set_dials(mars_spec) %>%
  update(
    num_terms = num_terms(range = c(1L, 10L))
  )

rec_params <- hardhat::extract_parameter_set_dials(recipe_3c) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(mars_params, rec_params)

#build grid
mars_grid <- grid_regular(all_params, levels = c(
  "num_terms" = 5, 
  "prod_degree" = 2, 
  "num_comp" = 4))

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("mars-3c") # start clock

# tuning code in here
set.seed(1234)
tune_mars_3c <- mars_wflow %>%
  tune_grid(
    resamples = bnb_log_folds,
    grid = mars_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_mars_3c <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(
  tune_mars_3c,
  tictoc_mars_3c,
  file = here("02_attempt/results/mars_3c.rda")
)