# Regression ----
# Define and fit logistic model, recipe 2a ----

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
log_spec <- 
  logistic_reg(penalty = tune(),
               mixture = tune()) %>% 
  set_engine("glmnet") %>% 
  set_mode("classification")

# define workflows ----
log_wflow <-
  workflow() %>%
  add_model(log_spec) %>%
  add_recipe(recipe_2a)

# hyperparameter tuning values ----
log_params <- hardhat::extract_parameter_set_dials(log_spec)
rec_params <- hardhat::extract_parameter_set_dials(recipe_2a) %>%
  update(
    num_comp = num_comp(range = c(1L, 10L))
  )

all_params <- bind_rows(log_params, rec_params)

# fit workflow/model ----
tic("log-2a") # start clock
# tuning code in here

log_grid <- grid_regular(all_params, levels = 10)

tune_log_2a <- log_wflow %>%
  tune_grid(
    resamples = bnb_folds,
    grid = log_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(roc_auc)
  )
toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_log_2a <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(
  tune_log_2a,
  tictoc_log_2a,
  file = here("results/log_2a.rda")
)