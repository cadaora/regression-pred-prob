# Regression ----
# Define and fit elastic net model, recipe 2a ----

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
en_spec <- 
  linear_reg(penalty = tune(),
               mixture = tune()) %>% 
  set_engine("glmnet") %>% 
  set_mode("regression")

# define workflows ----
en_wflow <-
  workflow() %>%
  add_model(en_spec) %>%
  add_recipe(recipe_2a)

# hyperparameter tuning values ----
en_params <- hardhat::extract_parameter_set_dials(en_spec)
rec_params <- hardhat::extract_parameter_set_dials(recipe_2a) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(en_params, rec_params)

# fit workflow/model ----
tic("en-2a") # start clock
# tuning code in here

en_grid <- grid_regular(all_params, levels = c(
  "penalty" = 5,
  "mixture" = 5,
  "num_comp" = 4
))
set.seed(1234)
tune_en_2a <- en_wflow %>%
  tune_grid(
    resamples = bnb_folds,
    grid = en_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en_2a <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(
  tune_en_2a,
  tictoc_en_2a,
  file = here("01_attempt/results/en_2a.rda")
)