# Regression ----
# Define and fit linear model, recipe 2 baseline ----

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
load(here("recipes/recipe_2_base.rda"))

# model specifications ----
lm_spec <- 
  linear_reg() |> 
  set_engine("lm") |> 
  set_mode("regression") 

# define workflows ----
lm_wflow <-
  workflow() %>%
  add_model(lm_spec) %>%
  add_recipe(recipe_2_base)

# fit workflow/model ----
tic("lm-2-base") # start clock
# tuning code in here
set.seed(1234)
lm_fit_2 <- lm_wflow %>%
  fit_resamples(
    resamples = bnb_folds,
    control = control_resamples(save_workflow = TRUE),
    metrics = metric_set(mae)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_lm_2_base <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(
  lm_fit_2,
  tictoc_lm_2_base,
  file = here("01_attempt/results/lm_2_base.rda")
)