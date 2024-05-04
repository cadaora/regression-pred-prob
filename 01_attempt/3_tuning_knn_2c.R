# regression ----
# Knn recipe 2c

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
load(here("recipes/recipe_2c.rda"))
# model specifications ----

knn_spec <- nearest_neighbor(mode = "regression",
                             neighbors = tune()) %>%
  set_engine("kknn")


# define workflows ----
knn_wflow <- workflow() %>%
  add_model(knn_spec) %>%
  add_recipe(recipe_2c)

# hyperparameter tuning values ----
# check ranges for hyperparameters
hardhat::extract_parameter_set_dials(knn_spec)

# change hyperparameter ranges
knn_params <- hardhat::extract_parameter_set_dials(knn_spec)

rec_params <- hardhat::extract_parameter_set_dials(recipe_2c) %>%
  update(
    num_comp = num_comp(range = c(4L, 10L))
  )

all_params <- bind_rows(knn_params, rec_params)

#build grid
knn_grid <- grid_regular(all_params, levels = c(
  "neighbors" = 5,
  "num_comp" = 4))

tic.clearlog() # clear log
tic("knn-2c") # start clock


#set seed
set.seed(1234)
#fit model
tune_knn_2c <- knn_wflow %>%
  tune_grid(
    bnb_folds, 
    grid = knn_grid, 
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(mae)
  )
toc(log = TRUE)
# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_knn_2c <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(
  tune_knn_2c,
  tictoc_knn_2c,
  file = here("01_attempt/results/knn_2c.rda")
)