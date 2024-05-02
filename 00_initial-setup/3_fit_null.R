# Regression ----
# Define and fit baseline model, null. recipe 1

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(discrim)
library(klaR)
library(tictoc)
# handle common conflicts
tidymodels_prefer()

#load recipe
load(here("recipes/recipe_1.rda"))

#load folds
load(here("data-splitting/bnb_folds.rda"))

# model specifications ----
null_spec <- null_model() %>%
  set_engine("parsnip") %>%
  set_mode("regression")


# define workflow ----
null_wflow <- workflow() %>%
  add_model(null_spec) %>%
  add_recipe(recipe_1)


tic("null") # start clock

#fit
null_fit <- null_wflow %>%
  fit_resamples(
    resamples = bnb_folds,
    control = control_resamples(save_workflow = TRUE)
  )
toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_null <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)
# write out results (fitted/trained workflows) ----
save(
  null_fit,
  tictoc_null,
  file = here("01_attempt/results/null_fit.rda")
)

save(
  null_fit,
  tictoc_null,
  file = here("02_attempt/results/null_fit.rda")
)