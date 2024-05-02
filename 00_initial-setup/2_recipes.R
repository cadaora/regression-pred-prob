# Regression ----
# Setup preprocessing/recipes/feature engineering

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)
library(bestNormalize)

# handle common conflicts
tidymodels_prefer()

# load training data ----
load(here("data-splitting/bnb_train.rda"))

###############################################################################
# Recipe Baseline 2: Baseline
###############################################################################
recipe_2_base <-  recipe(price ~., data = bnb_train) %>%
  step_rm(log10_price) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# recipe_2_base %>% 
#   prep() %>%
#   bake(new_data = NULL) %>%
#   glimpse()

###############################################################################
# Recipe Baseline3: Baseline
###############################################################################
recipe_3_base <-  recipe(log10_price ~., data = bnb_train) %>%
  step_rm(price) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# recipe_3_base %>% 
#   prep() %>%
#   bake(new_data = NULL) %>%
#   glimpse()

###############################################################################
#Recipe 2a: Parametric Unknown factors, median numerics
###############################################################################
##----2a---- 
recipe_2a <-  recipe(price ~., data = bnb_train) %>%
  step_rm(log10_price) %>%
  step_zv(all_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_ordinalscore(host_response_time) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_YeoJohnson(longitude, latitude) %>%
  step_interact(terms = ~ longitude*latitude) %>%
  step_interact(~starts_with("bath_is"):bath_num) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())  %>%
  step_pca(all_numeric_predictors(), num_comp = tune())

##----end----
# recipe_2a %>%
#   prep() %>%
#   bake(new_data = NULL) %>%
#   View()




###############################################################################
# Recipe 2b: Tree-based Unknown factors, median numerics
###############################################################################

recipe_2b <-  recipe(price ~., data = bnb_train) %>%
  step_rm(log10_price) %>%
  step_zv(all_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_ordinalscore(host_response_time) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_YeoJohnson(longitude, latitude) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# recipe_2b %>%
#   prep() %>%
#   bake(new_data = NULL) %>%
#   glimpse()


###############################################################################
#Recipe 2c: Non-Parametric (not tree based) Unknown factors, median numerics
###############################################################################
##----2c---- 
recipe_2c <-  recipe(price ~., data = bnb_train) %>%
  step_rm(log10_price) %>%
  step_zv(all_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_ordinalscore(host_response_time) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_YeoJohnson(longitude, latitude) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_pca(all_numeric_predictors(), num_comp = tune())

# recipe_2c %>%
#   prep() %>%
#   bake(new_data = NULL) %>%
#   glimpse()

###############################################################################
#Recipe 3a: Parametric Unknown factors, median numerics log10_price
###############################################################################
##----3a---- 
recipe_3a <-  recipe(log10_price ~., data = bnb_train) %>%
  step_rm(price) %>%
  step_zv(all_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_ordinalscore(host_response_time) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_YeoJohnson(longitude, latitude) %>%
  step_interact(terms = ~ longitude*latitude) %>%
  step_interact(~starts_with("bath_is"):bath_num) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())  %>%
  step_pca(all_numeric_predictors(), num_comp = tune())

##----end----
# recipe_3a %>%
#   prep() %>%
#   bake(new_data = NULL) %>%
#   View()




###############################################################################
# Recipe 3b: Tree-based Unknown factors, median numerics log10_price
###############################################################################

recipe_3b <-  recipe(log10_price ~., data = bnb_train) %>%
  step_rm(price) %>%
  step_zv(all_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_ordinalscore(host_response_time) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_YeoJohnson(longitude, latitude) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# recipe_3b %>%
#   prep() %>%
#   bake(new_data = NULL) %>%
#   glimpse()


###############################################################################
#Recipe 3c: Non-Parametric (not tree based) Unknown factors, median numerics log10_price
###############################################################################
##----3c---- 
recipe_3c <-  recipe(log10_price ~., data = bnb_train) %>%
  step_rm(price) %>%
  step_zv(all_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  update_role(id, new_role = "id") %>%
  step_date(all_date_predictors(), keep_original_cols = FALSE) %>%
  step_ordinalscore(host_response_time) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_YeoJohnson(longitude, latitude) %>%
  step_nzv(all_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_pca(all_numeric_predictors(), num_comp = tune())

# recipe_3c %>%
#   prep() %>%
#   bake(new_data = NULL) %>%
#   glimpse()

##----end----
save(recipe_2_base,
     file = here("recipes/recipe_2_base.rda"))
save(recipe_3_base,
     file = here("recipes/recipe_3_base.rda"))

save(recipe_2a,
     file = here("recipes/recipe_2a.rda"))
save(recipe_2b,
     file = here("recipes/recipe_2b.rda"))
save(recipe_2c,
     file = here("recipes/recipe_2c.rda"))
save(recipe_3a,
     file = here("recipes/recipe_3a.rda"))
save(recipe_3b,
     file = here("recipes/recipe_3b.rda"))
save(recipe_3c,
     file = here("recipes/recipe_3c.rda"))
