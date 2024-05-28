# Regression Prediction ----
# Initial data checks & data splitting

# Load package(s)
library(tidymodels)
library(tidyverse)
library(here)

# handle common conflicts
tidymodels_prefer()

## load data
bnb_train <- read_csv(here("data/train_regression.csv"))  %>%
                        select(!id) %>%
                        bind_cols(read_csv(here("data/train_regression.csv"), col_types = cols_only(id = col_character())))
                                  
bnb_test <- read_csv(here("data/test_regression.csv")) %>%
  select(!id) %>%
  bind_cols(read_csv(here("data/test_regression.csv"), col_types = cols_only(id = col_character())))

#all in dollars?
bnb_train %>%
  mutate(dollarsign = grepl("$", price)) %>%
  group_by(dollarsign) %>%
  summarize(count = n())

#mutate data
bnb_train <- bnb_train |>
#convert some characters to numeric
  mutate(host_response_rate = parse_number(host_response_rate),
         host_acceptance_rate = parse_number(host_acceptance_rate),
         price = parse_number(price),
         #split bathroom text into 2 logical, 1 numeric var
         bath_is_private = grepl("private", bathrooms_text),
         bath_is_shared = grepl("shared", bathrooms_text),
         bathrooms_text = ifelse(grepl("half", bathrooms_text, ignore.case = TRUE), .5, bathrooms_text),
         bath_num = parse_number(bathrooms_text),
         #order factor
         host_response_time = factor(host_response_time, order = TRUE, levels = c(
           "within an hour",
           "within a few hours",
           "within a day",
           "a few days or more"
         )), 
         #convert remaining character vars to factors        
         across(where(is.character), as.factor),
         #convert remaining character vars to factors        
         across(where(is.logical), as.factor)) %>%
  separate_wider_delim(host_location,
                       delim = ",", names = c("city", "region"),
                       too_few = "align_end") %>%
  #remove bathrooms_text and city
  select(-bathrooms_text, -city) %>%
  mutate(region = factor(region))

bnb_test <- bnb_test  |>
  #convert some characters to numeric
  mutate(host_response_rate = parse_number(host_response_rate),
         host_acceptance_rate = parse_number(host_acceptance_rate),
         #split bathroom text into 2 logical, 1 numeric var
         bath_is_private = grepl("private", bathrooms_text),
         bath_is_shared = grepl("shared", bathrooms_text),
         bathrooms_text = ifelse(grepl("half", bathrooms_text, ignore.case = TRUE), .5, bathrooms_text),
         bath_num = parse_number(bathrooms_text),
         #order factor
         host_response_time = factor(host_response_time, order = TRUE, levels = c(
           "within an hour",
           "within a few hours",
           "within a day",
           "a few days or more"
         )), 
         #convert remaining character vars to factors        
         across(where(is.character), as.factor),
         #convert remaining character vars to factors        
         across(where(is.logical), as.factor)) %>%
  separate_wider_delim(host_location,
                       delim = ",", names = c("city", "region"),
                       too_few = "align_end") %>%
  #remove bathrooms_text and city
  select(-bathrooms_text, -city) %>%
  mutate(region = factor(region))


##----Data quality check ----

##----tbl-miss----
naniar::miss_var_summary(bnb_train) %>%
  filter(pct_miss>0) %>%
  knitr::kable()

##----skim----
skimr::skim_without_charts(bnb_train)



##----fig-price----
ggplot(bnb_train, aes(price)) +
  geom_density()
##----fig-price-log----
ggplot(bnb_train, aes(log10(price))) +
  geom_density()

##----remove outlier and add log10 price----
bnb_train <- bnb_train %>%
  filter(price < 50000)

bnb_log_train <- bnb_train %>%
  mutate(log10_price = log10(price), .keep = "unused") 

  
#review scores missing significance
bnb_log_train %>%
  mutate(missing_review = is.na(review_scores_cleanliness)) %>%
  ggplot(aes(log10_price)) + 
  geom_density() +
  facet_wrap(~ missing_review)

# Initial split & resamples ----

# resamples: v-fold
set.seed(1234)
bnb_folds <- bnb_train |>
  vfold_cv(v = 10, repeats = 5, strata = price)

bnb_log_folds <- bnb_log_train |>
  vfold_cv(v = 10, repeats = 5, strata = log10_price)

# save datasets
save(
  bnb_train,
  file = here("data-splitting/bnb_train.rda")
  )

save(
  bnb_test,
  file = here("data-splitting/bnb_test.rda")
  )

save(
  bnb_folds,
  file = here("data-splitting/bnb_folds.rda")
  )

# save log datasets
save(
  bnb_log_train,
  file = here("data-splitting/bnb_log_train.rda")
)

save(
  bnb_log_folds,
  file = here("data-splitting/bnb_log_folds.rda")
)