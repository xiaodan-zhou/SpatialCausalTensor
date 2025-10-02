
library(tidyverse)
library(ggplot2)
library(xtable)
library(dplyr)
library(tidyr)
library(tidycensus)
library(sf)

## Get census_api_key from https://api.census.gov/data/create_success.html
## Set Census API key
api_key = ""
census_api_key(api_key, install = TRUE, overwrite = TRUE)
readRenviron("~/.Renviron")

######################################################################################### 
variables_selected <- c(
  ## Population Variables
  "B01001_020", # Male
  "B01001_026", # Female 
  paste0("B01001_0", 20:25), # sum to be Age >= 65, Male
  paste0("B01001_0", 44:49), # sum to be Age >= 65, Female
  "B01003_001", # Total Population

  "B18101_001", # Population Living with a Disability  
  "B21001_001", # Veteran
  paste0("B15003_0", 22:25), # sum to Population with Bachelor's Degree or Higher
  "B25003_002", # Population Living in Owner Occupied Housing
  "B25003_003", # Population Living in Renter Occupied Housing
  
  ## Race Variables
  "B02001_002", # Race, White
  "B02001_003", # Race, Black or African American
  "B02001_004", # Race, American Indian and Alaska Native
  "B02001_005", # Race, Asian
  "B02001_006", # Race, Native Hawaiian and Other Pacific Islander
  "B02001_007", # Race, Some Other Race
  "B02001_008", # Race, Two or More Races
  "B03003_003", # Hispanic or Latino
  "B05002_013", # Foreign Born
  
  "B01002_001", # Median Age float 
  "B25035_001", # Median Age of Home
  
  "B19013_001", # Median Annual Income
  "B19083_001", # GINI Index of Income Inequality float 

  "B22003_002", # Households Receiving Food Stamps/SNAP
  
  "B23025_005", # Unemployment Rate
  
  ## $ 
  "B25064_001", # Median Monthly Rent
  "B25077_001", # Median Home Value
  
  "B27010_017", # No Health Insurance, Age < 19 
  "B27010_033", # Health Insurance,  Age 19 ~ 34 
  "B27010_050", # Health Insurance,  Age 35 ~ 64
  "B27010_066", # Health Insurance, Age 65+
  
  # Employed by industry 
  paste0("C24050_00", 2:9), 
  paste0("C24050_0", 10:14)
)

## Load Variables that Exists in Survey 
variables <- load_variables(2020, "acs5", cache = TRUE)
head(variables)
variables_overlap <- variables %>% filter(name %in% variables_seleted)

## Get Full List of Variables and Descriptions
variables <- load_variables(2020, "acs5", cache = TRUE)
variables <- variables %>% mutate(label_clean = gsub(":|!", "  ", label)) ## ":|!"
# write.csv(variables, "/Users/mac/Desktop/acs5_variables_2020.csv", row.names = FALSE)

## Search for Specific Topics
# Example: Search for variables related to "median age"
# variables %>% filter(grepl("median age", label, ignore.case = TRUE))
# Example: Search for variables related to "housing"
# variables %>% filter(grepl("housing", label, ignore.case = TRUE))

######################################################################################### 
state_fips_codes <- unique(fips_codes$state)[!is.na(unique(fips_codes$state))] 
all_states_data <- list()

for (state_fips in state_fips_codes) {
  message(paste("Processing state FIPS:", state_fips))
  
  tryCatch({
    state_data <- get_acs(
      geography = "tract",
      variables = variables_selected,
      state = state_fips,
      year = 2020,
      survey = "acs5",
      geometry = TRUE, 
      output = "wide"   # Wide format for easier merging
    )
    
    all_states_data[[state_fips]] <- state_data
    
  }, error = function(e) {
    message(paste("Error fetching data for state FIPS:", state_fips, "->", e$message))
  })
}

combined_data <- do.call(rbind, all_states_data)

geojson_output <- combined_data
csv_output <- st_drop_geometry(combined_data)

geojson_path <- "data/acs_2020_all_states_with_geometry.geojson"
csv_path <- "data/acs_all_2020_states_without_geometry.csv"

st_write(geojson_output, geojson_path, driver = "GeoJSON", delete_dsn = TRUE)
write.csv(csv_output, csv_path, row.names = FALSE)

######################################################################################### 
######################################################################################### 
data <- combined_data

data <- data %>% select(-ends_with("M"))
colnames(data)[3:58] <- gsub("E$", "", colnames(data)[3:58])
original_col <- colnames(data)[3:58]

data <- data %>%
  mutate(
    male_over_65 = rowSums(across(all_of(paste0("B01001_0", 20:25)))),
    female_over_65 = rowSums(across(all_of(paste0("B01001_0", 44:49)))),
    bachelor_or_higher = rowSums(across(all_of(paste0("B15003_0", 22:25))))
  )

data <- data %>%
  rename(
    male = B01001_020,
    female = B01001_026,
    total_population = B01003_001,
    disability_population = B18101_001,
    veteran_population = B21001_001,
    population_owner_occupied_housing = B25003_002,
    population_renter_occupied_housing = B25003_003,
    race_white = B02001_002,
    race_black = B02001_003,
    race_native_american = B02001_004,
    race_asian = B02001_005,
    race_native_hawaiian = B02001_006,
    race_other = B02001_007,
    race_two_or_more = B02001_008,
    hispanic_or_latino = B03003_003,
    foreign_born = B05002_013
  )

percentage_vars <- c(
  "male", "female", "male_over_65", "female_over_65", 
  "disability_population", "veteran_population", "bachelor_or_higher", 
  "population_owner_occupied_housing", "population_renter_occupied_housing", 
  "race_white", "race_black", "race_native_american", "race_asian", 
  "race_native_hawaiian", "race_other", "race_two_or_more", 
  "hispanic_or_latino", "foreign_born"
)

data <- data %>%
  mutate(across(
    .cols = all_of(percentage_vars),
    .fns = ~ (. / total_population) * 100,
    .names = "pct_{.col}"
  ))

data <- data %>%
  rename(
    median_age = B01002_001,
    median_age_home = B25035_001,
    median_income = B19013_001,
    gini_index = B19083_001,
    households_food_stamps = B22003_002,
    unemployment_rate = B23025_005,
    median_rent = B25064_001,
    median_home_value = B25077_001
  )

data <- data %>%
  mutate(
    pct_no_health_insurance_under_19 = B27010_017 / total_population * 100,
    pct_health_insurance_19_to_34 = B27010_033 / total_population * 100,
    pct_health_insurance_35_to_64 = B27010_050 / total_population * 100,
    pct_health_insurance_65_plus = B27010_066 / total_population * 100
  )

employment_vars <- c(paste0("C24050_00", 2:9), paste0("C24050_0", 10:14))
employment_var_names <- c(
  "employed_agriculture",
  "employed_construction",
  "employed_manufacturing",
  "employed_wholesale", 
  "employed_retail",
  "employed_transportation",
  "employed_information",
  "employed_finance",
  "employed_professional",
  "employed_education",
  "employed_arts",
  "employed_other_services",
  "employed_public_administration"
)

data <- data %>%
  mutate(across(
    .cols = all_of(employment_vars),
    .fns = ~ . / total_population * 100,
    .names = "pct_{.col}"
  ))

for (i in seq_along(employment_var_names)) {
  colnames(data)[colnames(data) == paste0("pct_",employment_vars[i])] <- paste0("pct_", employment_var_names[i])
}

data <- data %>% select(-all_of(intersect(c(original_col, percentage_vars, employment_var_names), 
                                          colnames(data))))
colnames(data)

geojson_output <- data
csv_output <- st_drop_geometry(data)

geojson_path <- "/data/acs_2020_all_states_with_geometry_cleaned.geojson"
csv_path <- "/data/acs_all_2020_states_without_geometry_cleaned.csv"

st_write(geojson_output, geojson_path, driver = "GeoJSON", delete_dsn = TRUE)
write.csv(csv_output, csv_path, row.names = FALSE)

######################################################################################### 

csv_path <- "data/combined_mrl.csv"
dt <- read_csv(csv_path)

## Create a combined group label for treatments
dt <- dt %>% mutate(trt_combo = paste0(trt_PFOA, "-", trt_PFOS))

health_cols <- c("ARTHRITIS", "CANCER", "CASTHMA", "CHD", "COPD", "DIABETES", "KIDNEY", 
                 "OBESITY", "STROKE", "MHLTH", "HIGHCHOL", "BPHIGH", "TEETHLOST")

summary_tbl <- dt %>%
  pivot_longer(
    cols = all_of(health_cols), 
    names_to = "disease",  
    values_to = "value"  
  ) %>%
  group_by(trt_combo, disease) %>%
  summarise(
    mean = mean(value ),
    sd   = sd(value)
    ) %>% 
  mutate(
    value = sprintf("%.2f (%.2f)", mean, sd)
    ) %>%
  select(trt_combo, disease, value) %>%
  ungroup() %>% 
  pivot_wider(
    names_from = disease,
    values_from = value
  ) %>% 
  t() %>% 
  as.data.frame() 

xtable(summary_tbl)

table(dt$trt_combo)

round(table(dt$trt_combo) / nrow(dt) * 100, 1)







