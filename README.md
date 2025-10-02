## Scripts and Workflow

- **Modeling**
  - `src/src.py`: Contains the `SpatialCausalTensorCompletion` class that implements the core methodology.
  - `src/utils.py`: Provides helper functions, including function to generate synthetic simulation data.

- **Simulation Study**
  - `src/sim1.py`: Runs the simulation study.

- **PFAS Data Analysis**
  - `src/pfas_data_analysis_parallel.py`: Runs the `SpatialCausalTensorCompletion` model and competing methods on the PFAS dataset.

## Data
- `src/pfas_data_get_covariates.R`: Collect census data.
  - Census data: https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-data.2020.html
- `src/pfas_data_cleaning.py`: Perform data preprocessing and cleaning.
  - Raw health data: https://chronicdata.cdc.gov/500-Cities-Places/PLACES-Local-Data-for-Better-Health-Census-Tract-D/4ai3-zynv/about_data
  - Raw PFAS data: https://echo.epa.gov/trends/pfas-tools
  - Public water system boundary: https://www.epa.gov/ground-water-and-drinking-water/community-water-system-service-area-boundaries
- `data/pfas_all.pkl`: Contains processed census covariates, PFAS exposure, health outcomes, and geometries.  

| Source                                | Variable                      | Description                                                                    |
|---------------------------------------| ----------------------------- |--------------------------------------------------------------------------------|
| `data/pfas_all.pkl`, `data['Z']`      | density                       | Population density.                                                            |
|                                       | median_home_value             | Median home value.                                                             |
|                                       | pct_hispanic_or_latino        | % of population that is Hispanic or Latino.                                    |
|                                       | pct_foreign_born              | % of population that is foreign-born.                                          |
|                                       | median_income                 | Median household income.                                                       |
|                                       | pct_bachelor_or_higher        | % with bachelor’s degree or higher.                                            |
|                                       | pct_male_over_65              | % male aged ≥65.                                                               |
|                                       | pct_female_over_65            | % female aged ≥65.                                                             |
|                                       | pct_over_65                   | pct_male_over_65 + pct_female_over_65                                          |
|                                       | pct_health_insurance_19_to_34 | % with health insurance, age 19–34.                                            |
|                                       | pct_health_insurance_35_to_64 | % with health insurance, age 35–64.                                            |
|                                       | pct_health_insurance          | pct_health_insurance_19_to_34 + pct_health_insurance_35_to_64                  |
|                                       | pct_employed_agriculture      | % employed in agriculture/forestry/fishing/hunting.                            |
|                                       | pct_employed_construction     | % employed in construction.                                                    |
|                                       | pct_employed_manufacturing    | % employed in manufacturing.                                                   |
|                                       | pct_employed_wholesale        | % employed in wholesale trade.                                                 |
|                                       | pct_employed_retail           | % employed in retail trade.                                                    |
|                                       | pct_employed_transportation   | % employed in transportation/warehousing.                                      |
|                                       | pct_employed_information      | % employed in information.                                                     |
|                                       | pct_employed_finance          | % employed in finance/insurance/real estate.                                   |
|                                       | pct_employed_professional     | % employed in professional/scientific/management/administrative.               |
|                                       | pct_employed_education        | % employed in educational services/health care/social assistance.              |
|                                       | pct_employed_arts             | % employed in arts/entertainment/recreation/accommodation/food.                |
|                                       | pct_employed_other_services   | % employed in other services.                                                  |
|                                       | pct_employed_public_administration | % employed in public administration.                                           |
| `data/pfas_all.pkl`, `data['Y']`      | ARTHRITIS                     | prevalence rate of arthritis.                                  |
|                                       | CANCER                        | prevalence rate of cancer.                                     |
|                                       | CASTHMA                       | prevalence rate of current asthma.                             |
|                                       | CHD                           | prevalence rate of coronary heart disease.                     |
|                                       | COPD                          | prevalence rate of COPD.                                       |
|                                       | DIABETES                      | prevalence rate of diabetes.                                   |
|                                       | KIDNEY                        | prevalence rate of chronic kidney disease.                     |
|                                       | OBESITY                       | prevalence rate of obesity.                                    |
|                                       | STROKE                        | prevalence rate of stroke.                                     |
|                                       | MHLTH                         | prevalence rate of poor mental health.                         |
|                                       | HIGHCHOL                      | prevalence rate of high cholesterol.                           |
|                                       | BPHIGH                        | prevalence rate of high blood pressure.                        |
|                                       | TEETHLOST                     | prevalence rate of teeth lost.                                 |
| `data/pfas_all.pkl`, `data['A']`      | trt_PFOA                      | Exposure indicator for PFOA group.                                             |
|                                       | trt_PFOS                      | Exposure indicator for PFOS group.                                             |
| `data/pfas_all.pkl`, `data['coords']` | coords                        | Spatial coordinates.                                                           |