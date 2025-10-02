import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import seaborn as sns
import os
import pickle
from sklearn.neighbors import kneighbors_graph
import numpy as np
from shapely.geometry import Point

def describe(dt):
    for column in dt.columns:
        print(f"--- Summary for Column: {column} ---")

        if pd.api.types.is_numeric_dtype(dt[column]):
            ## Numeric summary
            print(f"Type: Numeric")
            print(f"Min: {dt[column].min()}")
            print(f"Max: {dt[column].max()}")
            print(f"Mean: {dt[column].mean()}")
            print(f"Std Dev: {dt[column].std()}")
            print(f"Sum: {dt[column].sum()}")
            print(f"Count of Missing: {sum(dt[column].isna())}")
        elif pd.api.types.is_string_dtype(dt[column]):
            ## String summary
            print(f"Type: String")
            unique_values = dt[column].nunique()
            most_common_value = dt[column].mode()[0]
            most_common_count = dt[column].value_counts().iloc[0]
            print(f"Unique Values: {unique_values}")
            print(f"Most Common Value: {most_common_value}")
            print(f"Frequency of Most Common Value: {most_common_count}")
            print(f"Count of Missing: {sum(dt[column].isna())}")
        else:
            print(f"Type: Other/Unknown")
        print()
    return

outpath = 'data/'

########################################################################################################################
## https://chronicdata.cdc.gov/500-Cities-Places/PLACES-Local-Data-for-Better-Health-Census-Tract-D/4ai3-zynv/about_data
## this is the health data from CDC
########################################################################################################################
health = pd.read_csv(outpath + 'PLACES__Local_Data_for_Better_Health__Census_Tract_Data_2020_release_20241121.csv')

health['GEOID'] = health['LocationName'].astype(int)
health = health.sort_values(by=['GEOID'])
health['CountyFIPS'] = health['CountyFIPS'].astype(int)
health['StateFIPS'] = health['CountyFIPS'].apply(lambda x: int(str(x)[:2]) if x >= 10000 else int(str(x)[:1]))
health['StateFIPS'] = health['StateFIPS'].astype(str).str.zfill(2)

state_mapping = health[['StateAbbr', 'StateFIPS']].drop_duplicates()
state_abbr_to_fips = dict(zip(state_mapping['StateAbbr'], state_mapping['StateFIPS']))

location_name_counts = health.groupby('GEOID').size().reset_index(name='Count')

health['geometry'] = health['Geolocation'].apply(lambda x: Point(float(x.split(' ')[1][1:]), float(x.split(' ')[2][:-1])))

##### summary
print(health[['CountyFIPS', 'StateFIPS']].head())
print(health[['CountyFIPS', 'StateFIPS']].tail())
print(health[['CountyFIPS', 'StateFIPS']].head())
print(health[['CountyFIPS', 'StateFIPS']].tail())
print(state_abbr_to_fips)

print(health.shape)
print(health['MeasureId'].unique())
print(len(health['MeasureId'].unique()))
print(len(health['CountyFIPS'].unique())) # County FIPS code
print(len(health['GEOID'].unique())) # Tract FIPS code

print(min(location_name_counts.Count), max(location_name_counts.Count))
print(location_name_counts.shape)

health_wide = health.pivot_table(index=['GEOID'], columns='MeasureId', values='Data_Value', fill_value=None)
health_wide.reset_index(inplace=True)
print(health_wide.shape)





########################################################################################################################
## /Users/mac/Documents/GitHub/Spatial_Causal_Tensor/data/EPA_CWS_V1/EPA_CWS_V1.shp
## get geometry of PWSID
########################################################################################################################
cws = gpd.read_file(os.getcwd() + '/data/EPA_CWS_V1/EPA_CWS_V1.shp')
cws = cws.to_crs(epsg=5070) # 4326 gives lat long, 5070 for area
cws['density'] = cws['Population'] / cws['Shape__Are']

print(cws['PWSID'].nunique())


########################################################################################################################
## /Users/mac/Documents/GitHub/Spatial_Causal_Tensor/data/EPA_CWS_V1/EPA_CWS_V1.shp
## get PFAS data by PWSID
## https://www.epa.gov/dwucmr/fifth-unregulated-contaminant-monitoring-rule-data-finder#data-finder
## 1 ug/L = 1000 ppt
########################################################################################################################
ucmr5 = pd.read_csv(os.getcwd() + '/data/12273e40-4156-4ce1-89e6-48878e9fa300.csv')

ucmr5.columns = ucmr5.columns.str.replace(' ', '_')
ucmr5.rename(columns={'Result_(µg/L)': 'Result'}, inplace=True)  ## < MRL
ucmr5['Result'] = ucmr5['Result'].apply(lambda x: 0 if x == '< MRL' else float(x))
ucmr5['uniqueID'] = range(ucmr5.shape[0])

## drop constant column
ucmr5 = ucmr5.loc[:, ucmr5.apply(pd.Series.nunique) != 1]
ucmr5.reset_index(inplace=True)

ucmr5_info = ucmr5[['PWS_ID', 'PWS_Size', 'Facility_Water_Type']].drop_duplicates('PWS_ID')
ucmr5 = ucmr5[['PWS_ID', 'Contaminant', 'Result']]

ucmr5_wide = ucmr5.pivot_table(index=['PWS_ID'], columns='Contaminant', values='Result', fill_value=None)

ucmr5_wide = cws[['PWSID', 'State', 'geometry', 'density']].merge(ucmr5_wide, left_on='PWSID', right_on='PWS_ID', how='inner')
ucmr5_wide = ucmr5_wide.merge(ucmr5_info, left_on='PWSID', right_on='PWS_ID', how='left')




########################################################################################################################
## tract map to get lat/long for the health data by GEOID
## put health data and PFAS data together
##   health data is point with GEOID, smaller regions
##   PFAS data is polygon with PWSID, larger regions
## operated state by state
##
## census data https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-data.2020.html#list-tab-1656998034
##
########################################################################################################################
geojson_path = os.getcwd() + '/data/acs_2020_all_states_with_geometry_cleaned.geojson'
tract = gpd.read_file(geojson_path)
acs_variables = tract.columns[2:-1].tolist()

diseases = ['ARTHRITIS', 'BINGE', 'BPHIGH', 'BPMED', 'CANCER',
            'CASTHMA', 'CERVICAL', 'CHD', 'CHECKUP', 'CHOLSCREEN', 'COLON_SCREEN',
            'COPD', 'COREM', 'COREW', 'CSMOKING', 'DENTAL', 'DIABETES', 'HIGHCHOL',
            'KIDNEY', 'LPA', 'MAMMOUSE', 'MHLTH', 'OBESITY', 'PHLTH', 'SLEEP',
            'STROKE', 'TEETHLOST']
chem = ['HFPO-DA', 'PFHxS', 'PFNA', 'PFOA', 'PFOS']
columns = ['PWSID', 'State', 'geometry'] + chem + diseases + ['lat', 'lon'] + acs_variables


# Ensure the GeoJSON contains valid geometries
tract = tract[tract.geometry.notnull()]
tract = tract[tract.geometry.type == 'MultiPolygon']  # Filter for MultiPolygon geometries if needed

print(tract.shape) # (75583, 45)

tract['GEOID'] = tract['GEOID'].astype(int)
health_wide['GEOID'] = health_wide['GEOID'].astype(int)

tract_health_wide = tract.merge(health_wide, on='GEOID', how='inner')
tract_health_wide = gpd.GeoDataFrame(tract_health_wide, geometry=tract_health_wide['geometry'], crs="EPSG:4269").to_crs(5070)

### ucmr5_wide intersection and compute weighted averages for diseases
intersection = gpd.overlay(tract_health_wide, ucmr5_wide[['PWSID', 'geometry', 'density']], how='intersection') # 'PWS_Size', 'Facility_Water_Type',
intersection['area'] = intersection.geometry.area
##  Geometry is in a geographic CRS. Results from 'area' are likely incorrect. use 5070

variables_to_avg = diseases + acs_variables + ['density']

for var in variables_to_avg:
    intersection[f'{var}_weighted'] = intersection[var] * intersection['area']

weighted_results = intersection.groupby('PWSID').apply(
    lambda x: pd.Series({var: (x[f'{var}_weighted'].sum() / x['area'].sum())
                         for var in variables_to_avg})
).reset_index()

ucmr5_wide = ucmr5_wide[['PWSID', 'State', 'geometry', 'HFPO-DA', 'PFHxS', 'PFNA', 'PFOA', 'PFOS', 'PWS_ID', 'PWS_Size',
                         'Facility_Water_Type']].merge(weighted_results, on='PWSID', how='left')
ucmr5_wide['lat'] = ucmr5_wide.geometry.centroid.y
ucmr5_wide['lon'] = ucmr5_wide.geometry.centroid.x

all_ucmr5_wide = gpd.GeoDataFrame(columns=columns)
all_ucmr5_wide = pd.concat([all_ucmr5_wide, ucmr5_wide], ignore_index=True, join='outer')

all_ucmr5_wide = ucmr5_wide
print(all_ucmr5_wide.shape)
# (6810, 84)

########################################################################################################################
include = [row['PFOA'] > 0 or row['PFOS'] > 0 for _, row in all_ucmr5_wide.iterrows()]
all_ucmr5_wide['Hazard'] = np.array(include).astype(int)

all_ucmr5_wide['trt_PFOA'] = np.array(all_ucmr5_wide['PFOA'] > 0).astype(int)
all_ucmr5_wide['trt_PFOS'] = np.array(all_ucmr5_wide['PFOS'] > 0).astype(int)
all_ucmr5_wide['both_exist'] = [row['trt_PFOA'] > 0 and row['trt_PFOS'] > 0 for _, row in all_ucmr5_wide.iterrows()]
########################################################################################################################

all_ucmr5_wide = all_ucmr5_wide[~np.isnan(all_ucmr5_wide['ARTHRITIS'])]
all_ucmr5_wide.reset_index(inplace=True)
all_ucmr5_wide = all_ucmr5_wide[~np.isnan(all_ucmr5_wide['PFOA'])]
all_ucmr5_wide.reset_index(inplace=True)

print(all_ucmr5_wide.shape)
# (5495, 93)

all_ucmr5_wide['centroid'] = all_ucmr5_wide['geometry'].centroid
coords = np.array([[point.x, point.y] for point in all_ucmr5_wide['centroid']])
all_ucmr5_wide['lat'] = coords[:, 0]
all_ucmr5_wide['long'] = coords[:, 1]

all_ucmr5_wide['centroid'] = all_ucmr5_wide['centroid'].to_wkt()
all_ucmr5_wide = all_ucmr5_wide.set_geometry('geometry')

all_ucmr5_wide_no_geom = all_ucmr5_wide.drop(columns='geometry', errors='ignore')
all_ucmr5_wide_no_geom.to_csv(os.getcwd() + '/data/final_combined_mrl.csv', index=False)
all_ucmr5_wide.to_file(os.getcwd() + '/data/final_combined_mrl.geojson')


########################################################################################################################
# make data for tensor analysis
########################################################################################################################
all_ucmr5_wide = gpd.read_file(os.getcwd() + '/data/final_combined_mrl.geojson')

diseases = ['ARTHRITIS', 'CANCER', 'CASTHMA', 'CHD', 'COPD', 'DIABETES', 'KIDNEY', 'OBESITY', 'STROKE', 'MHLTH', 'HIGHCHOL', 'BPHIGH', 'TEETHLOST']
treatments = ['Hazard', 'trt_PFOA', 'trt_PFOS']
# columns = ['PWSID', 'State', 'geometry'] + treatments + diseases + ['lat', 'lon'] + acs_variables + ['PWS_Size', 'Facility_Water_Type']

#### get acs_variables if necessary
# geojson_path = os.getcwd() + '/data/acs_2020_all_states_with_geometry_cleaned.geojson'
# tract = gpd.read_file(geojson_path)
# acs_variables = tract.columns[2:-1].tolist()

############ Use KNN to define neighbors
Z = all_ucmr5_wide[acs_variables + ['density']]
Y = all_ucmr5_wide[diseases]
trt = all_ucmr5_wide[treatments]

data = {'Y': Y, 'Z': Z, 'coords': coords, 'A': trt}

with open(os.getcwd() + f'/data/pfas_all.pkl', 'wb') as file:
    pickle.dump(data, file)

## Create multiple network matrix, be symmetric
for nb in [2, 4, 6, 8, 10, 20]:
    adjacency_matrix = kneighbors_graph(coords, n_neighbors=nb, mode='connectivity', include_self=False).toarray()
    adjacency_matrix = np.maximum(adjacency_matrix, adjacency_matrix.T)
    degree_matrix = np.diag(adjacency_matrix.sum(axis=1))
    Q = degree_matrix - adjacency_matrix
    V, eigenV, _ = np.linalg.svd(Q)
    print(np.mean(np.diag(Q)))

    with open(os.getcwd() + f'/data/pfas_Q{nb}.pkl', 'wb') as file:
        pickle.dump({'Q': Q, 'V': V, 'eigenV': eigenV, 'nb': nb}, file)

    pd.DataFrame(V[:,::-1]).to_csv(os.getcwd() + f'/data/pfas_V{nb}.csv', index=False)

# 2 2.657
# 4 5.061
# 6 7.438
# 8 9.831
# 10 12.215
# 20 24.312

for nb in [2]:
    with open(os.getcwd() + f'/data/Q{nb}.pkl', 'rb') as file:
        data = pickle.load(file)

    V = data['V']
    eigenV = data['eigenV']

    for i in [0, int(N/2), -1]:
        idx = np.where(all_ucmr5_wide['State'] == 'CA')[0]
        XX = coords[idx, 0]
        YY = coords[idx, 1]
        to_plot = V[idx, i]
        norm = plt.Normalize(vmin=np.min(to_plot), vmax=np.max(to_plot))

        fig, ax = plt.subplots(figsize=(8, 6))  # Set figure size
        plt.scatter(XX, YY, c=to_plot, cmap="coolwarm",
                    norm=norm, s=2)
        plt.colorbar()  # Add a color bar for reference
        plt.title(f'nb {nb}')
        fig.savefig(os.getcwd() + f'/pfas_output/data_V_{i}_nb_{nb}.png')

    fig, ax = plt.subplots(figsize=(8, 6))  # Set figure size
    N = Y.shape[0]
    var_pct = np.cumsum(eigenV**2) / np.sum(eigenV**2) * 100
    plt.scatter(range(N), var_pct)
    plt.xlabel('number of eigenvectors')
    plt.ylabel('variance explained %')
    plt.title(f'nb {nb}')
    # plt.show()
    fig.savefig(os.getcwd() + f'/pfas_output/data_eigen_nb_{nb}.png')

    print(np.where((np.cumsum(eigenV**2)/np.sum(eigenV**2) >=.9)== True))
    print(np.sum(eigenV[:100]**2) / np.sum(eigenV**2) * 100)

