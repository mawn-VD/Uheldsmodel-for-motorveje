import geopandas as gpd
import pandas as pd
from shapely import wkt
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Load and filter zones
zones3 = gpd.read_file('Data/GMM/GMM4/Zoneslevel3_GMM4.gpkg')
zones3 = zones3[zones3['CNTR_CODE'] == 'DK']
zones3['komnr'] = zones3['komnr'].astype(int)
zones3.set_crs(crs = 'EPSG:25832', inplace = True, allow_override=True)
# Load and prepare region mapping
region = pd.read_csv(
    'Data/GMM/zones.csv',
    usecols=['KommuneNR', 'RegionNavn']
)
region = region.rename(columns={'KommuneNR': 'komnr', 'RegionNavn': 'Region'})

# Merge and dissolve
zones_with_region = zones3.merge(region, on='komnr', how='left')
regions = zones_with_region.dissolve(by='Region').reset_index()

LINKS = "Data/GMM/GMM4/OUT_ROADRC_LINKS.csv"
LINKS = pd.read_csv(LINKS)
LINKS = LINKS[['ID', 'LinkTypeID', 'Domestic', 'WKT']]
LINKS = LINKS[(LINKS['Domestic'] == 'DK') & (LINKS['LinkTypeID'] == 1)]
LINKS['WKT'] = LINKS['WKT'].apply(wkt.loads)
LINKS = gpd.GeoDataFrame(LINKS, geometry='WKT', crs='EPSG:25832')  # Or use your actual CRS

# Calculate intersection between LINKS and regions
overlaps = gpd.overlay(LINKS, regions[['Region', 'geometry']], how='intersection')

# Compute the length of each overlapping segment
overlaps['overlap_length'] = overlaps.geometry.length

# For each LINK: pick the region with the largest overlap
idx = overlaps.groupby('ID')['overlap_length'].idxmax()
LINKS_one_region = overlaps.loc[idx, ['ID', 'Region']].reset_index(drop=True)

# Merge back to original LINKS to keep all columns
LINKS = LINKS.merge(LINKS_one_region, on='ID', how='left')


# Find LINKS that did not get a region assigned
missing_region = LINKS[LINKS['Region'].isna()]
print(f"Links with no region: {len(missing_region)}")

# Plot the regions and all LINKS
fig, ax = plt.subplots(figsize=(10, 10))

regions.plot(ax=ax, column='Region', cmap='tab20', edgecolor='gray', legend=True)
LINKS.plot(ax=ax, color='black', linewidth=1, label='LINKS with Region')

# Plot the LINKS that have no region in red on top
if not missing_region.empty:
    missing_region.plot(ax=ax, color='red', linewidth=2, label='LINKS with no Region')

plt.title("Regions and LINKS — highlighting LINKS without Region")
plt.legend()
plt.tight_layout()
plt.show()

missing_region = LINKS[LINKS['Region'].isna()].copy()


# For each missing LINK, find the nearest region
nearest_regions = []

for idx, link in missing_region.iterrows():
    link_geom = link.WKT
    min_dist = float('inf')
    nearest_region_name = None
    
    for _, region_row in regions.iterrows():
        region_geom = region_row.geometry
        dist = link_geom.distance(region_geom)
        if dist < min_dist:
            min_dist = dist
            nearest_region_name = region_row['Region']
    
    nearest_regions.append(nearest_region_name)

# Add nearest regions back to missing_region DataFrame
missing_region['Region'] = nearest_regions
# This updates LINKS
LINKS.loc[LINKS['Region'].isna(), 'Region'] = missing_region['Region'].values

# Rename ID column first
LINKS.rename(columns={'ID': 'LinkID'}, inplace=True)

# Create one-hot encoding for Region
region_dummies = pd.get_dummies(LINKS['Region'], dtype=int)

# Combine LinkID with one-hot columns
LINKS_onehot = pd.concat([LINKS[['LinkID']].reset_index(drop=True), region_dummies.reset_index(drop=True)], axis=1)

# Check result
print(LINKS_onehot.head())

# Save if needed
LINKS_onehot.to_csv('Data/GMM/Region_onehot.csv', index=False)

# Create subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# Plot original zones
zones3.plot(ax=axes[0], color='lightsteelblue', edgecolor='gray')
LINKS.plot(ax=axes[0],color='black',legend=True)
axes[0].set_title("Originale zoner")
axes[0].axis('off')
motorvej_line = Line2D([0], [0], color='black', lw=2, label='Motorveje')
axes[0].legend(handles=[motorvej_line])

# Plot grouped regions
regions.plot(ax=axes[1], column='Region', legend=True, cmap='tab20', edgecolor='gray')
axes[1].set_title("Zoner grupperet til regioner")
axes[1].axis('off')
LINKS.plot(ax=axes[1],color='black',legend=True)
plt.tight_layout()
plt.savefig('Results/Figures/zones_to_regions.png')
plt.close()


import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ⚡ 1️⃣ Use your custom colors — pick any you like
custom_colors = ['red', 'green', 'orange', 'blue', 'purple']

# Get unique regions
unique_regions = regions['Region'].unique()
unique_regions.sort()

# Safety check: more regions than colors?
if len(unique_regions) > len(custom_colors):
    raise ValueError("You have more regions than colors — please add more colors!")

# Region -> base color mapping
region_colors = {
    region: mcolors.to_rgb(custom_colors[i])
    for i, region in enumerate(unique_regions)
}

# Darken helper — more natural: scale toward black instead of just subtracting
def darken(color, factor=0.5):
    return tuple(max(0,c * factor) for c in color)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# Left: original zones
zones3.plot(ax=axes[0], color='lightsteelblue', edgecolor='gray')
LINKS.plot(ax=axes[0], color='black', linewidth=1)
axes[0].set_title("GMM-ZONER")
axes[0].axis('off')
motorvej_line = Line2D([0], [0], color='black', lw=2, label='Motorveje')
axes[0].legend(handles=[motorvej_line])

# Right: grouped regions + LINKS
for region in unique_regions:
    region_geom = regions[regions['Region'] == region]
    region_geom.plot(ax=axes[1], color=region_colors[region], edgecolor='gray', alpha = 0.5)

    links_geom = LINKS[LINKS['Region'] == region]
    links_geom.plot(ax=axes[1], color=region_colors[region], linewidth=2)

axes[1].set_title("REGIONER")
axes[1].axis('off')

# Build legend: show only polygons
legend_elements = [
    Patch(facecolor=region_colors[region], edgecolor='gray', label=f'{region}')
    for region in unique_regions
]

axes[1].legend(handles=legend_elements, loc='upper right', fontsize='small', ncol=1)

plt.tight_layout()
plt.savefig('Results/Figures/zones_to_regions.png')
plt.close()
