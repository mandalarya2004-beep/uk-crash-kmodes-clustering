# %% [markdown]
# # Traffic Safety & Machine Learning: Categorical Crash Profiling
#
# Transportation Engineering Lab (Analytical)
#
# ## Data Source Attribution
# The data driving this analysis is the official **STATS19 Road Safety Dataset (2024)**,
# collected and published by the UK Department for Transport (DfT).
#
# - Source Platform: https://findtransportdata.dft.gov.uk
# - Description: This dataset contains highly detailed, police-recorded reports of
#   personal injury collisions on public roads in the United Kingdom. It captures
#   discrete categorical data regarding environmental conditions, junction geometry,
#   and crash severity.
#
# ## Project Objective
# This project bridges transportation engineering and artificial intelligence by
# applying unsupervised machine learning to urban safety analysis. The pipeline
# executes two primary tasks:
#
# 1. **Categorical Profiling (K-Modes):** Identifies hidden, multi-variable crash
#    profiles based on road geometry, lighting, and weather conditions.
# 2. **Geospatial Hotspotting (K-Means):** Isolates high-risk regional territories and
#    layers categorical crash profiles over physical map boundaries to recommend
#    targeted infrastructure countermeasures.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from kmodes.kmodes import KModes

# Set styling for plots
plt.style.use('ggplot')
sns.set_palette("viridis")

print("Libraries imported successfully. Ready to process the DfT Stats19 dataset.")

# %% [markdown]
# ## 1. Load and clean the dataset
#
# The raw CSV is not included in this repository (see `data/README.md` for the
# download link) — place `dft-road-casualty-statistics-collision-2024.csv` in a
# `data/` folder before running this script.

# %%
# 1. Load the real dataset
df_raw = pd.read_csv('data/dft-road-casualty-statistics-collision-2024.csv', low_memory=False)

# 2. Define the columns we need for ML, AND the columns we need for mapping
cat_columns = [
    'collision_severity',
    'light_conditions',
    'weather_conditions',
    'road_surface_conditions',
    'junction_detail'
]
map_columns = ['latitude', 'longitude']

# 3. Clean the data (keeping both sets of columns)
df_clean = df_raw[cat_columns + map_columns].copy()

# In UK Stats19, -1 indicates "Data missing". We filter out rows with -1,
# but we ONLY check the categorical columns for -1, not the coordinates.
df_clean = df_clean[(df_clean[cat_columns] != -1).all(axis=1)]

# %% [markdown]
# ## 2. Decode the UK DfT integer codes into readable text
#
# NOTE: the official STATS19 code dictionary is longer than what's shown below —
# these dictionaries were reconstructed from an exported notebook where a few
# entries were clipped by the page width. Cross-check the full dictionaries
# against the official DfT variable lookup before re-running on new data:
# https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2024.xlsx

# %%
severity_map = {1: 'Fatal', 2: 'Serious', 3: 'Slight'}

light_map = {
    1: 'Daylight',
    4: 'Dark (Lit)',
    5: 'Dark (Unlit)',
    6: 'Dark (No lighting)',
    7: 'Dark (Lighting unknown)',
}

weather_map = {
    1: 'Fine',
    2: 'Raining',
    3: 'Snowing',
    4: 'Fine+Winds',
    5: 'Raining+Winds',
    6: 'Snowing+Winds',
    7: 'Fog or mist',
    8: 'Other',
    9: 'Unknown',
}

surface_map = {
    1: 'Dry',
    2: 'Wet/Damp',
    3: 'Snow',
    4: 'Frost/Ice',
    5: 'Flood',
    6: 'Oil/Diesel',
    7: 'Mud',
}

# The 2024 junction dictionary — codes 1,2,3,5,6,7,8,9 were clipped in the
# original export. TODO: fill these in against the DfT data guide above
# (Roundabout, Mini-roundabout, Slip road, etc.) before republishing results.
junction_map = {
    0: 'Not at junction',
    13: 'T or staggered junction',
    16: 'Crossroads',
    17: 'More than four arms (not roundabout)',
    18: 'Private drive or entrance',
    19: 'Other junction',
}

# Apply the mappings ONLY to the categorical columns
df_clean['collision_severity'] = df_clean['collision_severity'].map(severity_map)
df_clean['light_conditions'] = df_clean['light_conditions'].map(light_map)
df_clean['weather_conditions'] = df_clean['weather_conditions'].map(weather_map)
df_clean['road_surface_conditions'] = df_clean['road_surface_conditions'].map(surface_map)
df_clean['junction_detail'] = df_clean['junction_detail'].map(junction_map)

# Drop any residual NaN values that didn't map cleanly
df_clean.dropna(inplace=True)

print(f"Dataset cleaned and decoded. Remaining crash records: {df_clean.shape[0]}")
print(df_clean.head())

# %% [markdown]
# ## 3. Elbow method — choosing k for K-Modes
#
# We sample 10,000 rows to keep the elbow sweep fast, since K-Modes cost is
# expensive to compute repeatedly on the full ~90k-row dataset.

# %%
df_sample = df_clean.sample(n=min(10000, len(df_clean)), random_state=42)

cost = []
K_range = range(2, 8)  # Testing 2 through 7 clusters

print("Running Elbow Method on sample data. Please wait...")

for k in K_range:
    km = KModes(n_clusters=k, init='Huang', n_init=3, verbose=0, random_state=42)
    # CRITICAL: only pass df_sample[cat_columns] to hide lat/long from the model
    km.fit(df_sample[cat_columns])
    cost.append(km.cost_)

# Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_range, cost, marker='o', linewidth=2, markersize=8)
plt.title('Elbow Method for UK Crash Data')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Total Dissimilarity Cost')
plt.xticks(K_range)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Fit the final K-Modes model (k=4)
#
# Based on the elbow curve, k=4 was chosen as the point of diminishing returns.

# %%
optimal_k = 4

print(f"Training final K-Modes model with k={optimal_k} on the full dataset...")

# More initialization runs for accuracy on the full fit
km_final = KModes(n_clusters=optimal_k, init='Huang', n_init=5, verbose=1, random_state=42)

# CRITICAL: again, we only feed the categorical columns into the model
cluster_assignments = km_final.fit_predict(df_clean[cat_columns])

# Attach the resulting labels back to the FULL df_clean dataframe
# This means every row now has its categorical profile AND its lat/lon
df_clean['Cluster_Label'] = cluster_assignments

print("\nModel training complete! The dataframe now contains cluster labels alongside coordinates.")

# %% [markdown]
# ## 5. Inspect the cluster profiles (centroids) and their sizes

# %%
centroids = pd.DataFrame(km_final.cluster_centroids_, columns=cat_columns)
centroids.index.name = "Cluster_Profile"

print("Dominant Crash Profiles Identified in the UK (2024):")
print(centroids)

cluster_counts = df_clean['Cluster_Label'].value_counts().sort_index()
print("\nNumber of crashes per cluster:")
for cluster, count in cluster_counts.items():
    percentage = (count / len(df_clean)) * 100
    print(f"Cluster {cluster}: {count} crashes ({percentage:.1f}%)")

# %% [markdown]
# ## 6. Visualize cluster distribution and junction risk

# %%
print("Generating Cluster Distribution and Feature Heatmaps...")

# 1. Bar chart: how many crashes in each cluster?
plt.figure(figsize=(8, 5))
sns.countplot(data=df_clean, x='Cluster_Label', hue='Cluster_Label', palette='viridis', legend=False)
plt.title('Total Crashes per K-Modes Profile (UK 2024)')
plt.xlabel('Cluster Profile')
plt.ylabel('Number of Crashes')
plt.show()

# 2. Heatmap: what junctions are most dangerous for each profile?
junction_crosstab = pd.crosstab(
    df_clean['Cluster_Label'], df_clean['junction_detail'], normalize='index'
) * 100

plt.figure(figsize=(10, 6))
sns.heatmap(junction_crosstab, annot=True, fmt=".1f", cmap="Reds",
            cbar_kws={'label': 'Percentage of Crashes in Cluster'})
plt.title('Intersection Risk: Junction Types within each Profile (%)')
plt.xlabel('Junction Detail')
plt.ylabel('Cluster Profile')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Geospatial hotspotting (K-Means) + interactive map
#
# Layers the K-Modes crash profiles on top of K-Means-derived geographic
# risk zones using an interactive Folium map with convex-hull zone boundaries.

# %%
from sklearn.cluster import KMeans
import folium
from folium import Element
from scipy.spatial import ConvexHull

# --- 1. Spatial clustering (K-Means) ---
df_spatial = df_clean.dropna(subset=['latitude', 'longitude']).copy()

X_spatial = df_spatial[['latitude', 'longitude']]
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df_spatial['Geo_Cluster'] = kmeans.fit_predict(X_spatial)

# --- 2. Map initialization ---
# Sample 1000 points for the dots so the browser doesn't lag
df_map = df_spatial.sample(n=min(1000, len(df_spatial)), random_state=42)

center_lat = df_map['latitude'].mean()
center_lon = df_map['longitude'].mean()
master_map = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles='CartoDB positron')

# Colors for the background polygons (geographic zones)
geo_colors = {0: '#cccccc', 1: '#a6cee3', 2: '#b2df8a', 3: '#fb9a99', 4: '#fdbf6f'}

# Colors for the crash dots (K-Modes profiles x severity)
advanced_colors = {
    0: {'Slight': '#ff9999', 'Serious': '#cc0000', 'Fatal': '#660000'},  # Reds
    1: {'Slight': '#99ccff', 'Serious': '#0066cc', 'Fatal': '#003366'},  # Blues
    2: {'Slight': '#99ff99', 'Serious': '#00b300', 'Fatal': '#004d00'},  # Greens
    3: {'Slight': '#e6b3ff', 'Serious': '#9900ff', 'Fatal': '#4d0099'},  # Purples
}

# --- 3. Draw the spatial polygons (background) ---
# We use the FULL dataset to draw accurate boundaries
for cluster_id in range(5):
    cluster_points = df_spatial[df_spatial['Geo_Cluster'] == cluster_id][['latitude', 'longitude']].values

    if len(cluster_points) >= 3:
        hull = ConvexHull(cluster_points)
        boundary_points = cluster_points[hull.vertices]

        folium.Polygon(
            locations=boundary_points.tolist(),
            color=geo_colors.get(cluster_id, 'gray'),
            weight=2,
            fill=True,
            fill_color=geo_colors.get(cluster_id, 'gray'),
            fill_opacity=0.2,  # Very transparent so dots pop out
            tooltip=f"Geographic Zone {cluster_id}"
        ).add_to(master_map)

# --- 4. Draw the crash dots (foreground) ---
for _, row in df_map.iterrows():
    profile_id = row['Cluster_Label']  # K-Modes profile
    severity = row['collision_severity']

    marker_color = advanced_colors.get(profile_id, {}).get(severity, '#808080')
    marker_radius = 6 if severity == 'Fatal' else (4 if severity == 'Serious' else 3)

    popup_info = f"""
    <b>K-Modes Profile:</b> {profile_id}<br>
    <b>Severity:</b> {severity}<br>
    <b>Geo Zone:</b> {row['Geo_Cluster']}<br>
    <b>Junction:</b> {row['junction_detail']}<br>
    """

    folium.CircleMarker(
        location=[row['latitude'], row['longitude']],
        radius=marker_radius,
        color=marker_color,
        weight=1,
        fill=True,
        fill_color=marker_color,
        fill_opacity=0.9,  # Highly opaque so they stand out against the shapes
        tooltip=f"Profile {profile_id} - {severity}",
        popup=folium.Popup(popup_info, max_width=250)
    ).add_to(master_map)

# --- 5. Create the unified custom legend ---
legend_html = '''
<div style="
    position: fixed;
    bottom: 50px; left: 50px; width: 340px; height: auto;
    background-color: white; border:2px solid grey; z-index:9999;
    font-size:12px; font-family: Arial, sans-serif;
    padding: 10px; border-radius: 8px; box-shadow: 3px 3px 6px rgba(0,0,0,0.3);
    ">

    <h4 style="margin-top: 0; margin-bottom: 5px; text-align: center; border-bottom: 1px solid #ccc;">
        Background: Geographic Zones
    </h4>
    <div style="display: flex; justify-content: space-around; margin-bottom: 10px;">
'''
for c_id, color in geo_colors.items():
    legend_html += f'''
        <div style="text-align: center;">
            <div style="background-color: {color}; opacity: 0.5; width: 20px; height: 14px; display: inline-block;"></div>
            Zone {c_id}
        </div>
    '''
legend_html += '''
    </div>

    <h4 style="margin-top: 10px; margin-bottom: 5px; text-align: center; border-bottom: 1px solid #ccc;">
        Dots: Crash Profiles &amp; Severity
    </h4>
    <table style="width: 100%; border-collapse: collapse; text-align: center;">
        <tr>
            <th style="padding-bottom: 5px;">Profile</th>
            <th style="padding-bottom: 5px;">Slight</th>
            <th style="padding-bottom: 5px;">Serious</th>
            <th style="padding-bottom: 5px;">Fatal</th>
        </tr>
'''
cluster_names = {0: "Profile 0", 1: "Profile 1", 2: "Profile 2", 3: "Profile 3"}
for c_id, severities in advanced_colors.items():
    if c_id in cluster_names:
        legend_html += f"<tr><td style='font-weight: bold;'>{cluster_names[c_id]}</td>"
        for sev in ['Slight', 'Serious', 'Fatal']:
            color = severities.get(sev, '#000')
            legend_html += f'''
                <td style="padding: 4px;">
                    <div style="background-color: {color}; width: 14px; height: 14px;
                                border-radius: 50%; display: inline-block; border: 1px solid #333;"></div>
                </td>
            '''
        legend_html += "</tr>"
legend_html += '''
    </table>
    <div style="margin-top: 8px; font-size: 9px; color: #555; text-align: center;">
        <i>Larger dots indicate Fatal/Serious crashes.</i>
    </div>
</div>
'''

master_map.get_root().html.add_child(Element(legend_html))
master_map.save("outputs/UK_Master_Crash_Map_2024.html")

print("Interactive map saved to outputs/UK_Master_Crash_Map_2024.html")

# %% [markdown]
# ## Results summary
#
# - **4 K-Modes crash profiles** identified from severity, lighting, weather,
#   road surface, and junction type — sized 19,537 to 28,288 crashes each
#   (21.5%-31.1% of the cleaned dataset of 90,836 records).
# - Junction-detail risk varies sharply by profile: e.g. Profile 3 crashes are
#   100% "not at junction," while Profile 2 is dominated (62.2%) by T/staggered
#   junctions — suggesting different countermeasures per profile
#   (open-road vs. junction-design interventions).
# - The K-Means geographic layer adds a spatial dimension, letting the same
#   categorical profile be inspected per region on the interactive map.
#
# ## Limitations
# - Junction and weather code dictionaries should be verified in full against
#   the official DfT data guide before drawing operational conclusions —
#   see the TODO note above.
# - K-Modes cluster count (k=4) was chosen from a 10,000-row sample elbow
#   curve; re-validating the elbow on the full dataset would be a natural
#   next step.
# - Severity classes are heavily imbalanced (Fatal crashes are rare), so
#   cluster centroids are likely dominated by the much more common
#   Slight/Serious categories.
