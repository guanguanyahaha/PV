from matplotlib.colors import LinearSegmentedColormap
from xgboost import XGBRegressor
from sklearn.inspection import PartialDependenceDisplay, partial_dependence
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Step 1: Read the data
data1 = pd.read_excel("../data/pdp/flux.xlsx")
data2 = pd.read_excel("../data/pdp/separation.xlsx")

X1 = data1.iloc[:, :-1].values  # First 12 columns as input features
y1 = data1.iloc[:, -1].values  # Last column as output target value

X2 = data2.iloc[:, :-1].values  # First 12 columns as input features
y2 = data2.iloc[:, -1].values  # Last column as output target value

# Step 2: Train XGBoost regression models
model1 = XGBRegressor(
    random_state=42
)

model2 = XGBRegressor(
    random_state=42
)

# Train the models
model1.fit(X1, y1)
model2.fit(X2, y2)

# Step 3: Calculate partial dependence results for both models
# 0,1    0,2
features = (0, 4)  # Combined feature indices

# Get partial dependence results for model1
pd_results1 = partial_dependence(model1, X1, features=features, grid_resolution=50)

# Get partial dependence results for model2
pd_results2 = partial_dependence(model2, X2, features=features, grid_resolution=50)

# Step 4: Normalize the partial dependence results of both models
# Get the response values (average) for both models
Z1 = pd_results1["average"]
Z2 = pd_results2["average"]

# Use MinMaxScaler for normalization
scaler1 = MinMaxScaler()
scaler2 = MinMaxScaler()

scaler1.fit_transform(y1.reshape(-1, 1))  # Normalize response values for model1
scaler2.fit_transform(y2.reshape(-1, 1))  # Normalize response values for model2
Z1_scaled = scaler1.transform(Z1.reshape(-1, 1))
Z2_scaled = scaler2.transform(Z2.reshape(-1, 1))

# Step 5: Weight and combine the normalized results
weight1 = 0.5  # Weight for the first model
weight2 = 0.5  # Weight for the second model
final_Z = weight1 * Z1_scaled + weight2 * Z2_scaled

# Step 6: Plot the combined partial dependence
# Extract the grid values
XX, YY = np.meshgrid(pd_results1["values"][0], pd_results1["values"][1])

# Color palette list
color_palettes = {
    "colors3": ["#104680", "#317CB7", "#6DADD1", "#B6D7E8", "#E9F1F4", "#FBE3D5", "#F6B293", "#DC6D57", "#B72230", "#6D011F"],  # Nalv color palette
}

# Use custom color gradient to plot the heatmap
# Set global font to Arial
plt.rcParams.update({'font.family': 'Arial'})

for name, colors in color_palettes.items():
    custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)

    # Plot the combined heatmap
    plt.figure(figsize=(8, 6))
    heatmap = plt.contourf(XX, YY, final_Z.reshape(XX.shape), levels=100, cmap=custom_cmap)  # Use the weighted results
    cbar = plt.colorbar(heatmap)  # Add color bar
    cbar.ax.tick_params(labelsize=24, length=8, width=2)  # Adjust color bar tick size and lines

    # Add axis labels and title
    # plt.xlabel(f"Feature {features[0]}", fontsize=18)
    # plt.ylabel(f"Feature {features[1]}", fontsize=18)
    # plt.title(f"Partial Dependence of Features {features} (Weighted)", fontsize=18)

    # Set ticks to display inward and adjust font size and line width
    plt.tick_params(axis='both', which='major', labelsize=24, length=5, width=1, direction='in')  # Major ticks inward
    plt.tick_params(axis='both', which='minor', labelsize=18, length=5, width=1, direction='in')  # Minor ticks inward
    # plt.xticks([20, 30, 40, 50, 60, 70])
    # plt.xticks([3, 4, 5, 6, 7, 8, 9])
    plt.show()

# Output the final prediction results (weighted partial dependence results)
print("Final weighted partial dependence (combined):", final_Z)
