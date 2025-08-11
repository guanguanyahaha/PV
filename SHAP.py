import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from matplotlib.colors import LinearSegmentedColormap

# Read the Excel file
file_path = 'data/shap/flux.xlsx'  # Replace with actual file path
df = pd.read_excel(file_path)

# Extract features and target
Y = df.iloc[:, -1]  # Assuming the last column is the target variable
X = df.iloc[:, :-1]  # All other columns are features

# Initialize the scaler (optional)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X, columns=X.columns)  # Keep feature names

# Train a regression model
model = XGBRegressor(random_state=42)
model.fit(X_scaled, Y)

color_palettes = {
    "CoralReef2": ["#FDE724", "#B5E200", "#6CDA67", "#1F9A8D", "#26828E", "#31688E", "#3E4A89", "#482576", "#440154"],
}

for name, colors in color_palettes.items():
    # Create a custom colormap
    custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)

    # SHAP explainer and calculation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)

    # Calculate the mean absolute SHAP values for each feature
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    plt.xscale('log')
    # Create a summary plot
    shap.summary_plot(shap_values, X_scaled_df, cmap=custom_cmap)

    # Sort the features by mean absolute SHAP value in descending order
    sorted_idx = np.argsort(mean_abs_shap)[::1]  # Sort in descending order
    sorted_features = X.columns[sorted_idx]
    sorted_mean_abs_shap = mean_abs_shap[sorted_idx]
    print(sorted_mean_abs_shap)

    # Create a bar chart of the sorted features
    plt.figure(figsize=(8, 6))
    plt.barh(sorted_features, sorted_mean_abs_shap, color='white', edgecolor='black', linewidth=1.5)

    plt.xlabel('Mean Absolute SHAP Value')
    plt.title('Mean SHAP Values of Features')

    # Display the plot
    plt.tight_layout()
    plt.show()
