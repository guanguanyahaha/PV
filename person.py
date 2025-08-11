import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 设置字体为 Arial，并调整字体大小
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.titlesize'] = 16  # 图标题字体大小
plt.rcParams['axes.labelsize'] = 14  # 坐标轴标签字体大小
plt.rcParams['xtick.labelsize'] = 20  # x轴刻度字体大小
plt.rcParams['ytick.labelsize'] = 20  # y轴刻度字体大小
plt.rcParams['legend.fontsize'] = 20  # 图例字体大小
plt.rcParams['figure.figsize'] = (10, 8)  # 设置图像大小

# 读取数据
file_path = 'data/shap/person.xlsx'  # 替换为实际文件路径
df = pd.read_excel(file_path)

# Create correlation matrix
corr = df.corr()

# Create the plot
fig, ax = plt.subplots(figsize=(10, 8), dpi=1200)

# Define the color map and normalization for the correlation values
cmap = plt.cm.viridis
norm = plt.Normalize(vmin=-1, vmax=1)

# Initialize an empty list for scatter plot handles (used for color bar)
scatter_handles = []

# Loop to create bubble plots and display correlation values
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        if i > j:  # Lower triangle, display bubble only
            color = cmap(norm(corr.iloc[i, j]))  # Get color based on correlation value
            scatter = ax.scatter(i, j, s= np.abs(corr.iloc[i, j]) * 1000, color=color, alpha=0.75)
            scatter_handles.append(scatter)  # Save scatter plot object for the color bar
        elif i < j:  # Upper triangle, display correlation values
            color = cmap(norm(corr.iloc[i, j]))  # Get color based on correlation value
            ax.text(i, j, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', color=color, fontsize=17)
        else:  # Diagonal, display blank
            ax.scatter(i, j, s=1, color='white')

# Set axis labels and ticks
ax.set_xticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=10)
ax.set_yticks(range(len(corr.columns)))
ax.set_yticklabels(corr.columns, fontsize=10)

# Add color bar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # Used for color bar only
fig.colorbar(sm, ax=ax, label='Correlation Coefficient')

# Add title and adjust layout
plt.tight_layout()
plt.savefig('plt/Person.png')

# # Save the plot as a PDF
# plt.savefig("Bubble Heatmap with Color Mapping for Bubbles and Numbers.pdf", format='pdf', bbox_inches='tight')

# Display the plot

