import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import numpy as np
from datetime import datetime

# --- CONFIGURATION ---
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
sns.set_style("white")

def load_data():
    """Parses raw text files."""
    print("Loading Data...")
    node_years = {}
    try:
        with open('cit-HepPh-dates.txt', 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.strip().split()
                if len(parts) < 2: continue
                try:
                    dt = datetime.strptime(parts[1], '%Y-%m-%d')
                    node_years[int(parts[0])] = dt.year
                except ValueError: continue
    except: return {}, []

    edges = []
    try:
        with open('Cit-HepPh.txt', 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.strip().split()
                if len(parts) < 2: continue
                u, v = int(parts[0]), int(parts[1])
                if u in node_years and v in node_years:
                    edges.append((u, v))
    except: return {}, []
    return node_years, edges

# 1. Load and Build Graph (2003 Snapshot)
node_years, edges = load_data()
final_year = 2003
active_nodes = {n for n, y in node_years.items() if y <= final_year}
active_edges = [(u, v) for u, v in edges if u in active_nodes and v in active_nodes]

G = nx.Graph()
G.add_nodes_from(active_nodes)
G.add_edges_from(active_edges)
G.remove_edges_from(nx.selfloop_edges(G))

# Filter for the largest component
largest_cc = max(nx.connected_components(G), key=len)
G = G.subgraph(largest_cc)

print(f"Calculating metrics for {G.number_of_nodes()} nodes...")

# 2. Calculate Metrics
deg = dict(nx.degree_centrality(G))
bet = nx.betweenness_centrality(G, k=1000, seed=42) # Approx for speed
clus = nx.clustering(G)

# Create DataFrame
df = pd.DataFrame({
    'degree': pd.Series(deg),
    'betweenness': pd.Series(bet),
    'clustering': pd.Series(clus)
})

# 3. Binning Data for 3D Bars
# We use a 2D histogram approach to calculate mean clustering per bin
x_bins = 20
y_bins = 20

# Define bin edges
x_edges = np.linspace(df['degree'].min(), df['degree'].max(), x_bins + 1)
y_edges = np.linspace(df['betweenness'].min(), df['betweenness'].max(), y_bins + 1)

# Calculate mean clustering in each bin
# We initialize a matrix of zeros
z_matrix = np.zeros((x_bins, y_bins))
count_matrix = np.zeros((x_bins, y_bins))

# Assign each node to a bin
df['x_bin'] = pd.cut(df['degree'], bins=x_edges, labels=False, include_lowest=True)
df['y_bin'] = pd.cut(df['betweenness'], bins=y_edges, labels=False, include_lowest=True)

# Group by bins and calculate mean clustering
bin_stats = df.groupby(['x_bin', 'y_bin'])['clustering'].mean().reset_index()

# Fill the Z matrix
for _, row in bin_stats.iterrows():
    xi = int(row['x_bin'])
    yi = int(row['y_bin'])
    z_matrix[xi, yi] = row['clustering']

# 4. Constructing the 3D Plot Arrays
# xpos, ypos are the coordinates of the bars
# dx, dy are the widths/depths of the bars
xpos, ypos = np.meshgrid(x_edges[:-1], y_edges[:-1], indexing="ij")
xpos = xpos.flatten()
ypos = ypos.flatten()
zpos = np.zeros_like(xpos)

dx = (x_edges[1] - x_edges[0]) * 0.8 # 0.8 for slight gap between bars
dy = (y_edges[1] - y_edges[0]) * 0.8
dz = z_matrix.flatten()

# Filter out empty bars (height 0) to keep plot clean
mask = dz > 0
xpos = xpos[mask]
ypos = ypos[mask]
zpos = zpos[mask]
dx = np.full_like(xpos, dx)
dy = np.full_like(ypos, dy)
dz = dz[mask]

# Color mapping: Height (Clustering) determines color
cmap = plt.cm.plasma
norm = plt.Normalize(dz.min(), dz.max())
colors = cmap(norm(dz))

# 5. Plotting
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

ax.bar3d(xpos, ypos, zpos, dx, dy, dz, color=colors, shade=True)

# Labels
ax.set_xlabel('Degree Centrality', fontsize=12, labelpad=10)
ax.set_ylabel('Betweenness Centrality', fontsize=12, labelpad=10)
ax.set_zlabel('Avg. Clustering Coefficient', fontsize=12, labelpad=10)

ax.set_title('Topography of Scientific Roles (2003)', fontsize=16, weight='bold')

# View Angle
ax.view_init(elev=25, azim=135) # Rotated to see the "back" of the distribution

plt.tight_layout()
plt.savefig('Figure8_3D_Landscape.pdf', dpi=300)
plt.show()