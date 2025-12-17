import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime

# --- CONFIGURATION ---
# Set font type for editable text in vector graphics (Type 42)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
sns.set_context("paper", font_scale=1.4)
sns.set_style("ticks")

def load_data():
    """Parses the raw text files into usable data structures."""
    print("Loading dates...")
    node_years = {}
    
    # Load Dates
    # Format: NodeID <tab> Date
    with open('cit-HepPh-dates.txt', 'r') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split()
            if len(parts) < 2: continue
            
            node_id = int(parts[0])
            date_str = parts[1]
            try:
                # Parse date (YYYY-MM-DD)
                dt = datetime.strptime(date_str, '%Y-%m-%d')
                node_years[node_id] = dt.year
            except ValueError:
                continue

    print(f"Loaded {len(node_years)} nodes with dates.")

    # Load Edges
    print("Loading edges...")
    edges = []
    with open('Cit-HepPh.txt', 'r') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split()
            if len(parts) < 2: continue
            
            u, v = int(parts[0]), int(parts[1])
            # Only keep edges where we have dates for both nodes
            if u in node_years and v in node_years:
                edges.append((u, v))
                
    print(f"Loaded {len(edges)} valid edges.")
    return node_years, edges

def calculate_metrics(node_years, all_edges):
    """Calculates C_real and C_random for each year."""
    years = range(1993, 2004) # Analysis window: 1993-2003
    results = {'year': [], 'C_real': [], 'C_random': []}
    
    # Pre-sort edges by year for efficiency (optional, but good for massive graphs)
    # Here we'll just filter in the loop since the dataset is manageable (~30k nodes)
    
    for year in years:
        print(f"Processing Year {year}...")
        
        # 1. Identify active nodes for this year
        # (Cumulative: published on or before this year)
        active_nodes = {n for n, y in node_years.items() if y <= year}
        
        # 2. Identify active edges
        # (Both source and target must be active)
        current_edges = [(u, v) for u, v in all_edges if u in active_nodes and v in active_nodes]
        
        if not current_edges:
            continue
            
        # 3. Build Graph
        # We use an Undirected graph for standard Clustering Coefficient comparison
        G = nx.Graph()
        G.add_nodes_from(active_nodes)
        G.add_edges_from(current_edges)
        
        N = G.number_of_nodes()
        E = G.number_of_edges()
        
        if N == 0: continue

        # 4. Calculate Empirical Clustering Coefficient
        # using average_clustering (approximation not needed for 30k nodes, typically takes a few seconds)
        c_real = nx.average_clustering(G)
        
        # 5. Calculate Random Benchmark (Erdos-Renyi)
        # C_rand ~ <k> / N = (2E/N) / N = 2E / N^2
        # (More precisely: p = 2E / (N*(N-1)))
        c_random = (2 * E) / (N * (N - 1)) if N > 1 else 0
        
        results['year'].append(year)
        results['C_real'].append(c_real)
        results['C_random'].append(c_random)
        
        print(f"  Nodes: {N}, Edges: {E}, C_real: {c_real:.4f}, C_rand: {c_random:.4f}")
        
    return pd.DataFrame(results)

# --- EXECUTION ---
node_years, edges = load_data()
df_results = calculate_metrics(node_years, edges)

# --- PLOTTING ---
plt.figure(figsize=(10, 6))

# Plot Real Network
plt.plot(df_results['year'], df_results['C_real'], 
         marker='o', markersize=8, linewidth=2.5, 
         color='#e74c3c', label='Hep-Ph Network (Empirical)')

# Plot Random Benchmark
plt.plot(df_results['year'], df_results['C_random'], 
         marker='s', markersize=8, linewidth=2.5, linestyle='--',
         color='#34495e', label='Erdős-Rényi Null Model')

# Log scale to show the order-of-magnitude difference clearly
plt.yscale('log')

# Formatting
plt.title('Clustering Coefficient vs. Random Null Model', fontsize=16, pad=20, weight='bold')
plt.xlabel('Year', fontsize=14)

# FIXED LINE BELOW: Added r'' to handle \rangle correctly
plt.ylabel(r'Average Clustering Coefficient $\langle C \rangle$ (log scale)', fontsize=14)

plt.xticks(df_results['year']) # Ensure all years are shown

# Legend
plt.legend(fontsize=12, loc='center right', frameon=True, framealpha=0.9)

# Grid and Spines
plt.grid(True, which="major", ls="-", alpha=0.4)
plt.grid(True, which="minor", ls=":", alpha=0.2)
sns.despine()

plt.tight_layout()
plt.savefig('Figure5_Clustering_Analysis.pdf', dpi=300, bbox_inches='tight')
plt.show()