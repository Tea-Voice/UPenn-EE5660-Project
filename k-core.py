import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

# --- CONFIGURATION ---
# Ensure text is editable in vector graphics
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
sns.set_context("paper", font_scale=1.4)
sns.set_style("ticks")

def load_data():
    """Parses raw text files."""
    print("Loading Data...")
    node_years = {}
    
    # Load Dates
    try:
        with open('cit-HepPh-dates.txt', 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.strip().split()
                if len(parts) < 2: continue
                try:
                    dt = datetime.strptime(parts[1], '%Y-%m-%d')
                    node_years[int(parts[0])] = dt.year
                except ValueError:
                    continue
    except FileNotFoundError:
        print("Date file not found. Make sure cit-HepPh-dates.txt is in the folder.")
        return {}, []

    # Load Edges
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
    except FileNotFoundError:
        print("Edge file not found. Make sure Cit-HepPh.txt is in the folder.")
        return {}, []
                
    print(f"Loaded {len(node_years)} nodes and {len(edges)} edges.")
    return node_years, edges

def analyze_k_core(node_years, all_edges):
    """Calculates Max k-Core for each year."""
    years = range(1993, 2004)
    results = {'year': [], 'max_k_core': []}
    
    for year in years:
        # Build Yearly Snapshot
        active_nodes = {n for n, y in node_years.items() if y <= year}
        current_edges = [(u, v) for u, v in all_edges if u in active_nodes and v in active_nodes]
        
        if not current_edges: 
            results['year'].append(year)
            results['max_k_core'].append(0)
            continue
        
        # Create Graph
        # k-Core is a structural property of the undirected graph
        G = nx.Graph()
        G.add_nodes_from(active_nodes)
        G.add_edges_from(current_edges)
        
        # Remove self-loops (standard k-core definition excludes them)
        G.remove_edges_from(nx.selfloop_edges(G))
        
        # Calculate Max k-Core
        # core_number returns a dict {node: k}. We want the max k in the graph.
        try:
            cores = nx.core_number(G)
            max_k = max(cores.values()) if cores else 0
        except:
            max_k = 0
        
        results['year'].append(year)
        results['max_k_core'].append(max_k)
        print(f"Year {year}: Max k-Core = {max_k}")
        
    return pd.DataFrame(results)

# --- EXECUTE ANALYSIS ---
node_years, edges = load_data()
df = analyze_k_core(node_years, edges)

# --- PLOTTING ---
plt.figure(figsize=(10, 6))

# Plot Line
plt.plot(df['year'], df['max_k_core'], 
         marker='D', 
         markersize=8,
         linestyle='-', 
         linewidth=2.5, 
         color='#2c3e50',  # Professional dark slate
         label='Max $k$-Core')




# Formatting
plt.title('Temporal Evolution of Network Depth ($k$-Core)', fontsize=16, pad=15, weight='bold')
plt.xlabel('Year', fontsize=14)
plt.ylabel('Maximum Core Number ($k_{max}$)', fontsize=14)
plt.xticks(df['year'])
plt.ylim(0, 35)

# Grid and Spines
plt.grid(True, which="major", ls="-", alpha=0.3)
sns.despine()

# Save and Show
plt.tight_layout()
plt.savefig('Figure6_kCore_Evolution.pdf', dpi=300, bbox_inches='tight')
plt.show()