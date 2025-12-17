import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns



# Set the font type for editable text in PDFs (Type 42)
# This is crucial for post-processing figures in vector software
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

# Load the data
df = pd.read_csv('outputs/controllability_by_year.csv')

# Create the figure
plt.figure(figsize=(10, 6))

# Plot the Driver Fraction (nD)
# We use a solid line with markers for each data point
plt.plot(df['year'], df['driver_fraction'], 
         marker='o', 
         linestyle='-', 
         linewidth=2.5, 
         color='#2c3e50',  # A professional dark blue/grey
         label='Fraction of Driver Nodes ($n_D$)')

# Add a trend arrow to annotate the meaning
# (Pointing down implies "Increasing Centralization")
plt.annotate('Increasing Centralization\n(Consolidation of Influence)', 
             xy=(1998, 0.5), 
             xytext=(2000, 0.65),
             arrowprops=dict(facecolor='black', shrink=0.05, alpha=0.6),
             fontsize=12,
             ha='center')

# Formatting the axes
plt.title('Temporal Evolution of Network Controllability (1993-2003)', fontsize=16, pad=20)
plt.xlabel('Year', fontsize=14)
plt.ylabel('Fraction of Driver Nodes ($n_D$)', fontsize=14)
plt.ylim(0, 1.0)  # Standardize y-axis from 0 to 1 for "fraction"
plt.xlim(1993, 2003)

# Add gridlines for readability
plt.grid(True, which='both', linestyle='--', linewidth=0.5)

# Save the figure
plt.tight_layout()
plt.savefig('controllability_evolution.png', dpi=300)
plt.show()