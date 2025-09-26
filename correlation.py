import pandas as pd

# Load the Excel file (ensure SALES.xlsx is in the same folder or provide full path)
file_path = "SALES.xlsx"
df = pd.read_excel(file_path)

# Compute the correlation matrix
correlation_matrix = df.corr()

# Save to a new Excel file (optional)
correlation_matrix.to_excel("outputs/SALES_correlation_matrix.xlsx")

# Display the result
print("Correlation Matrix:")
print(correlation_matrix)
