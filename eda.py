import pandas as pd

# Read employee data
employee_df = pd.read_csv('data/raw/employee_data.csv')
print("Employee Data:")
print(employee_df.head())
print("\nColumns:", employee_df.columns.tolist())

# Read vendor data
vendor_df = pd.read_csv('data/raw/vendor_data.csv')
print("\nVendor Data:")
print(vendor_df.head())
print("\nColumns:", vendor_df.columns.tolist())

# Read insurance data
insurance_df = pd.read_csv('data/raw/insurance_data.csv')
print("\nInsurance Data:")
print(insurance_df.head())
print("\nColumns:", insurance_df.columns.tolist())

# Check for missing values in Employee Data
print("\nMissing values in Employee Data:")
print(employee_df.isnull().sum())

# Check for missing values in Vendor Data
print("\nMissing values in Vendor Data:")
print(vendor_df.isnull().sum())

# Check for missing values in Insurance Data
print("\nMissing values in Insurance Data:")
print(insurance_df.isnull().sum())