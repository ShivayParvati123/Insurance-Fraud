import pandas as pd

# =========================
#  EMPLOYEE (AGENT) DATA
# =========================
employee_df = pd.read_csv('data/raw/employee_data.csv')

# Keep only unique and necessary agent info
employee_df.drop_duplicates(subset='AGENT_ID', inplace=True)
employee_df['DATE_OF_JOINING'] = pd.to_datetime(employee_df['DATE_OF_JOINING'], errors='coerce')

# Fill missing essential fields
for col in ['CITY', 'STATE']:
    employee_df[col] = employee_df[col].fillna('Unknown')

# Keep only relevant columns
employee_df = employee_df[['AGENT_ID', 'DATE_OF_JOINING', 'CITY', 'STATE']]

# =========================
#  VENDOR DATA
# =========================
vendor_df = pd.read_csv('data/raw/vendor_data.csv')
vendor_df.drop_duplicates(subset='VENDOR_ID', inplace=True)

for col in ['CITY', 'STATE']:
    vendor_df[col] = vendor_df[col].fillna('Unknown')

# Keep only useful vendor columns
vendor_df = vendor_df[['VENDOR_ID', 'CITY', 'STATE']]

# =========================
#  INSURANCE CLAIM DATA
# =========================
insurance_df = pd.read_csv('data/raw/insurance_data.csv')
insurance_df.drop_duplicates(subset='TRANSACTION_ID', inplace=True)

# Convert date columns
date_cols = ['TXN_DATE_TIME', 'POLICY_EFF_DT', 'LOSS_DT', 'REPORT_DT']
for col in date_cols:
    insurance_df[col] = pd.to_datetime(insurance_df[col], errors='coerce')

# Fill important missing values
insurance_df['AUTHORITY_CONTACTED'] = insurance_df['AUTHORITY_CONTACTED'].fillna('Unknown')
insurance_df['CUSTOMER_EDUCATION_LEVEL'] = insurance_df['CUSTOMER_EDUCATION_LEVEL'].fillna('Unknown')
insurance_df['INCIDENT_CITY'] = insurance_df['INCIDENT_CITY'].fillna('Unknown')
insurance_df['INCIDENT_STATE'] = insurance_df['INCIDENT_STATE'].fillna('Unknown')
insurance_df['VENDOR_ID'] = insurance_df['VENDOR_ID'].fillna('Unknown')

# Keep only important columns for fraud detection
insurance_df = insurance_df[
    [
        'TXN_DATE_TIME', 'TRANSACTION_ID', 'CUSTOMER_ID', 'POLICY_NUMBER',
        'POLICY_EFF_DT', 'LOSS_DT', 'REPORT_DT', 'INSURANCE_TYPE',
        'PREMIUM_AMOUNT', 'CLAIM_AMOUNT', 'AGE', 'TENURE',
        'NO_OF_FAMILY_MEMBERS', 'AUTHORITY_CONTACTED', 'ANY_INJURY',
        'POLICE_REPORT_AVAILABLE', 'INCIDENT_STATE', 'INCIDENT_CITY',
        'INCIDENT_HOUR_OF_THE_DAY', 'EMPLOYMENT_STATUS', 'RISK_SEGMENTATION',
        'HOUSE_TYPE', 'SOCIAL_CLASS', 'CUSTOMER_EDUCATION_LEVEL',
        'CLAIM_STATUS', 'INCIDENT_SEVERITY', 'AGENT_ID', 'VENDOR_ID'
    ]
]

# Save cleaned data
employee_df.to_csv('data/processed/employee_data_cleaned.csv', index=False)
vendor_df.to_csv('data/processed/vendor_data_cleaned.csv', index=False)
insurance_df.to_csv('data/processed/insurance_data_cleaned.csv', index=False)

print("✅ Data cleaning complete. Cleaned files saved in 'data/processed/'.")
