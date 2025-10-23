import pandas as pd

# Load cleaned datasets
employee_df = pd.read_csv('data/processed/employee_data_cleaned.csv')
vendor_df = pd.read_csv('data/processed/vendor_data_cleaned.csv')
insurance_df = pd.read_csv('data/processed/insurance_data_cleaned.csv')

# Merge agent and vendor data
insurance_df = insurance_df.merge(employee_df, on='AGENT_ID', how='left', suffixes=('', '_agent'))
insurance_df = insurance_df.merge(vendor_df, on='VENDOR_ID', how='left', suffixes=('', '_vendor'))

# Convert date columns to datetime
for col in ['TXN_DATE_TIME', 'POLICY_EFF_DT', 'LOSS_DT', 'REPORT_DT', 'DATE_OF_JOINING']:
    if col in insurance_df.columns:
        insurance_df[col] = pd.to_datetime(insurance_df[col], errors='coerce')

# ---------------------------
# Feature Engineering
# ---------------------------
insurance_df['CLAIM_RATIO'] = insurance_df['CLAIM_AMOUNT'] / (insurance_df['PREMIUM_AMOUNT'] + 1)
insurance_df['DAYS_TO_REPORT'] = (insurance_df['REPORT_DT'] - insurance_df['LOSS_DT']).dt.days
insurance_df['DAYS_POLICY_TO_LOSS'] = (insurance_df['LOSS_DT'] - insurance_df['POLICY_EFF_DT']).dt.days
insurance_df['AGENT_TENURE'] = (insurance_df['TXN_DATE_TIME'] - insurance_df['DATE_OF_JOINING']).dt.days

# Binary / derived indicators
insurance_df['HIGH_CLAIM_FLAG'] = (insurance_df['CLAIM_AMOUNT'] > insurance_df['CLAIM_AMOUNT'].quantile(0.95)).astype(int)
insurance_df['QUICK_REPORT_FLAG'] = (insurance_df['DAYS_TO_REPORT'] <= 5).astype(int)
insurance_df['POLICE_NO_INJURY_FLAG'] = ((insurance_df['POLICE_REPORT_AVAILABLE'] == 1) & (insurance_df['ANY_INJURY'] == 0)).astype(int)
insurance_df['UNUSUAL_AUTHORITY_FLAG'] = (~insurance_df['AUTHORITY_CONTACTED'].isin(['Police', 'Ambulance'])).astype(int)

# Vendor-location matching
insurance_df['VENDOR_INCIDENT_STATE_MATCH'] = (insurance_df['STATE'] == insurance_df['INCIDENT_STATE']).astype(int)
insurance_df['VENDOR_INCIDENT_CITY_MATCH'] = (insurance_df['CITY'] == insurance_df['INCIDENT_CITY']).astype(int)
insurance_df['MISSING_VENDOR_FLAG'] = (insurance_df['VENDOR_ID'] == 'Unknown').astype(int)

# One-hot encoding for categorical columns
cat_cols = [
    'EMPLOYMENT_STATUS', 'RISK_SEGMENTATION', 'HOUSE_TYPE', 'SOCIAL_CLASS',
    'CUSTOMER_EDUCATION_LEVEL', 'CLAIM_STATUS', 'INCIDENT_SEVERITY', 'INSURANCE_TYPE'
]
for col in cat_cols:
    if col in insurance_df.columns:
        insurance_df = pd.get_dummies(insurance_df, columns=[col], drop_first=True)

# Target variable
insurance_df['FRAUD_FLAG'] = insurance_df['CLAIM_STATUS_D'] if 'CLAIM_STATUS_D' in insurance_df.columns else 0

# Final file
insurance_df.to_csv('data/processed/insurance_features.csv', index=False)
print("✅ Feature engineering complete. File saved as 'data/processed/insurance_features.csv'")
