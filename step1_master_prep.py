import pandas as pd
import numpy as np
import os

def cap_outliers(df, cols, lower_percentile=0.01, upper_percentile=0.99):
    df_capped = df.copy()
    for col in cols:
        if col in df_capped.columns:
            lower = df_capped[col].quantile(lower_percentile)
            upper = df_capped[col].quantile(upper_percentile)
            df_capped[col] = df_capped[col].clip(lower=lower, upper=upper)
            print(f"  - Capped {col} at [{lower:.2f}, {upper:.2f}]")
    return df_capped

def main():
    output_dir = 'output/clean_base'
    os.makedirs(output_dir, exist_ok=True)
    
    print("--- 1. Processing Customer Data ---")
    df_customer = pd.read_csv("Data_Customer.csv")
    
    # Missing value imputation
    df_customer['CLIENT_SEX'] = df_customer['CLIENT_SEX'].fillna(df_customer['CLIENT_SEX'].mode()[0])
    
    # Calculate Age
    df_customer['DATE_OF_BIRTH'] = pd.to_datetime(df_customer['DATE_OF_BIRTH'], errors='coerce')
    reference_date = pd.to_datetime('2020-01-01')
    df_customer['AGE'] = (reference_date - df_customer['DATE_OF_BIRTH']).dt.days / 365.25
    df_customer['AGE'] = df_customer['AGE'].fillna(df_customer['AGE'].median())
    
    # Tenure
    df_customer['CLIENT_CREATE_DATE'] = pd.to_datetime(df_customer['CLIENT_CREATE_DATE'], errors='coerce')
    df_customer['TENURE_DAYS'] = (reference_date - df_customer['CLIENT_CREATE_DATE']).dt.days
    
    # Create IS_IB flag
    df_customer['IS_IB'] = df_customer['IB_REGISTER_DATE'].notnull().astype(int)
    
    # Save cleaned customer data
    df_customer.to_parquet(f"{output_dir}/customer_clean.parquet", index=False)
    print(f"Saved {output_dir}/customer_clean.parquet. Shape: {df_customer.shape}")
    
    print("\n--- 2. Processing Deposit Data ---")
    df_deposit = pd.read_csv("Data_Deposit.csv")
    df_deposit = cap_outliers(df_deposit, ['AVG_CA_BALANCE', 'AVG_TD_BALANCE'])
    df_deposit.to_parquet(f"{output_dir}/deposit_clean.parquet", index=False)
    print(f"Saved {output_dir}/deposit_clean.parquet. Shape: {df_deposit.shape}")
    
    print("\n--- 3. Processing Lending Data ---")
    df_lending = pd.read_csv("Data_Lending.csv")
    df_lending = cap_outliers(df_lending, ['AVG_LOAN_AMOUNT'])
    df_lending.to_parquet(f"{output_dir}/lending_clean.parquet", index=False)
    print(f"Saved {output_dir}/lending_clean.parquet. Shape: {df_lending.shape}")
    
    print("\n--- 4. Processing Transaction Data ---")
    df_transaction = pd.read_csv("Data_Transaction.csv")
    df_transaction = cap_outliers(df_transaction, ['TRANS_AMOUNT'])
    # Convert dates here to save time downstream
    df_transaction['TRANS_DATE'] = pd.to_datetime(df_transaction['TRANS_DATE'], errors='coerce')
    df_transaction.to_parquet(f"{output_dir}/transaction_clean.parquet", index=False)
    print(f"Saved {output_dir}/transaction_clean.parquet. Shape: {df_transaction.shape}")
    
    print("\n--- 5. Processing Activity and Card Data ---")
    df_activity = pd.read_csv("Data_Activity.csv")
    df_activity['ACTIVITY_DATE'] = pd.to_datetime(df_activity['ACTIVITY_DATE'], errors='coerce')
    df_activity.to_parquet(f"{output_dir}/activity_clean.parquet", index=False)
    print(f"Saved {output_dir}/activity_clean.parquet. Shape: {df_activity.shape}")
    
    df_card = pd.read_csv("Data_Card.csv")
    df_card.to_parquet(f"{output_dir}/card_clean.parquet", index=False)
    print(f"Saved {output_dir}/card_clean.parquet. Shape: {df_card.shape}")

if __name__ == "__main__":
    main()
