import pandas as pd
import numpy as np

def month_end(series):
    dt = pd.to_datetime(series, errors='coerce')
    return dt.dt.to_period('M').dt.to_timestamp('M')

def main():
    input_dir = 'output/clean_base'
    output_file = 'output/ib_panel_data.parquet'
    
    print("--- 1. Loading and filtering Customer Data (IB only) ---")
    df_customer = pd.read_parquet(f"{input_dir}/customer_clean.parquet")
    df_ib = df_customer[df_customer['IS_IB'] == 1].copy()
    
    cust_features = df_ib[['CUSTOMER_NUMBER', 'CLIENT_SEX', 'AGE', 'TENURE_DAYS']]
    ib_customers = cust_features['CUSTOMER_NUMBER'].unique()
    
    print(f"Total IB customers: {len(ib_customers)}")
    
    print("--- 2. Processing Monthly Data ---")
    
    # Deposit
    df_dep = pd.read_parquet(f"{input_dir}/deposit_clean.parquet")
    df_dep = df_dep[df_dep['CUSTOMER_NUMBER'].isin(ib_customers)]
    df_dep['MONTH'] = month_end(df_dep['MONTH'])
    
    # Lending
    df_lend = pd.read_parquet(f"{input_dir}/lending_clean.parquet")
    df_lend = df_lend[df_lend['CUSTOMER_NUMBER'].isin(ib_customers)]
    df_lend['MONTH'] = month_end(df_lend['MONTH'])
    
    # Card
    df_card = pd.read_parquet(f"{input_dir}/card_clean.parquet")
    df_card = df_card[df_card['CUSTOMER_NUMBER'].isin(ib_customers)]
    df_card['MONTH'] = month_end(df_card['MONTH'])
    
    # Transaction
    df_trans = pd.read_parquet(f"{input_dir}/transaction_clean.parquet")
    df_trans = df_trans[df_trans['CUSTOMER_NUMBER'].isin(ib_customers)]
    df_trans['MONTH'] = month_end(df_trans['TRANS_DATE'])
    trans_monthly = df_trans.groupby(['CUSTOMER_NUMBER', 'MONTH']).agg(
        TOTAL_TRANS_AMOUNT=('TRANS_AMOUNT', 'sum'),
        TOTAL_TRANS_COUNT=('TRANS_NO', 'sum'),
        MAX_TRANS_AMOUNT=('TRANS_AMOUNT', 'max')
    ).reset_index()
    
    # Activity
    df_act = pd.read_parquet(f"{input_dir}/activity_clean.parquet")
    df_act = df_act[df_act['CUSTOMER_NUMBER'].isin(ib_customers)]
    df_act['MONTH'] = month_end(df_act['ACTIVITY_DATE'])
    act_monthly = df_act.groupby(['CUSTOMER_NUMBER', 'MONTH']).agg(
        TOTAL_ACTIVITIES=('ACTIVITY_NO', 'sum'),
        UNIQUE_ACTIVITY_TYPES=('ACTIVITY_NAME', 'nunique')
    ).reset_index()
    
    print("--- 3. Merging All Data ---")
    # Base is all unique (CUSTOMER_NUMBER, MONTH) from all tables
    monthly_keys = pd.concat([
        df_dep[['CUSTOMER_NUMBER', 'MONTH']],
        df_lend[['CUSTOMER_NUMBER', 'MONTH']],
        df_card[['CUSTOMER_NUMBER', 'MONTH']],
        trans_monthly[['CUSTOMER_NUMBER', 'MONTH']],
        act_monthly[['CUSTOMER_NUMBER', 'MONTH']]
    ], ignore_index=True).drop_duplicates()
    
    base = monthly_keys.merge(cust_features, on='CUSTOMER_NUMBER', how='left')
    base = base.merge(df_dep, on=['CUSTOMER_NUMBER', 'MONTH'], how='left')
    base = base.merge(df_lend, on=['CUSTOMER_NUMBER', 'MONTH'], how='left')
    base = base.merge(df_card, on=['CUSTOMER_NUMBER', 'MONTH'], how='left')
    base = base.merge(trans_monthly, on=['CUSTOMER_NUMBER', 'MONTH'], how='left')
    base = base.merge(act_monthly, on=['CUSTOMER_NUMBER', 'MONTH'], how='left')
    
    # Fill numeric NaNs with 0
    num_cols = base.select_dtypes(include=[np.number]).columns
    base[num_cols] = base[num_cols].fillna(0)
    
    base = base.sort_values(['CUSTOMER_NUMBER', 'MONTH']).reset_index(drop=True)
    
    base.to_parquet(output_file, index=False)
    print(f"Successfully saved {output_file}. Shape: {base.shape}")

if __name__ == "__main__":
    main()
