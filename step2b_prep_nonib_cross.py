import pandas as pd
import numpy as np

def main():
    input_dir = 'output/clean_base'
    output_file = 'output/nonib_cross_data.parquet'
    
    print("--- 1. Loading and filtering Customer Data (Non-IB only) ---")
    df_customer = pd.read_parquet(f"{input_dir}/customer_clean.parquet")
    df_nonib = df_customer[df_customer['IS_IB'] == 0].copy()
    
    # Keep relevant customer features
    cust_features = df_nonib[['CUSTOMER_NUMBER', 'CLIENT_SEX', 'AGE', 'TENURE_DAYS']]
    nonib_customers = cust_features['CUSTOMER_NUMBER'].unique()
    
    print(f"Total Non-IB customers: {len(nonib_customers)}")
    
    print("--- 2. Processing Transaction Data ---")
    df_trans = pd.read_parquet(f"{input_dir}/transaction_clean.parquet")
    df_trans = df_trans[df_trans['CUSTOMER_NUMBER'].isin(nonib_customers)]
    
    # Create flags for Internal and External transfers
    df_trans['IS_INTERNAL'] = (df_trans['TRANS_LV2'] == 'Within_bank').astype(int)
    df_trans['IS_EXTERNAL'] = (df_trans['TRANS_LV2'] != 'Within_bank').astype(int)
    
    df_trans['INTERNAL_AMT'] = df_trans['TRANS_AMOUNT'] * df_trans['IS_INTERNAL']
    df_trans['EXTERNAL_AMT'] = df_trans['TRANS_AMOUNT'] * df_trans['IS_EXTERNAL']
    
    # Aggregation
    reference_date = pd.to_datetime('2020-01-01')
    trans_agg = df_trans.groupby('CUSTOMER_NUMBER').agg(
        TOTAL_TRANS_AMOUNT=('TRANS_AMOUNT', 'sum'),
        TOTAL_TRANS_COUNT=('TRANS_NO', 'sum'),
        MAX_TRANS_AMOUNT=('TRANS_AMOUNT', 'max'),
        LAST_TRANS_DATE=('TRANS_DATE', 'max'),
        Internal_Engagement_Amount=('INTERNAL_AMT', 'sum'),
        External_Outflow_Amount=('EXTERNAL_AMT', 'sum')
    ).reset_index()
    
    trans_agg['RECENCY_DAYS'] = (reference_date - trans_agg['LAST_TRANS_DATE']).dt.days
    trans_agg.drop('LAST_TRANS_DATE', axis=1, inplace=True)
    
    print("--- 3. Processing Deposit Data ---")
    df_deposit = pd.read_parquet(f"{input_dir}/deposit_clean.parquet")
    df_deposit = df_deposit[df_deposit['CUSTOMER_NUMBER'].isin(nonib_customers)]
    dep_agg = df_deposit.groupby('CUSTOMER_NUMBER').agg(
        MAX_CA_BALANCE=('AVG_CA_BALANCE', 'max'),
        MEAN_CA_BALANCE=('AVG_CA_BALANCE', 'mean'),
        MAX_TD_BALANCE=('AVG_TD_BALANCE', 'max'),
        MEAN_TD_BALANCE=('AVG_TD_BALANCE', 'mean')
    ).reset_index()
    
    print("--- 4. Processing Card Data ---")
    df_card = pd.read_parquet(f"{input_dir}/card_clean.parquet")
    df_card = df_card[df_card['CUSTOMER_NUMBER'].isin(nonib_customers)]
    card_agg = df_card.groupby('CUSTOMER_NUMBER').agg(
        MAX_CREDITCARD=('COUNT_CREDITCARD', 'max'),
        MAX_DEBITCARD=('COUNT_DEBITCARD', 'max')
    ).reset_index()
    
    print("--- 5. Processing Lending Data ---")
    df_lend = pd.read_parquet(f"{input_dir}/lending_clean.parquet")
    df_lend = df_lend[df_lend['CUSTOMER_NUMBER'].isin(nonib_customers)]
    lend_agg = df_lend.groupby('CUSTOMER_NUMBER').agg(
        MAX_LOAN_AMOUNT=('AVG_LOAN_AMOUNT', 'max'),
        MEAN_LOAN_AMOUNT=('AVG_LOAN_AMOUNT', 'mean')
    ).reset_index()
    
    print("--- 6. Processing Activity Data ---")
    df_act = pd.read_parquet(f"{input_dir}/activity_clean.parquet")
    df_act = df_act[df_act['CUSTOMER_NUMBER'].isin(nonib_customers)]
    act_agg = df_act.groupby('CUSTOMER_NUMBER').agg(
        TOTAL_ACTIVITIES=('ACTIVITY_NO', 'sum'),
        UNIQUE_ACTIVITY_TYPES=('ACTIVITY_NAME', 'nunique')
    ).reset_index()
    
    print("--- 7. Merging All Data ---")
    master_df = cust_features.merge(dep_agg, on='CUSTOMER_NUMBER', how='left')
    master_df = master_df.merge(card_agg, on='CUSTOMER_NUMBER', how='left')
    master_df = master_df.merge(lend_agg, on='CUSTOMER_NUMBER', how='left')
    master_df = master_df.merge(trans_agg, on='CUSTOMER_NUMBER', how='left')
    master_df = master_df.merge(act_agg, on='CUSTOMER_NUMBER', how='left')
    
    # Fill NaNs with 0 for numeric columns
    num_cols = master_df.select_dtypes(include=[np.number]).columns
    master_df[num_cols] = master_df[num_cols].fillna(0)
    
    # Save output
    master_df.to_parquet(output_file, index=False)
    print(f"Successfully saved {output_file}. Shape: {master_df.shape}")

if __name__ == "__main__":
    main()
