# src/data_processing.py
# This script loads, merges, and cleans the Amazon review and metadata files.
# This version is adapted to read uncompressed .json files.

import pandas as pd
import json
import os

# --- 1. Configuration: Define file paths ---
# This setup assumes you are following the recommended project structure.
# The script can be run from the root of your project folder.

# Input file paths (in the 'raw' data folder) - now with .json extension
RAW_DATA_DIR = 'data/raw'
REVIEWS_FILE = os.path.join(RAW_DATA_DIR, 'Clothing_Shoes_and_Jewelry_5.json')
META_FILE = os.path.join(RAW_DATA_DIR, 'meta_Clothing_Shoes_and_Jewelry.json')

# Output file path (in the 'processed' data folder)
PROCESSED_DATA_DIR = 'data/processed'
OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, 'merged_clothing_data.csv')

# --- 2. Helper Function to Parse Line-Delimited JSON ---
# The data files are not standard JSON. Each line is a separate JSON object.
# This function now reads a regular text file line by line.

def parse_json_lines(path):
    """
    Parses a file where each line is a JSON object.
    
    Args:
        path (str): The path to the .json file.
        
    Returns:
        list: A list of dictionaries, where each dictionary is a parsed JSON object.
    """
    data = []
    print(f"Parsing file: {path}...")
    try:
        # Use standard open() for .json files, specifying UTF-8 encoding is a good practice
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                # Use strip() to remove leading/trailing whitespace, including newlines
                data.append(json.loads(line.strip()))
        print("Parsing complete.")
        return data
    except FileNotFoundError:
        print(f"Error: File not found at {path}. Please check the path and filename.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON in {path}: {e}")
        print("Please ensure the file contains valid line-delimited JSON.")
        return None

# --- 3. Main Data Processing Logic ---

def main():
    """
    Main function to execute the data loading, merging, and saving process.
    """
    print("Starting data processing pipeline...")

    # --- Load the datasets ---
    reviews_data = parse_json_lines(REVIEWS_FILE)
    meta_data = parse_json_lines(META_FILE)

    # Check if data was loaded successfully
    if reviews_data is None or meta_data is None:
        print("Halting execution due to file loading errors.")
        return

    # Convert lists of dictionaries to pandas DataFrames
    print("Converting data to pandas DataFrames...")
    df_reviews = pd.DataFrame(reviews_data)
    df_meta = pd.DataFrame(meta_data)
    print(f"Loaded {len(df_reviews)} reviews and {len(df_meta)} item metadata records.")

    # --- Merge the DataFrames ---
    # We use a 'left' merge to ensure we keep all reviews from the 5-core set,
    # and match them with available metadata.
    print("Merging reviews and metadata on 'asin' (product ID)...")
    df_merged = pd.merge(df_reviews, df_meta, on='asin', how='left')
    print(f"Merged DataFrame has {len(df_merged)} rows.")

    # --- Clean and Select Relevant Columns ---
    # The merged DataFrame has many columns. Let's select only the ones we need
    # to keep our dataset clean and manageable.
    print("Selecting relevant columns for the final dataset...")
    
    # Define the columns you want to keep
    # You can add or remove columns here as needed for your research
    relevant_columns = [
        'reviewerID', 'asin', 'overall', 'reviewText', 'summary', 'unixReviewTime',
        'title', 'brand', 'category', 'description', 'feature', 'imageURLHighRes'
    ]
    
    # Filter the DataFrame to keep only these columns
    # We also check which of these columns actually exist in the merged frame
    existing_columns = [col for col in relevant_columns if col in df_merged.columns]
    df_final = df_merged[existing_columns]
    
    # --- Clean rows with missing essential data ---
    print(f"\n原始记录数: {len(df_final)}")

    # The core of our research requires images and review text, so these must exist.
    # Drop rows where 'imageURLHighRes' or 'reviewText' is NaN.
    essential_columns = ['imageURLHighRes', 'reviewText']
    df_final = df_final.dropna(subset=essential_columns)

    print(f"Number of records after cleaning those missing images or review text: {len(df_final)}")

    # --- Save the Processed Data ---
    # Saving to a CSV file is convenient for future loading and analysis.
    
    # First, ensure the output directory exists
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    print(f"Saving the final processed data to: {OUTPUT_FILE}")
    df_final.to_csv(OUTPUT_FILE, index=False)
    
    print("\n--- Data Processing Complete! ---")
    print(f"Final dataset has {len(df_final)} records and {len(df_final.columns)} columns.")
    print("You can now find your processed data at 'data/processed/merged_clothing_data.csv'.")
    print("\nFirst 5 rows of the final data:")
    print(df_final.head())


# --- 4. Run the script ---
if __name__ == '__main__':
    main()
