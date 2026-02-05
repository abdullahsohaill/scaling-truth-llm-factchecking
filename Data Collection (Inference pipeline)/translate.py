import time
import os
import argparse

import numpy as np
import pandas as pd
from googletrans import Translator # pip install googletrans (have to make some adjustments to client obj after install)

translator = Translator()
CHECKPOINT_INTERVAL = 200

def get_translation(response: str) -> str:
    # Translate this into english
    translated = translator.translate(response,
                                      dest='en')
    return translated.text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translating a column in a given CSV file to English.")
    parser.add_argument('--input_csv', type=str, required=True, help="The CSV file containing the sentences to translate in a single column.")
    parser.add_argument('--column', type=str, default='claim', help="Name of the column containing the sentences to translate.")
    args = parser.parse_args()

    fname = args.input_csv
    col_name = args.column

    df = pd.read_csv(fname)

    OUT_DIR = "out_tr"
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, os.path.basename(fname))

    if os.path.exists(out_path):
        df = pd.read_csv(out_path)
        print(f"Continuing with file found at {out_path}")

    if 'translated_claim' not in df.columns:
        df['translated_claim'] = np.nan
    
    for idx in range(len(df)):
        if pd.isna(df.at[idx, 'translated_claim']):
            response = df.at[idx, 'claim']
            lang = df.at[idx, 'language']

            try:
                df.at[idx, 'translated_claim'] = response if lang == 'en' else get_translation(response)
                time.sleep(1)
            except Exception as e:
                df.to_csv(out_path, index=False)
                print(f"Encountered issue at {idx+1} - saving progress so far...")
                print(f"Error: {e}")

        # Save progress periodically
        if idx % CHECKPOINT_INTERVAL == 0:
            df.to_csv(out_path, index=False)
            print(f"Checkpoint saved at row {idx+1}")
            time.sleep(1)

    df.to_csv(out_path, index=False)
    print("COMPLETED")