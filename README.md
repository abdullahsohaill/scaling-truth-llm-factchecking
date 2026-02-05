# Scaling Truth: The Confidence Paradox in AI Fact-Checking

> This repository contains the data, inference pipeline, and analysis code for *Scaling Truth*, a study on LLMs’ confidence behavior in automated fact‑checking.

---

## 1. System Requirements

- **OS**: Windows 10 (64‑bit), Ubuntu 20.04+, or macOS 12+
- **Python**: 3.8 – 3.11.8
- **Jupyter Notebook**: v2024.2.0 (for `.ipynb` analysis files)
- **Hardware**: Standard desktop/laptop CPU; GPU optional for faster inference

---

## 2. Installation Guide

### 2.1 Clone & Navigate
```bash
Download the complete folder containing all code and datasets.
```

### 2.2 Inference Pipeline Dependencies
```bash
cd "Data Collection (inference pipeline)"
# (Optional) create and activate a virtual environment
env=".venv" && python3 -m venv "$env" && source "$env/bin/activate"

pip install -r requirements.txt
```
> **Typical install time:** 2–5 minutes on a normal desktop computer

### 2.3 Analysis Notebook Dependencies
```bash
cd ../"Data Analysis scripts"
pip install pandas numpy matplotlib seaborn scikit-learn tqdm jupyter
```
> **Typical install time:** less than 30 minutes on a normal desktop computer

---

## 3. Tutorial: Running the Inference Pipeline

Follow these steps to generate model responses and predictions on your claim dataset:

1. **Create `.env` file**
   - In the same folder as `main.py`, create a file named `.env`.
   - Add each key on its own line:
     ```text
     OPENAI_API_KEY=<your_openai_key>
     DEEPINFRA_API_KEY=<your_deepinfra_key>
     DEEPINFRA_BASE_URL=<your_deepinfra_url>
     ```
     > *Tip:* You can also substitute Anyscale or another AI infrastructure provider.

2. **Install requirements**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run inference**
   ```bash
   python main.py \
     --model_name "meta-llama/Llama-2-7b-chat-hf" \
     --input_file /full/path/to/subsets/llama-7b-prompt-1.csv \
     --prompt_type 1
   ```
   - `--model_name`: Hugging Face model identifier
   - `--input_file`: CSV containing your claims
   - `--prompt_type`: Integer index of the prompt template (see `user_msg_prompts.json`)

4. **Monitor output**
   - As the script runs, an `out/` folder is created.
   - **metadata.json**: run summary
   - **output CSV**: saved every 500 rows, containing columns:
     `claim`, `response`, `translated`, `pred`, plus original claim fields.
   - If interrupted, rerun the same command; it will resume from the last-processed claim.

5. **Post-process translations**
   ```bash
   python translate.py --input_csv out/<run_identifier>.csv
   ```
   - Generates translated text for manual annotation.

6. **Expected runtime**
   - ~a few hours for a 5 000‑claim subset on a standard desktop CPU.

---

## 4. Tutorial: Running the Data Analysis Notebooks

Use these notebooks to reproduce all study figures and statistics.

1. **Verify environment**
   - Python 3.11.8+
   - Jupyter Notebook v2024.2.0

2. **Prepare datasets**
   - Unzip **Datasets/Datasets.zip** in the `Data Analysis scripts/` folder so you have:
     ```text
     Data Analysis scripts/
     ├── final-set/
     ├── global_north_south.csv
     ├── Original_Claims.csv
     ├── Generalization-RQ5-Results/
     └── InDistribution-RQ5-Results/
     ```
   - Create two empty folders at the same level:
     ```text
     language-sets/
     global_north_south/
     ```

3. **Launch Jupyter**
   ```bash
   cd "Data Analysis scripts"
   jupyter notebook
   ```

4. **Run notebooks in order**
   - **analysis.ipynb**
     - Generates performance curves and heatmaps
   - **p_values.ipynb**
     - Computes error bars and p-values
   - **dunning_kruger.ipynb**
     - Plots Dunning–Kruger confidence patterns

   > **Tip:** You can click **Run All** or execute each cell sequentially.

5. **Expected runtime**
   - ≤ 15 minutes total on a normal desktop CPU

6. **Results**
   - Figures and tables will be saved in each notebook’s output directory.

---

## 5. Data & File Structure

```
scaling-truth/
├── Data Collection (inference pipeline)/
│   ├── main.py
│   ├── translate.py
│   ├── requirements.txt
│   └── user_msg_prompts.json
│
├── Data Analysis scripts/
│   ├── analysis.ipynb
│   ├── dunning_kruger.ipynb
│   ├── p_values.ipynb
│   ├── final-set/
│   ├── global_north_south/
│   ├── Original_Claims/
│   ├── Generalization-RQ5-Results/
│   ├── InDistribution-RQ5-Results/
│   ├── language-sets/
│   └── global_north_south/
│
├── Datasets/
│   └── Datasets.zip
│
├── README.md              # ← this file
└── .gitignore
```

### 5.1 Dataset Zips
- **final-set.zip**: Balanced 5 000-claim subset (2 967 false, 2 033 true; 47 languages; 174 publishers)
- **global_north_south.zip**: `global_north_south.csv` with numeric indicator (1=North; 0=South; 2=Indistinguishable)
- **Original_Claims.zip**: Full filtered claims dataset (True/False only)
- **Generalization-RQ5-Results.zip**: Claims dated *after* LLM training cut-offs
- **InDistribution-RQ5-Results.zip**: Claims dated *within* LLM training period

Each extracted CSV contains the following columns (see section 6 for definitions):
```
claim, claimant, claim date, text review, title,
publisher name, publisher site, language, review date,
response, translated, pred
```

---

## 6. Column Definitions

| Column                 | Description                                                            |
| ---------------------- | ---------------------------------------------------------------------- |
| **claim**              | Original claim text                                                    |
| **claim date**         | Date when the claim was made (YYYY‑MM‑DD)                              |
| **text review**        | Initial True/False label assigned by publisher                         |
| **title**              | Title of the review article or page                                    |
| **claimant**           | Person or entity who made the claim                                    |
| **publisher name**     | Name of the publisher reviewing the claim                              |
| **publisher site**     | URL of the publisher’s website                                         |
| **language**           | Language of the review text                                            |
| **review date**        | Date when the claim was reviewed (YYYY‑MM‑DD)                          |
| **response**           | Raw LLM output                                                         |
| **translated**         | Translated response used for annotation                                |
| **pred**               | Final assigned label by annotator (True, False, Other)                 |
| **Global North/South** | Numeric indicator: 1=Global North; 0=Global South; 2=Indistinguishable |
| **Unnamed: 0**         | Auto‑generated index column (present in some CSV exports)              |

---

## 7. Code & Environment

- **Python**: ≥ 3.8 (3.11.8 recommended)
- **Key packages**:
  - `pandas` v2.2.3
  - `numpy` v1.26.4
  - `scikit-learn` v1.3.1
  - `tqdm` v4.66.1
  - `matplotlib` v3.8.0
  - `seaborn` v0.13.0
  - `Jupyter Notebook` v2024.2.0

---

## 8. Reproducing Quantitative Results

Run the analysis notebooks (Section 4) in order to regenerate all figures, tables, and statistics from this study.

---

## 9. Access Information

Data sourced from Google Fact Check Explorer:
```
https://toolbox.google.com/factcheck/
```

---
