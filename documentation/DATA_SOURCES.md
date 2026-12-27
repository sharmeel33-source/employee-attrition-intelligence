# Data sources

**The dataset is fictional.** It is not operational data from any company.

| Item | Detail |
|---|---|
| Name | IBM HR Analytics Employee Attrition & Performance |
| Retrieved from | https://github.com/IBM-Labs/employee-attrition-aif360, `data/emp_attrition.csv` |
| Retrieved on | 2026-12-28 |
| SHA-256 | `a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659` |
| Rows / columns | 1,470 / 35 |
| Licence as stated by that repository | Database: ODbL 1.0. Contents: DbCL 1.0 |
| Original listing named by that repository | https://www.kaggle.com/pavansubhasht/ibm-hr-analytics-attrition-dataset |

## Provenance limits
- That IBM repository says the data was supplied by Kaggle. The statement that IBM data
  scientists created it as fictional data comes from the Kaggle listing as commonly
  quoted; the listing needs a login and was **not re-read** during this build.
- No collection method, date range or generating process is documented. The IBM
  repository's Apache-2.0 licence covers its code.
- The original file is stored unchanged. `scripts/download_data.py` re-fetches it and
  verifies the checksum.
