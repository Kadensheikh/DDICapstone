# Data

| Folder | Contents | In Git? |
|---|---|---|
| `raw/` | The 9 files from the Zenodo v2 release. **Never edit them.** | No |
| `interim/` | Intermediate files: drug identity table, filtered evidence, PubChem and ChEMBL caches | No |
| `processed/` | Final, small outputs: drug table, pair table, node features, graph, splits | Yes, if each file is under ~50 MB |

## Files that belong in `raw/`

Download `DDI_2026_final_data_files.zip` from https://zenodo.org/records/21597970 and put these 9 files in `raw/`:

| File | Approx. size |
|---|---|
| `ddi_pubchem_resolved_qc_with_atc.csv` | 287 MB (primary input) |
| `ddi_pubchem_resolved_qc.csv` | 269 MB |
| `ddi_dropped_unresolved_qc.csv` | 54 MB |
| `ddi_removed_non_drug_entities.csv` | 5.5 MB |
| `drug_atc_lookup.csv` | 0.2 MB |
| `drug_name_mapping_table.csv` | 0.2 MB |
| `drug_name_mapping_unresolved.csv` | 15 KB |
| `final_unique_drug_inventory_with_cid_atc.csv` | 0.2 MB |
| `final_dataset_counts.csv` | < 1 KB |

**On Kaden's laptop:**
- **The first 8 files** are in `AICap/DDI_2026_final_data_files/`.
- **`final_dataset_counts.csv`** is in `AICap/TestDataset/Prime_data_clean/FDASET/DDI_2026_final_data_files/DDI_2026_final_data_files/`. That's the only plain-CSV copy; the main folder has only the Excel version.
- **The Excel copies** (`*.csv.xlsx`) aren't needed.

What each file contains: `docs/data/data_findings.md`.
