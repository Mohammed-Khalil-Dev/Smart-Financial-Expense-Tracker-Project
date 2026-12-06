# AI Usage Report — Smart Financial Expense Tracker

**Course:** ARTI 303 (Programming for Artificial Intelligence) & CSC 305 (Software Engineering)  
**Institution:** College of Computer Science & Information Technology (CSIT), Imam Abdulrahman Bin Faisal University (IAU)  
**Group:** Group 4 (Term 1, 2026/2027)  
**Report Author (QA & Docs Lead):** Abdulaziz Hany Abdulmajeed (`2250006086`)  

---

## 1. Purpose & AI Transparency Policy

In accordance with ARTI 303 Final Project Guidelines (AI Tool Transparency), this report documents how generative AI tools assisted Group 4 during the development and documentation of the **Smart Financial Expense Tracker**[cite: 10]. All AI-assisted drafts and code suggestions were reviewed by team members, aligned with our SRS, SDD, and SPMP specifications, and verified locally through `pytest` and Streamlit execution[cite: 4, 7, 8, 10].

---

## 2. Generative AI Tools Used

| Tool Name | Role in Project |
| :--- | :--- |
| **Google Gemini** | Drafting `pytest` fixture boilerplate (`tests/conftest.py`), organizing repository documentation (`README.md`, `AI_Usage_Report.md`), and checking alignment against project requirements and design documents[cite: 4, 7, 10, 13]. |
| **ChatGPT (OpenAI)** | Assisting with early technical phrasing, debugging Python/Pandas/PyTorch snippets, and structuring project notes during development. |

---

## 3. Prompt Log & Generated Assistance Summary

| # | Target / Topic | Prompt Summary | AI-Generated Assistance | Human Verification & Edits |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `tests/conftest.py` & fixtures | Create deterministic `pytest` fixtures (`seed=42`) matching the 6-column expense schema (`transaction_id`, `date`, `category`, `description`, `amount`, `payment_method`) for valid, empty, corrupt, missing-column, and 100k-row CSV cases[cite: 4, 5, 13]. | Generated `tmp_path` fixtures (`valid_df`, `valid_csv_path`, `empty_csv_path`, `corrupt_csv_path`, `missing_col_csv_path`, `large_100k_csv_path`) and a sample config dictionary[cite: 7]. | Checked schema columns against `config.json` and SDD Section 6, paired with `test_fixtures_smoke.py`, and ran `pytest` locally to verify deterministic outputs[cite: 7, 13]. |
| **2** | Cleaning & visualization (`src/cleaning/`, `src/visualization/`) | Review Pandas cleaning steps (deduplication, date/amount casting, IQR outliers) and Matplotlib/Seaborn figure cleanup[cite: 7]. | Suggested `pd.to_datetime`, IQR filtering logic, and calling `plt.close(fig)` after saving PNG exports[cite: 7]. | Tested against edge-case CSV inputs and checked runtime log entries in `logs/app.log`[cite: 7]. |
| **3** | PyTorch pipeline & MLP (`src/pipelines/`, `src/models/`) | Outline a CPU-friendly PyTorch `Dataset`, `DataLoader` split (`seed=42`), and 3-layer MLP (`D -> 64 -> 32 -> 1`) for anomaly flagging[cite: 7, 8]. | Provided `Dataset` length/NaN/Inf checks and a `nn.Module` linear stack with ReLU and dropout[cite: 7]. | Verified batch shapes, deterministic train/validation splitting, and smooth execution on CPU-only student laptops[cite: 7, 8]. |
| **4** | Repository docs (`README.md`, `AI_Usage_Report.md`) | Structure setup, virtual environment, run commands, testing, and AI usage documentation for the repository root[cite: 8, 10, 13]. | Drafted Markdown sections covering `.venv` setup, `requirements.txt`, `pytest -v`, architecture, and AI transparency log[cite: 8, 10, 13]. | Verified commands, paths, team IDs, and repository structure on GitHub before committing[cite: 4, 13, 14]. |

---

## 4. Verification & Independent Work Statement

- **Architecture & Specifications:** Project scope, the CSV schema, IEEE 830 SRS requirements, IEEE 1016 SDD diagrams, and IEEE 1058 SPMP plans were authored and maintained by Group 4[cite: 4, 7, 8].
- **Testing & Local Execution:** All components were checked locally on Python 3.13 / Streamlit (`localhost:8501`) with offline/local-only data handling (no live banking APIs or cloud deployments) and verified via `pytest`[cite: 7, 8].
- **Independent Responsibility:** Each team member reviewed and verified their assigned modules and deliverables before merging or submitting[cite: 8].

---

## 5. Team Contributions

| ID | Member Name | Assigned Area |
| :--- | :--- | :--- |
| `2250009162` | Mohammed Amin Mansour Ali | Project coordination, SRS/SDD sections, cleaning (`src/cleaning/`), and Streamlit UI (`src/ui/app.py`)[cite: 6, 8] |
| `2250006259` | Mohammed Khalil Alkhalil | Lead architecture, repository/PR integration, `src/main.py`, and SDD/SPMP integration[cite: 6, 8] |
| `2250004271` | Faris Othman Alghamdi | SPMP WBS & staffing, `config.json` & logging (`src/utils/`), and cleaning helpers[cite: 6, 8] |
| `2250006142` | Ibrahim Abdulrahman Alzahrani | SDD design considerations, EDA plots, correlation heatmaps, and figure export (`src/visualization/`)[cite: 6, 8] |
| `2250007201` | Battal Abdulaziz Alamri | Feature engineering, PyTorch `Dataset`/`DataLoader` (`src/pipelines/`), and 3-layer MLP (`src/models/`)[cite: 6, 8] |
| `2250006086` | Abdulaziz Hany Abdulmajeed | QA fixtures (`tests/conftest.py`), `pytest` regression suite, STS Appendices B–E, `README.md`, and `AI_Usage_Report.md`[cite: 6, 8, 13] |
