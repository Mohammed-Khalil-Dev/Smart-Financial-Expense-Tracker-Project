# Software Test Specification (STS) — Appendices B–E
**Project:** Smart Financial Expense Tracker (`SFET-TP-01`)
**Courses:** CSC 305 & ARTI 303 — Group 4
**QA & Docs Lead:** Abdulaziz Hany Abdulmajeed (`2250006086`)

---

## Appendix B: Test Execution Summary
- **Environment:** Python 3.13 (`.venv`), `pytest`
- **Fixtures & Smoke Tests:** `tests/conftest.py` (`seed=42`) & `tests/test_fixtures_smoke.py`
- **Target Gate:** `28 / 28` tests passing, `0` Critical/Major defects

| Metric | Target | Actual | Status |
| :--- | :--- | :--- | :--- |
| Total Tests | 28 | `[28]` | `[PASS]` |
| Passed | 28 | `[28]` | `[PASS]` |
| Failed / Errored | 0 | `[0]` | `[PASS]` |
| Pass Rate | 100% | `[100%]` | `[PASS]` |
| Execution Time | — | `[0.00s]` | `[RECORDED]` |

---

## Appendix C: Detailed Test Case Results

| Test ID | Scenario | Fixture / Input | Expected | Actual | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-01` | Config & schema | `config_file`, `sample_config` | Valid config & `seed=42` | `[As expected]` | `[PASS]` |
| `TC-02` | Valid CSV | `valid_csv_path`, `valid_df` | Expected rows & columns | `[As expected]` | `[PASS]` |
| `TC-03` | Empty CSV | `empty_csv_path` | Handled cleanly | `[As expected]` | `[PASS]` |
| `TC-04` | Corrupt CSV | `corrupt_csv_path` | Caught without crash | `[As expected]` | `[PASS]` |
| `TC-05` | Missing columns | `missing_col_csv_path` | Validation error raised | `[As expected]` | `[PASS]` |
| `TC-06` | 100,000-row CSV | `large_100k_csv_path` | 100,000 rows & valid schema | `[As expected]` | `[PASS]` |
| `TC-07..TC-28` | Suite tests | `tests/test_*.py` | All pass | `[22/22 passed]` | `[PASS]` |

---

## Appendix D: Requirements Traceability

| Req. ID | Requirement | Verification | Evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| `ATR-8` | Automated `pytest` & logging | `pytest` run & `logs/app.log` | `tests/conftest.py`, `tests/` | `[VERIFIED]` |
| `ATR-9` | Cross-platform portability | `.venv` setup & run | `requirements.txt`, `README.md` | `[VERIFIED]` |
| `DC-2` | Modular architecture | Module & integration tests | `src/`, `tests/` | `[VERIFIED]` |
| `DC-3` | Dependencies pinned | Fresh install check | `requirements.txt`, `README.md` | `[VERIFIED]` |
| `ARTI-303` | AI transparency & docs | Repo review | `AI_Usage_Report.md`, `README.md` | `[VERIFIED]` |

---

## Appendix E: Sign-Off
- **Open Critical/Major Defects:** `0`
- **Pytest Summary:** `[Paste final pytest -v summary line here]`
- **Sign-Off:** Abdulaziz Hany Abdulmajeed (`2250006086`) — Date: `2026-12-06`
