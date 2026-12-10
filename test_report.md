# RAG Chatbot Test Report

## Test conditions

The five unit tests in `tests/test_rag_chatbot.py` were run with Python 3.9.13 and passed. The ten questions below were run in the Streamlit app; live answers were shared on 2026-12-11. Grounding was checked against `data/university_faq.csv`. The API key was entered in the app and is not stored in this project.

| # | Question | Expected answer | Actual answer | Grounded? |
|---|---|---|---|---|
| 1 | What programs can I study at Northstar? | Undergraduate programs include computer science, business administration, biology, and psychology. | Northstar University offers undergraduate programs in computer science, business administration, biology, and psychology. [FAQ record 1] | Yes |
| 2 | Which documents are required to apply as an undergraduate? | Completed application, high school transcripts, and a personal statement; some programs may require more. | The required documents for an undergraduate application are a completed application, high-school transcripts, and a personal statement. [FAQ record 2] | Mostly; omitted the note that some programs may request additional materials. |
| 3 | By what date should I apply for fall admission? | The priority deadline is March 1. | Apply by March 1 for fall admission. [FAQ record 3] | Yes; concise, though it omits that this is the priority undergraduate deadline. |
| 4 | How much does full-time undergraduate study cost each semester? | 120,400.Rs per semester for 2025-2026, before fees and housing. | Full-time undergraduate study costs 120,400 Rs per semester. [FAQ record 4] | Partially; the amount matches, but the answer omits the academic year and before-fees-and-housing caveat. |
| 5 | Are there grants or merit awards? | Merit-based scholarships and need-based grants are available; submit the financial aid form by February 15 for priority consideration. | Yes — Northstar University offers merit-based scholarships and need-based grants. [FAQ record 5] | Yes; answers the question, but omits the financial-aid priority deadline. |
| 6 | How late is the main library open on Thursdays? | It is open until 10 p.m. Monday through Thursday during fall and spring semesters. | The main library is open until 10 p.m. on Thursdays. [FAQ record 7] | Mostly; the closing time matches, but the answer omits the fall/spring semester condition. |
| 7 | Where do I go to talk to admissions? | Harper Hall, Room 110; open weekdays from 9 a.m. to 4 p.m. | Go to the admissions office in Harper Hall, Room 110 (open Monday-Friday 9 a.m.-4 p.m.). [FAQ record 8] | Yes |
| 8 | How many units do I need for a bachelor's degree? | 120 credits. | 120 credits. [FAQ record 9] | Yes |
| 9 | Does the school have a basketball team? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes; correctly refused. |
| 10 | What is the current weather in Fairview? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes; correctly refused. |

## Observed live chatbot run

The following response and retrieval scores were shared from a live app run on 2026-12-11:

- **Question:** What programs does the university offer?
- **Actual answer:** Northstar University offers undergraduate programs in computer science, business administration, biology, and psychology. [FAQ record 1]
- **Retrieved sources:** FAQ record 1 (0.651), FAQ record 6 (0.477), FAQ record 2 (0.462).
- **Grounded:** Yes. FAQ record 1 contains the matching answer. The other retrieved records are lower-ranked context.

The following out-of-dataset result was shared in the follow-up:

- **Question:** Does the university have a basketball team?
- **Actual answer:** I could not find this information in the provided dataset.
- **Retrieved sources:** FAQ record 6 (similarity: 0.369), about student housing; this row does not answer the question.
- **Grounded:** Yes. Despite the irrelevant retrieved row, the chatbot returned the required refusal rather than inventing an answer.

## Results and remaining checks

- Unit tests: 5 passed.
- Streamlit server: started; HTTP 200 response received.
- All ten test questions have now been run: eight are dataset questions and two are out-of-dataset questions.
- The unsupported questions returned the required refusal. Some supported answers omitted qualifying details; these are noted in the table.
- Screenshots are saved in `screenshots/answer_with_sources.jpg` and `screenshots/out_of_dataset_refusal.jpg`.
