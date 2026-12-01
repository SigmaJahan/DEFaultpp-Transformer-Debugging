# Developer study responses

De-identified responses of the 21 participants, in two counterbalanced
survey forms (A with 12 participants, B with 9). Each participant answered
two debugging scenarios without help and two with the DEFault++ diagnosis.

| File | Contents |
| --- | --- |
| `responses_form_a.csv`, `responses_form_b.csv` | one row per participant: role, ML/DL experience, prior transformer debugging, and for each scenario the chosen repair, confidence and time, then the agreement and preference questions |
| `answer_key.json` | for each scenario, the correct repair option and the free-text Other answers that state the same fix |

Each scenario lists four repair options and an Other field. The responses
were collected anonymously. Timestamps, the email field, and the
eligibility and consent answers are removed.

Three answers used the Other field instead of a listed option. Each one
restates the correct repair option in different words. We compared each
of them with the fix from the source issue and scored all three as
correct. `answer_key.json` lists these three answers under
`accepted_other_answers`, so anyone can check the scoring.

`experiments/developer_study.py` reads these files and runs the analysis.
