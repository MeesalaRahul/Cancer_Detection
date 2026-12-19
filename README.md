# Liver health visit planner and Cohort Lab

[Open the visit planner and Cohort Lab](https://meesalarahul.github.io/Portfolio/cohorts/).

## Visit planner

Open web/index.html or serve web/ as a static directory. Eight optional-to-use questions help organize a conversation with a clinician. Answers remain in the document and never enter a model. The form provides symptom prompts, urgent warnings, a printable summary, published US population statistics and a calculator using the visitor's own quotes. Clear answers resets the questions and budget. Printing creates a separate copy, which the user should protect.

A questionnaire cannot establish or exclude liver cancer, determine stage, predict an individual's survival or produce a personal treatment quote. The prompts are educational and have not been clinically validated. The interface cites [NHS symptoms](https://www.nhs.uk/conditions/liver-cancer/symptoms/), [risk factors](https://www.nhs.uk/conditions/liver-cancer/causes/), [urgent signs](https://www.nhs.uk/conditions/cirrhosis/), [diagnostic tests](https://www.nhs.uk/conditions/liver-cancer/tests-and-next-steps/) and [NCI SEER population statistics](https://seer.cancer.gov/statfacts/html/livibd.html). Run node --test visit.test.cjs for message priority and budget arithmetic.

## Separate fictional regression demo

The expandable Cohort Lab uses 1,200 simulated cohorts. None of the questionnaire answers influence the two synthetic outputs.

Use python -m pip install -r requirements.txt in a virtual environment, then python app.py. Open http://127.0.0.1:8093/. Run python -m unittest for API tests. Flask serves web/ and accepts POST /predict with exactly access, screening, serviceCost and utilization as four fictional indices from 0 to 100. It does not accept health questions. GET /health checks availability.

Install requirements-train.txt to run python train_model.py and regenerate web/model.json. Model metrics only describe the generated data.
