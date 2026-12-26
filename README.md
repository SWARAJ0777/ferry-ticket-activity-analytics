# Ferry ticket activity analytics
    pip install -r requirements.txt
    streamlit run app.py
    pytest
Place the CSV at `data/tickets.csv` (not committed) or upload it in the sidebar. Findings and method: `reports/findings.md`.

Publish: `gh repo create ferry-capacity-utilization-analytics --public --source=. --push`
Deploy: at share.streamlit.io choose the repo and `app.py`. Upload the CSV in the app, or commit it if you have permission to publish it.
