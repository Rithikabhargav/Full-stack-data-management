# Integration notes

The DQ-Recommender app is the unified application shell. Its existing semantic-duplicate section shares the active dataset, sidebar text-column selection and Streamlit session with the profiler and preprocessing agent. The semantic page defaults to the full dataset (up to 10,000 rows) so that injected duplicate records appended to the AG News demo file are not excluded by an initial 3,000-row cap.

Reviewed duplicate labels remain in the active Streamlit session. Download the label CSV if they need to be preserved between sessions.
