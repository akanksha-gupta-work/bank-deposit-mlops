import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

reference = pd.read_csv("drift_reference_train.csv")
current = pd.read_csv("drift_current_test.csv")

report = Report([DataDriftPreset()])
result = report.run(current_data=current, reference_data=reference)
result.save_html("drift_report.html")
print("Saved drift_report.html")