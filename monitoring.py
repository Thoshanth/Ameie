"""
Phase 5: Production MLOps
Monitoring Layer using Evidently AI to track Data Drift and Model Performance.
"""

import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TextOverviewPreset

class AMEIEMonitor:
    def __init__(self):
        self.reference_data = None
        self.production_data_log = []
    
    def load_reference_data(self, df: pd.DataFrame):
        """
        Load reference evaluation dataset (golden set).
        Expected columns: ['query', 'context', 'answer', 'is_hallucinated']
        """
        self.reference_data = df
        print(f"Loaded reference dataset with {len(df)} samples.")

    def log_prediction(self, query: str, context: str, answer: str, is_hallucinated: bool):
        """
        Logs a production query for later drift evaluation.
        """
        self.production_data_log.append({
            "query": query,
            "context": context,
            "answer": answer,
            "is_hallucinated": is_hallucinated
        })

    def generate_data_drift_report(self) -> str:
        """
        Generates HTML Report tracking Drift and Text Data issues in real-time batches.
        """
        if self.reference_data is None or len(self.production_data_log) == 0:
            return "Insufficient data to generate drift report. Log more productions results."
            
        current_data = pd.DataFrame(self.production_data_log)
        
        # Configure text-focused Data Drift report
        report = Report(metrics=[
            DataDriftPreset(),
            TextOverviewPreset(column_name="query")
        ])
        
        report.run(reference_data=self.reference_data, current_data=current_data)
        report_path = "evidently_drift_report.html"
        report.save_html(report_path)
        print(f"Drift report generated at {report_path}")
        return report_path
