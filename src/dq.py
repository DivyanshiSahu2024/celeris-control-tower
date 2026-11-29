"""Machine-readable data-quality log."""
import json
import pandas as pd

class DQLog:
    def __init__(self):
        self.items = []
        self.summary = {}

    def add(self, file, issue, rows, action, category="error", note=""):
        rows = int(rows)
        if rows > 0:
            self.items.append(dict(file=file, issue_type=issue, rows_affected=rows,
                                   classification=category, action=action, note=note))

    def to_frame(self):
        return pd.DataFrame(self.items)

    def save(self, path_csv, path_json):
        df = self.to_frame()
        df.to_csv(path_csv, index=False)
        with open(path_json, "w") as f:
            json.dump({"issues": self.items, "summary": self.summary}, f, indent=2, default=str)
