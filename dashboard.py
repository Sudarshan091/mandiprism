"""MandiPrism · local historical dashboard."""

import os
import sqlite3
import sys

import pandas as pd
import streamlit as st

# IDE "Run Python File" starts without the runtime required by st.navigation.
if __name__ == "__main__" and not st.runtime.exists():
    os.execl(sys.executable, sys.executable, "-m", "streamlit", "run", __file__,
             "--server.address=127.0.0.1")

from src import ui_components as ui

pages = [
    ("0_Market_Overview", "Market Overview", "dashboard", "overview"),
    ("1_Market_Analysis", "Market Analysis", "monitoring", "analysis"),
    ("2_Market_Comparison", "Market Comparison", "compare_arrows", "comparison"),
    ("3_Anomaly_Detection", "Anomaly Explorer", "troubleshoot", "anomalies"),
    ("4_Data_Information", "Data & Methodology", "menu_book", "methodology"),
]
page = st.navigation([
    st.Page(f"pages/{module}.py", title=title, icon=f":material/{icon}:", url_path=url)
    for module, title, icon, url in pages
])
st.set_page_config(page_title=f"{ui.PRODUCT_NAME} · {page.title}",
                   layout="wide", page_icon=":material/agriculture:")
ui.style()
try:
    page.run()
except (OSError, sqlite3.Error, pd.errors.DatabaseError) as exc:
    st.error(f"Cannot read the local snapshot. {exc}", title="Database unavailable")
    st.caption("Check database/mandi.db. From the project root, build from the validated input and refresh.")
    st.code("python scripts/prepare_data.py\npython scripts/build_database.py", language="bash")
except ValueError as exc:
    st.error(str(exc), title="Check the selection and snapshot")
    st.caption("Reset the filters or verify the database schema and units before continuing.")
finally:
    ui.footer()

    
