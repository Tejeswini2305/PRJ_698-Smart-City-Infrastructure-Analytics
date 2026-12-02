\# Streamlit Dashboard



The project includes an interactive dashboard developed using Streamlit to present traffic analytics, traffic prediction, and road damage detection results.



\## Dashboard Sections



\### 1. Overview

Provides a summary of the available traffic and road damage analysis results.



\### 2. Traffic Analytics

\- Displays historical traffic patterns.

\- Compares traffic across four junctions.

\- Analyses hourly and weekday/weekend trends.



\### 3. Traffic Prediction

\- Displays actual versus predicted traffic.

\- Presents Random Forest model evaluation metrics.

\- Allows traffic prediction results to be explored by junction.



\### 4. Road Damage Detection

\- Displays road damage detection results.

\- Presents annotated road images for visual inspection.

\- Shows detected damage categories.



\### 5. Integrated Insights

Combines available traffic and road damage analysis results into a unified dashboard view.



\## Running the Dashboard



From the project root directory, activate the virtual environment, install the required dependencies, and run:



```bash

streamlit run src/dashboard/app.py

```



\## Data Requirements



The dashboard reads processed traffic data, road damage analysis results, and integrated summary files from the external `PRJ\_698\_DATA` directory.



Ensure the required datasets and generated CSV files are available before launching the dashboard.



Refer to the root README for setup instructions.

