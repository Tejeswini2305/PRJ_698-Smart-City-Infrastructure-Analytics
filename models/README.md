\# Model Information



This directory is intended to store the trained and pretrained model files used in the Integrated Smart City Infrastructure Monitoring and Urban Analytics Platform.



\## Models Used



\### 1. Random Forest Regression Model

\- Used for traffic volume prediction.

\- Trained using historical traffic data and engineered features.

\- Predicts vehicle counts based on the input traffic features.

\- Model files are stored in serialized format (`.pkl`).



\### 2. YOLO11 Model

\- A pretrained YOLO11 model is used for road damage detection.

\- Processes road images to identify visible damage categories.

\- Model weights are stored in PyTorch format (`.pt`).



\## Model Storage



The trained and pretrained model weight files are maintained separately from this GitHub repository because of their file size.



Place the required model files in the project's `models` directory before running the corresponding model scripts.



\## Note



Model weight files are not included in this repository. The source code and configuration files are provided separately.

