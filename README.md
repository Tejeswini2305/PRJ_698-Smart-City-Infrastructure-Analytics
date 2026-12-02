\# Integrated Smart City Infrastructure Monitoring and Urban Analytics Platform



A B.Tech project that combines \*\*Machine Learning, Computer Vision, and Data Analytics\*\* to support traffic analysis and road condition monitoring through an integrated Streamlit dashboard.



\## Project Overview



The project focuses on two important aspects of urban infrastructure:



\- \*\*Traffic Analytics and Prediction:\*\* Analyses historical traffic data to identify traffic patterns and uses a Random Forest regression model to predict vehicle counts.

\- \*\*Road Damage Detection:\*\* Uses a pretrained YOLO11 model to identify road damage categories from road images.



The results are presented through an interactive Streamlit dashboard.



\## Key Features



\### 1. Traffic Analytics

\- Analyses traffic patterns across four junctions.

\- Examines hourly and weekday/weekend traffic trends.

\- Provides visualisations of historical traffic data.



\### 2. Traffic Prediction

\- Uses a Random Forest regression model.

\- Uses historical traffic features for vehicle-count prediction.

\- Evaluates predictions using MAE, RMSE, and R².



\### 3. Road Damage Detection

\- Uses a pretrained YOLO11 model.

\- Detects road damage from images.

\- Supports damage categories such as longitudinal cracks, transverse cracks, alligator cracks, and potholes.

\- Provides prediction results for further inspection.



\### 4. Integrated Dashboard

\- Displays traffic analytics and prediction results.

\- Presents road damage analysis.

\- Provides an integrated view of the project's outputs.



\## Technology Stack



| Area | Technologies |

|---|---|

| Programming Language | Python |

| Dashboard | Streamlit |

| Data Analysis | Pandas, NumPy, Polars |

| Data Visualisation | Matplotlib |

| Machine Learning | Scikit-learn, Random Forest |

| Computer Vision | YOLO11, OpenCV |

| Model Utilities | Joblib |

| Development Tools | VS Code, Git, GitHub |



\## Project Structure



```text

PRJ\_698-Smart-City-Infrastructure-Analytics/

│

├── src/

│   ├── analysis/

│   ├── dashboard/

│   ├── integration/

│   ├── model/

│   └── preprocessing/

│

├── data/

│   └── README.md

│

├── models/

│   └── README.md

│

├── outputs/

│   └── README.md

│

├── docs/

├── notebooks/

│

├── data.yaml

├── data\_small.yaml

├── requirements.txt

├── .gitignore

└── README.md

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/Tejeswini2305/PRJ\_698-Smart-City-Infrastructure-Analytics.git

cd PRJ\_698-Smart-City-Infrastructure-Analytics

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



Activate it on Windows:



```bash

venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure the datasets



The datasets and generated files are maintained separately from the GitHub repository.



Refer to the `data/README.md` file for the expected data organisation.



By default, the dashboard looks for a folder named `PRJ\_698\_DATA` alongside the cloned repository. Alternatively, set the `PRJ\_698\_DATA` environment variable to the dataset folder's location.



\### 5. Run the dashboard



```bash

streamlit run src/dashboard/app.py

```



\## Models and Datasets



Large datasets and trained model files are not included in this repository.



\- Traffic data is used for traffic analysis and prediction.

\- RDD2022 road images are used for road damage detection.

\- The traffic prediction model and YOLO11 weights must be obtained or generated separately.



Refer to the `data/README.md` and `models/README.md` files for further details.



\## Limitations



\- Model execution and inference performance depend on the available hardware.

\- Road damage detections are preliminary and should be visually verified.

\- Traffic analysis is based on the available historical dataset.

\- Geographic integration between individual road damage detections and traffic junctions is not currently implemented.



\## Future Enhancements



\- Improve model evaluation using broader datasets.

\- Enhance road damage detection accuracy.

\- Extend geographic integration of traffic and road condition information.

\- Explore additional predictive analytics for urban infrastructure monitoring.



\## Project Information



\*\*Project:\*\* PRJ\_698 – Integrated Smart City Infrastructure Monitoring and Urban Analytics Platform



\*\*Domain:\*\* Artificial Intelligence, Machine Learning, Computer Vision, and Data Analytics



\*\*Academic Programme:\*\* B.Tech – Information Science and Engineering



\*\*Institution:\*\* Presidency University, Bengaluru



\---



\*Developed as an academic project focused on applying AI and data analytics to urban infrastructure monitoring.\*

