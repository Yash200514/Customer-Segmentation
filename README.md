# Customer Segmentation with K-Means

## Project Description
Unsupervised learning project that groups customers by annual income and spending score, evaluates cluster quality, and saves segment labels.

## Features
- Synthetic customer dataset
- Feature scaling before clustering
- K-Means clustering with configurable cluster count
- Silhouette score evaluation
- PCA-based 2D visualization

## Tech Stack
Python, pandas/NumPy where applicable, scikit-learn, and the libraries listed in `requirements.txt`.

## Project Structure
```text
02_customer_segmentation/
├── data/                 # Included sample data, when applicable
├── models/               # Generated model artifacts (created after training)
├── train.py / main.py    # Training or analysis entry point
├── predict.py            # Prediction script, when applicable
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/02_customer_segmentation.git
cd 02_customer_segmentation
```

### 2. Create and activate a virtual environment
Windows PowerShell:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```
macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Project
Use the command matching the entry point:
```bash
python train.py
```
Then, if the repository contains `predict.py`:
```bash
python predict.py
```
For `main.py` or other analysis scripts:
```bash
python main.py
```

## Dataset
The script generates a reproducible synthetic dataset or uses a built-in scikit-learn dataset. No private or external data is required for the first run.

## Limitations and Responsible Use
- Results depend on the sample data and are not evidence of real-world performance.
- Review data quality, leakage, class balance and metric choice before deployment.
- Do not use demo predictions to make high-impact decisions about people.


## Future Improvements
- Add a Streamlit or Flask interface.
- Add cross-validation and hyperparameter tuning.
- Evaluate on a larger, representative, properly licensed dataset.
- Add automated tests and continuous integration.

## Author
Your Name
