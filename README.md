# TruthLens – AI-Powered Fake News Detection System

TruthLens is a web-based fake news detection application that uses Natural Language Processing (NLP) and Machine Learning to classify submitted news text as **REAL** or **FAKE**.

Users can create an account, sign in, submit a news article for analysis, and provide feedback on the model's prediction. An admin dashboard displays submitted articles and their predictions.

> **Important:** TruthLens provides an automated text classification result, not a guarantee that a news story is true or false. Verify important claims with reliable sources.

## Features

- **News classification:** Submit a news article or text and receive a REAL or FAKE prediction.
- **User authentication:** Register, log in, and log out.
- **Feedback:** Mark a prediction as correct or incorrect.
- **Admin dashboard:** View submitted articles, the model's predictions, and available user feedback.
- **About page:** View information about the project.
- **Pre-trained model files:** The repository includes `model.pkl` and `vectorizer.pkl`.

## Tech Stack

| Area | Technologies |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, CSS, Bootstrap 5 |
| Machine Learning | scikit-learn, Logistic Regression |
| NLP | NLTK, Porter Stemmer, English stopwords |
| Text features | TF-IDF Vectorizer |
| Database | SQLite, Flask-SQLAlchemy |
| Authentication | Flask-Login, Werkzeug password hashing |
| Data handling | Pandas, NumPy |

## Project Structure

```text
truthlens-project/
├── app.py
├── importer.py
├── train_model.py
├── retrain_model.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── instance/
│   └── users.db
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── about.html
│   ├── login.html
│   ├── register.html
│   ├── admin.html
│   └── Untitled-1.ipynb
├── True.csv
├── Fake.csv
├── business_data.csv
├── education_data.csv
├── entertainment_data.csv
├── sports_data.csv
└── technology_data.csv
```

## How It Works

1. A registered user signs in.
2. The user submits news text through the detector page.
3. The application cleans and preprocesses the text:
   - Removes non-alphabetic characters.
   - Converts text to lowercase.
   - Splits text into words.
   - Removes English stopwords.
   - Applies Porter stemming.
4. The saved TF-IDF vectorizer transforms the processed text into numerical features.
5. The saved machine-learning model predicts a label:
   - `REAL` when the model returns `1`.
   - `FAKE` otherwise.
6. The submitted text and prediction are stored in the SQLite database.
7. The user can submit feedback on the prediction.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ankit1471/truthlens-project.git
cd truthlens-project
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
python -m venv venv
venv\Scripts\activate
```

** macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The application uses NLTK English stopwords. `app.py` checks for the stopwords corpus and attempts to download it if it is missing. If the download does not work automatically, run:

```bash
python -m nltk.downloader stopwords
```

### 4. Run the application

Run the following command from the project root directory:

```bash
python app.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000/
```

The application creates its database tables when `app.py` is run directly. Register an account to use the detector.

## Dataset Files

The repository contains the following CSV files:

- `True.csv` and `Fake.csv`
- `business_data.csv`
- `education_data.csv`
- `entertainment_data.csv`
- `sports_data.csv`
- `technology_data.csv`

The importer script (`importer.py`) is configured to read the `content` column from the category datasets and the `text` column from `True.csv` and `Fake.csv`, assigning REAL or FAKE labels as configured in that script.

## Model Training

The repository includes a saved model and vectorizer, which the application loads at startup.

The training-related scripts are:

- `train_model.py` – loads labelled article records from the SQLite database, preprocesses the text, creates TF-IDF features, trains a Logistic Regression classifier, and saves the model and vectorizer.
- `retrain_model.py` – combines the original CSV datasets with available database feedback and trains a Passive Aggressive classifier.

Run training scripts only after reviewing their data paths and requirements. The two scripts use different classifiers; keep the model and vectorizer compatible with the preprocessing and prediction code in `app.py`.

## Routes

| Route | Purpose | Access |
|---|---|---|
| `/` | News detector | Login required |
| `/predict` | Submit news text for prediction | Login required |
| `/feedback` | Submit prediction feedback | Login required |
| `/login` | User login | Public |
| `/register` | User registration | Public |
| `/logout` | Log out | Login required |
| `/about` | About the project | Public |
| `/admin` | View submitted articles and feedback | Admin role required |

## Security and Configuration Notes

Before deploying this project publicly:

- Replace the hard-coded Flask `SECRET_KEY` in `app.py` with a strong secret supplied through an environment variable.
- Do not use Flask's development server or `debug=True` in production.
- Review database access controls and ensure that user-submitted content is handled safely.
- Protect the admin role assignment process. The registration route currently creates regular users; it does not provide an admin-creation workflow.
- Review the bundled database before publishing it, because it may contain existing user or article records.
- Do not commit real credentials, private data, or production database files to a public repository.

## Limitations

- Predictions are based on text patterns learned by the trained model. They do not independently verify claims against trusted news sources.
- Model accuracy and reliability depend on the training data and have not been independently verified in this README.
- The current interface accepts text input; the code shown does not implement URL-based article fetching or image/video verification.
- User feedback is stored, but the application does not automatically retrain the model after every feedback submission.

## Future Improvements

Possible next steps for the project:

- Add source links and references to support manual fact-checking.
- Show model confidence or probability with appropriate calibration and explanation.
- Add stronger input validation, rate limiting, and deployment configuration.
- Add an audited admin-management workflow.
- Add tests for authentication, prediction, feedback, and database operations.
- Evaluate the model on a separate, representative test dataset and document its metrics.

## Author

**Ankit Pal**

- GitHub: [@ankit1471](https://github.com/ankit1471)
- Repository: [truthlens-project](https://github.com/ankit1471/truthlens-project)

---

If you find an issue or have a suggestion, feel free to open an issue in the repository.
