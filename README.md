# Loan Approval Prediction — Vercel Deployment Guide

## Important Fix Needed in Your Model Notebook First!
In your training notebook, you pickled the **preprocessor** (`svmprepropick.pkl`), which is **not fitted yet** and does **not** contain the trained SVM model (`svclassifier`).

Run these lines at the end of your training Colab notebook to save **both** the fitted preprocessor and the trained model:

```python
import pickle

# 1. Save the FITTED preprocessor
with open("svmprepropick.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

# 2. Save the TRAINED SVM classifier
with open("svc_model.pkl", "wb") as f:
    pickle.dump(svclassifier, f)
```

Download both `svmprepropick.pkl` and `svc_model.pkl` and place them in the **root folder** of this project (next to `vercel.json` and `requirements.txt`).

---

## Project Folder Structure

```text
loan_approval_vercel/
├── api/
│   └── index.py          # Python Flask backend API
├── public/
│   └── index.html        # Web form UI
├── requirements.txt      # Python libraries
├── vercel.json           # Vercel routing config
├── svmprepropick.pkl     # (Add your fitted preprocessor here)
└── svc_model.pkl         # (Add your trained SVM model here)
```

---

## Step-by-Step Deployment on Vercel (Beginner Friendly)

1. **Create a GitHub Repository:**
   - Go to [github.com](https://github.com) and create a new repository (e.g., `loan-approval-app`).
   - Upload all files from this folder **plus** your `svmprepropick.pkl` and `svc_model.pkl` files.

2. **Deploy on Vercel:**
   - Go to [vercel.com](https://vercel.com) and sign in with GitHub.
   - Click **Add New... -> Project**.
   - Select your `loan-approval-app` repository and click **Import**.
   - Leave all build settings as default and click **Deploy**.

3. **Test Your App:**
   - Once deployment finishes, click the generated `.vercel.app` URL to open the form and test predictions!
