# Laptop-price-prediction

This is a machine learning project that predicts laptop prices based on specifications.  
The project covers data preprocessing, feature engineering, model training, and deployment using a Streamlit app.

---

##  Project Overview
The price of a laptop depends on multiple features such as brand, RAM, storage, display resolution, CPU, and GPU.  
This project uses **machine learning** to predict laptop prices with accuracy and provide a deployable application for users.

**Goal:**  
- Analyze laptop specifications and their effect on price.  
- Train predictive models.  
- Deploy an interactive app to estimate price ranges.  

---

## Dataset
- **File:** `laptop_data.csv`  
- **Shape:** ~1,300 rows × 12 columns  
- **Features:** Brand, Type, RAM, Weight, Touchscreen, IPS, Screen Size, Resolution, CPU, HDD, SSD, GPU, OS.  
- **Target:** Price in Indian rupees (INR). The listings come from the Indian market, The app converts them to Canadian dollars for display (rate set in `app.py`).  

---

## Exploratory Data Analysis (EDA)
Some highlights from the analysis:
- Higher **RAM** and **SSD** significantly increase price.  
- Premium brands (Apple, MSI, Razer) are priced higher.  
- **IPS panels** and higher **PPI** values are associated with higher prices.

- <img width="1771" height="1101" alt="ram_median_price" src="https://github.com/user-attachments/assets/6879a027-6b27-4827-9d16-41f79a636add" />
<img width="1707" height="1101" alt="price_hist" src="https://github.com/user-attachments/assets/8c6eb231-4f74-4fc9-8431-7fa56594b306" />
<img width="1771" height="1101" alt="ppi_vs_price" src="https://github.com/user-attachments/assets/c91a3e5f-2c98-4480-8c8d-09a905d2e593" />
<img width="1771" height="1157" alt="brand_median_price" src="https://github.com/user-attachments/assets/c90ec5bb-1966-477b-ab7e-5a4cd390be41" />


**Example Plots:**  
- Price distribution histogram.  
- Brand vs. Average Price bar chart.  
- Correlation heatmap.  

---

##  Feature Engineering
- Extracted **CPU brand** and **GPU brand**.  
- Derived **PPI (pixels per inch)** from resolution and screen size.  
- One-Hot Encoding for categorical features.  
- Numerical scaling for continuous variables.  

---

##  Model Training
Models tested:
- Linear Regression  
- Decision Trees  
- Random Forest  
- Gradient Boosting  

**Best Model:**  
- **Random Forest** pipeline (one hot encoding + Random Forest, trained on log price) performed best.  
- Test set (196 laptops): R² 0.886 on log price, MAE 0.159 on log price, average miss of about ₹9,000 (roughly CA$140).  
- `python train.py` reproduces these numbers and writes them to `metrics.json`.  

---

##  Streamlit App
Interactive app allows users to input specs and predict laptop prices.  

**Features:**
- User selects Brand, Type, RAM, CPU, GPU, Storage, etc.  
- Shows a point estimate plus a likely range. The range is the band that held 80 of every 100 laptops in the test set, so it widens with the price instead of being a fixed amount.

Results

Strong relationship between specs and price.

Example: A laptop with 16GB RAM, SSD storage, and IPS panel will predict much higher price compared to base models.

## Run it

```bash
pip install -r requirements.txt
python train.py        # optional: rebuilds pipe.pkl, trained_data.csv, metrics.json
streamlit run app.py
pytest                 # feature engineering and model checks
```

If `pipe.pkl` is missing or was saved with a different scikit-learn version, the app retrains it on startup.

## Project files

| File | What it does |
|---|---|
| `Laptop Price Predictor.ipynb` | EDA, feature engineering and model comparison |
| `train.py` | The notebook's final pipeline as a script; saves the model and metrics |
| `app.py` | Streamlit app |
| `test_model.py` | Tests for parsing, features and the trained model |
| `pipe.pkl`, `trained_data.csv`, `metrics.json` | Outputs of `train.py` used by the app |

## Future Work

- Update the dataset with recent laptop models and Canadian prices.
- Add a feature importance chart.
