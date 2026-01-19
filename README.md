Liquor Sales Analytics & Profitability Optimization

End-to-end analytics project using Python and Power BI.

 Features
- Profitability analysis
- ABC inventory optimization
- Brand & city performance
- ML-based demand forecasting

 Tech Stack
- Python (Pandas, Scikit-learn)
- Power BI
- CSV-based data pipeline

 How to Run
bash
pip install -r requirements.txt
python main.py


------POWER BI – EXACT STEPS-------


1️⃣ Load Data
Open Power BI
Get Data → Text/CSV
Load:
processed_liquor_sales.csv
brand_profitability_inventory.csv

2️⃣ Create Relationship
Model view
brand_profitability_inventory[brand]
→ processed_liquor_sales[brand]
Many-to-One
Total Revenue = SUM(processed_liquor_sales[revenue])
Total Profit = SUM(processed_liquor_sales[profit])

Profit Margin % =
DIVIDE([Total Profit], [Total Revenue], 0)
