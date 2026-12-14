# Demand Forecasting & Reorder Planning for a Quick-Commerce Brand (Python)

Forecasts daily units for 10 snack, breakfast and beverage products sold on **Blinkit, Zepto and Swiggy Instamart**, tests three forecasting models on the last 8 weeks, and turns the best forecast into a **reorder plan** that shows which products will run out and how much to order.

> **Demo project:** all data here is made-up sample data that I generated with `generate_data.py` to show my approach. No real brand or client is represented.

📓 **Full analysis:** [forecasting.ipynb](forecasting.ipynb)

---

## Business questions

| # | Question | Answer from the data |
|---|----------|----------------------|
| 1 | How accurate can a forecast be 8 weeks ahead? | The best model has a **15.9% WAPE** on the test period (6 Oct – 30 Nov 2026, including Diwali), against **29.4%** for a simple "repeat last week" baseline, with almost no bias (+0.9%) |
| 2 | Which model works best, and why? | **Regression with business drivers** beats Holt-Winters (22.5%) because it knows about promotions, festivals and salary days in advance |
| 3 | What drives demand? | Promotions **+40%**, weekends **+25%** vs weekdays, Diwali week **+25%** for snacks, salary days (1st–5th) **+7%**. Beverages peak in April–June, while breakfast and spreads peak in winter |
| 4 | Which products are hardest to forecast? | Low-volume products: organic honey (24.7%), granola (22.7%) and makhana (19.9%). They need more safety stock |
| 5 | What will December look like? | **77,800 units and ₹1.86 Cr** for 1–28 Dec 2026. Protein bar is the biggest product at ₹46.8 L |
| 6 | Which products will run out? | **4 products need an order today:** makhana and protein bar run out on 5 Dec, trail mix on 6 Dec and honey on 9 Dec, before a new order can arrive. The other 6 are fine, with order-by dates between 6 and 20 Dec |

![Daily demand](images/01_daily_demand.png)

## Approach

1. **Explore demand.** Trend (+40% year on year), weekday pattern, seasonality by category, festivals and promotion uplift. Each day is compared with its own 28-day average, so growth doesn't distort the drivers.
2. **Backtest three models** on the last 8 weeks, each trained only on earlier data and forecasting all 56 days in one go:
   - *Seasonal naive* (baseline): repeat the last 7 days
   - *Holt-Winters*: damped trend and a weekly pattern (statsmodels)
   - *Regression with drivers*: trend, weekday, yearly seasonality, festival windows, salary days, promotion and discount depth (scikit-learn Ridge on log units)
3. **Measure accuracy** with WAPE and bias, overall, by product and by day type (normal, promotion, festival).
4. **Forecast December 2026** with the best model retrained on all data and the planned promotions.
5. **Plan reorders.** Safety stock = 1.65 × daily forecast error × √lead time (about 95% service level). Reorder point = lead-time demand + safety stock. Order quantity covers lead time + 14 days, rounded up to full cases.

![Demand drivers](images/02_demand_drivers.png)

## Results

**Backtest: actual vs forecast, total units**

![Backtest](images/03_backtest.png)

| Model | WAPE | Bias |
|-------|-----:|-----:|
| Regression with drivers | **15.9%** | +0.9% |
| Holt-Winters | 22.5% | −2.5% |
| Seasonal naive | 29.4% | +0.3% |

Holt-Winters gets the weekly rhythm right but misses every promotion and the Diwali spike. The driver model follows both.

![Accuracy by product](images/04_accuracy_by_product.png)

**Reorder plan on 30 Nov 2026** (full table in [`reorder_plan_dec2026.csv`](reorder_plan_dec2026.csv))

| Product | Days of cover | Lead time | Runs out | Action | Order qty |
|---------|------:|------:|------|--------|------:|
| Roasted makhana 100 g | 4.6 | 7 | 5 Dec | 🔴 Order today, will run out before delivery | 5,340 |
| Protein bar (pack of 6) | 4.6 | 7 | 5 Dec | 🔴 Order today, will run out before delivery | 8,232 |
| Trail mix 200 g | 5.9 | 7 | 6 Dec | 🔴 Order today, will run out before delivery | 5,160 |
| Organic honey 500 g | 8.7 | 14 | 9 Dec | 🔴 Order today, will run out before delivery | 3,084 |
| Coconut water 1 L | 14.1 | 4 | 15 Dec | 🟢 Order by 10 Dec | – |
| Peanut butter 500 g | 16.2 | 10 | 19 Dec | 🟢 Order by 6 Dec | – |

![Stock cover](images/05_stock_cover.png)

## Dataset (`data/`)

| File | Rows | Description |
|------|-----:|-------------|
| `daily_sales.csv` | 7,300 | Units, selling price and promo flag per product per day (1 Dec 2024 – 30 Nov 2026) |
| `products.csv` | 10 | Product name, category and MRP |
| `festival_calendar.csv` | 61 | Festival windows (Holi, Raksha Bandhan, Diwali, New Year) |
| `promo_plan_dec2026.csv` | 27 | Planned promotion days and prices for December |
| `inventory_30nov2026.csv` | 10 | Stock on hand, supplier lead time and case size |

## Tools

`Python` `pandas` `NumPy` `scikit-learn` `statsmodels` `Matplotlib` `Jupyter`

## Run it yourself

```bash
pip install -r requirements.txt
python generate_data.py          # optional: rebuilds the data in data/
jupyter notebook forecasting.ipynb
```

## What I would add with real data

- Weekly refresh, with forecast accuracy tracked over time
- Separate forecasts per platform (Blinkit, Zepto, Instamart) and per city
- Real stock-out days flagged, so lost sales aren't read as low demand

---

**Aniket Patil** · Senior Data Analyst · [Portfolio](https://aniketvpatil1144.github.io) · [LinkedIn](https://www.linkedin.com/in/aniket-v-patil)
