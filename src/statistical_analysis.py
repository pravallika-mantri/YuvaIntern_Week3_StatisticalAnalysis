# ============================================================
# YuvaIntern - Week 3
# Statistical Analysis and Hypothesis Testing in Python
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from statsmodels.stats.weightstats import DescrStatsW

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "cleaned_online_retail.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "visualizations"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("WEEK 3 - STATISTICAL ANALYSIS AND HYPOTHESIS TESTING")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded successfully.")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

print("\nColumns:")
print(df.columns.tolist())

# ============================================================
# 3. BASIC DATA PREPARATION
# ============================================================

# Ensure Revenue exists
if "Revenue" not in df.columns:
    if "Quantity" in df.columns and "UnitPrice" in df.columns:
        df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    else:
        raise ValueError(
            "Revenue column is missing and cannot be calculated."
        )

# Convert InvoiceDate if available
if "InvoiceDate" in df.columns:
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

# Keep valid positive revenue transactions
df = df[
    (df["Revenue"] > 0)
].copy()

# Remove rows without customer information
df_customer = df.dropna(
    subset=["CustomerID"]
).copy()

print("\nAfter preparation:")
print(f"Positive-revenue transactions: {len(df):,}")
print(f"Transactions with CustomerID: {len(df_customer):,}")

# ============================================================
# 4. CUSTOMER-LEVEL AGGREGATION
# ============================================================

customer_summary = (
    df_customer
    .groupby("CustomerID")
    .agg(
        total_revenue=("Revenue", "sum"),
        invoice_count=("InvoiceNo", "nunique"),
        transaction_count=("Revenue", "count"),
        total_quantity=("Quantity", "sum")
    )
    .reset_index()
)

print("\nCustomer-level dataset:")
print(f"Number of customers: {len(customer_summary):,}")

# ============================================================
# 5. CREATE CUSTOMER FREQUENCY GROUPS
# ============================================================

# Median invoice count provides a data-driven split.
frequency_median = customer_summary["invoice_count"].median()

customer_summary["frequency_group"] = np.where(
    customer_summary["invoice_count"] <= frequency_median,
    "Low Frequency",
    "High Frequency"
)

print("\nFrequency threshold:")
print(f"Median invoice count: {frequency_median:.2f}")

print("\nCustomer groups:")
print(
    customer_summary["frequency_group"]
    .value_counts()
)

# ============================================================
# 6. DESCRIPTIVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)

group_stats = (
    customer_summary
    .groupby("frequency_group")["total_revenue"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max"
    )
)

print("\nRevenue statistics by customer frequency:")
print(group_stats)

# ============================================================
# 7. HYPOTHESIS
# ============================================================

print("\n" + "=" * 70)
print("HYPOTHESIS TEST")
print("=" * 70)

print("""
Research Question:
Does customer purchasing frequency significantly affect
average customer revenue?

Null Hypothesis (H0):
There is no statistically significant difference in average
customer revenue between low-frequency and high-frequency
customers.

Alternative Hypothesis (H1):
There is a statistically significant difference in average
customer revenue between low-frequency and high-frequency
customers.

Significance level: alpha = 0.05
Primary statistical test: Welch's independent two-sample t-test
""")

# ============================================================
# 8. PREPARE TWO GROUPS
# ============================================================

low_frequency = customer_summary.loc[
    customer_summary["frequency_group"] == "Low Frequency",
    "total_revenue"
]

high_frequency = customer_summary.loc[
    customer_summary["frequency_group"] == "High Frequency",
    "total_revenue"
]

# ============================================================
# 9. WELCH'S T-TEST
# ============================================================

t_statistic, p_value = stats.ttest_ind(
    low_frequency,
    high_frequency,
    equal_var=False
)

print("\nWelch's Independent Two-Sample t-Test")
print("-" * 50)
print(f"Low-frequency customers:  n = {len(low_frequency):,}")
print(f"High-frequency customers: n = {len(high_frequency):,}")
print(f"t-statistic: {t_statistic:.4f}")
print(f"p-value:     {p_value:.6f}")

alpha = 0.05

if p_value < alpha:
    hypothesis_result = "Reject the null hypothesis (H0)."
else:
    hypothesis_result = "Fail to reject the null hypothesis (H0)."

print(f"\nDecision: {hypothesis_result}")

# ============================================================
# 10. 95% CONFIDENCE INTERVAL FOR MEAN DIFFERENCE
# ============================================================

mean_low = low_frequency.mean()
mean_high = high_frequency.mean()

difference = mean_high - mean_low

# Welch degrees of freedom
n1 = len(high_frequency)
n2 = len(low_frequency)

var1 = high_frequency.var(ddof=1)
var2 = low_frequency.var(ddof=1)

se_difference = np.sqrt(
    (var1 / n1) + (var2 / n2)
)

df_welch = (
    ((var1 / n1) + (var2 / n2)) ** 2
    /
    (
        ((var1 / n1) ** 2 / (n1 - 1))
        +
        ((var2 / n2) ** 2 / (n2 - 1))
    )
)

critical_value = stats.t.ppf(
    0.975,
    df_welch
)

margin_error = critical_value * se_difference

ci_lower = difference - margin_error
ci_upper = difference + margin_error

print("\n95% Confidence Interval")
print("-" * 50)
print(f"Mean difference: £{difference:,.2f}")
print(f"95% CI: (£{ci_lower:,.2f}, £{ci_upper:,.2f})")

# ============================================================
# 11. COHEN'S D EFFECT SIZE
# ============================================================

pooled_std = np.sqrt(
    (
        ((n1 - 1) * var1)
        +
        ((n2 - 1) * var2)
    )
    /
    (n1 + n2 - 2)
)

cohens_d = difference / pooled_std

print("\nEffect Size")
print("-" * 50)
print(f"Cohen's d: {cohens_d:.4f}")

if abs(cohens_d) < 0.2:
    effect_interpretation = "Negligible"
elif abs(cohens_d) < 0.5:
    effect_interpretation = "Small"
elif abs(cohens_d) < 0.8:
    effect_interpretation = "Medium"
else:
    effect_interpretation = "Large"

print(f"Effect interpretation: {effect_interpretation}")

# ============================================================
# 12. THREE-GROUP ANOVA
# ============================================================

print("\n" + "=" * 70)
print("ONE-WAY ANOVA")
print("=" * 70)

# Create three customer frequency groups based on invoice count
# This avoids qcut problems caused by repeated invoice counts.

customer_summary["frequency_3_group"] = pd.cut(
    customer_summary["invoice_count"],
    bins=[
        -np.inf,
        1,
        3,
        np.inf
    ],
    labels=[
        "Low Frequency",
        "Medium Frequency",
        "High Frequency"
    ],
    include_lowest=True
)

anova_groups = [
    group["total_revenue"].values
    for _, group
    in customer_summary.groupby(
        "frequency_3_group",
        observed=True
    )
]

anova_statistic, anova_p_value = stats.f_oneway(
    *anova_groups
)

print("ANOVA groups:")
print(
    customer_summary["frequency_3_group"]
    .value_counts()
    .sort_index()
)

print(f"\nF-statistic: {anova_statistic:.4f}")
print(f"p-value:     {anova_p_value:.6f}")

if anova_p_value < alpha:
    print("Decision: Reject H0.")
else:
    print("Decision: Fail to reject H0.")

# ============================================================
# 13. CHI-SQUARE TEST
# ============================================================

print("\n" + "=" * 70)
print("CHI-SQUARE TEST OF INDEPENDENCE")
print("=" * 70)

# Divide customers into revenue categories using tertiles
revenue_q1 = customer_summary["total_revenue"].quantile(1 / 3)
revenue_q2 = customer_summary["total_revenue"].quantile(2 / 3)

customer_summary["revenue_segment"] = pd.cut(
    customer_summary["total_revenue"],
    bins=[
        -np.inf,
        revenue_q1,
        revenue_q2,
        np.inf
    ],
    labels=[
        "Low Revenue",
        "Medium Revenue",
        "High Revenue"
    ]
)

contingency_table = pd.crosstab(
    customer_summary["frequency_3_group"],
    customer_summary["revenue_segment"]
)

print("\nContingency Table:")
print(contingency_table)

chi2_statistic, chi2_p_value, chi2_dof, expected = (
    stats.chi2_contingency(contingency_table)
)

print(f"\nChi-square statistic: {chi2_statistic:.4f}")
print(f"Degrees of freedom:   {chi2_dof}")
print(f"p-value:              {chi2_p_value:.6f}")

if chi2_p_value < alpha:
    print("Decision: Reject H0.")
else:
    print("Decision: Fail to reject H0.")

# ============================================================
# 14. VISUALIZATION 1
# ============================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=customer_summary,
    x="frequency_group",
    y="total_revenue"
)

plt.title(
    "Customer Revenue by Purchasing Frequency",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Customer Frequency Group")
plt.ylabel("Total Customer Revenue (£)")
plt.ylim(
    0,
    customer_summary["total_revenue"].quantile(0.95)
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_revenue_by_frequency_boxplot.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 15. VISUALIZATION 2
# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=customer_summary,
    x="total_revenue",
    hue="frequency_group",
    kde=True,
    bins=40
)

plt.title(
    "Distribution of Customer Revenue by Frequency Group",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Total Customer Revenue (£)")
plt.ylabel("Number of Customers")

plt.xlim(
    0,
    customer_summary["total_revenue"].quantile(0.95)
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "02_revenue_distribution.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 16. VISUALIZATION 3
# ============================================================

anova_means = (
    customer_summary
    .groupby(
        "frequency_3_group",
        observed=True
    )["total_revenue"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=anova_means,
    x="frequency_3_group",
    y="total_revenue"
)

plt.title(
    "Average Revenue Across Customer Frequency Groups",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Purchasing Frequency Group")
plt.ylabel("Average Customer Revenue (£)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "03_average_revenue_frequency_groups.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 17. VISUALIZATION 4
# ============================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=customer_summary,
    x="invoice_count",
    y="total_revenue",
    alpha=0.5
)

plt.title(
    "Relationship Between Purchase Frequency and Customer Revenue",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Number of Unique Invoices")
plt.ylabel("Total Customer Revenue (£)")

plt.xlim(
    0,
    customer_summary["invoice_count"].quantile(0.99)
)

plt.ylim(
    0,
    customer_summary["total_revenue"].quantile(0.99)
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "04_frequency_vs_revenue_scatter.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 18. VISUALIZATION 5
# ============================================================

plt.figure(figsize=(10, 6))

sns.heatmap(
    contingency_table,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    "Customer Frequency vs Revenue Segment",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Revenue Segment")
plt.ylabel("Purchasing Frequency Group")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_frequency_revenue_chi_square_heatmap.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 19. SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL STATISTICAL SUMMARY")
print("=" * 70)

print(f"""
Primary hypothesis test:
Welch's independent two-sample t-test

Low-frequency mean revenue:
£{mean_low:,.2f}

High-frequency mean revenue:
£{mean_high:,.2f}

Mean difference:
£{difference:,.2f}

t-statistic:
{t_statistic:.4f}

p-value:
{p_value:.6f}

95% confidence interval:
£{ci_lower:,.2f} to £{ci_upper:,.2f}

Cohen's d:
{cohens_d:.4f}

Effect size:
{effect_interpretation}

ANOVA:
F = {anova_statistic:.4f}
p = {anova_p_value:.6f}

Chi-square:
χ² = {chi2_statistic:.4f}
df = {chi2_dof}
p = {chi2_p_value:.6f}

Primary conclusion:
{hypothesis_result}
""")

print("=" * 70)
print("VISUALIZATIONS SAVED")
print("=" * 70)