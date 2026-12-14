# Association rule mining on the Online Retail dataset.


from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

BASE_DIR = Path(__file__).resolve().parent
INNER_DIR = BASE_DIR / "Association_Rules"
DATA_FILE = INNER_DIR / "Dataset" / "Online Retail.xlsx"
RESULTS_DIR = INNER_DIR / "Results"
DATA_OUT = RESULTS_DIR / "Data"
PLOTS_OUT = RESULTS_DIR / "Visualizations"

MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.5
RANDOM_STATE = 42

# StockCodes identified as non-merchandise entries.
NON_PRODUCT_CODES = [
    "23203", "23209", "23202", "23200",
    "POST", "DOT", "C2", "23444",
    "M", "m", "D",
    "BANK CHARGES", "AMAZONFEE",
    "B", "23595",
    "gift_0001_20", "gift_0001_10", "gift_0001_30",
    "gift_0001_50", "gift_0001_40", "gift_0001_40",
    "22016",
]


def save_plot(filename: str) -> None:
    """Tighten the current figure, save it to the plots folder and close it."""
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / filename, bbox_inches="tight")
    plt.close()


def load_dataset() -> pd.DataFrame:
    print("Dataset:", DATA_FILE)
    df = pd.read_excel(DATA_FILE)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)
    print("\nColumn names:")
    print(df.columns.tolist())
    return df


def explore_dataset(df: pd.DataFrame) -> None:
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nLast 5 rows:")
    print(df.tail())

    print("\nDataset Information:")
    df.info()

    print("\nNumerical Summary:")
    print(df.describe())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    cancelled = df["InvoiceNo"].astype(str).str.startswith("C")
    print("\nCancelled invoice rows:", cancelled.sum())
    print("Negative quantity rows:", (df["Quantity"] < 0).sum())
    print("Zero quantity rows:", (df["Quantity"] == 0).sum())
    print("Negative UnitPrice rows:", (df["UnitPrice"] < 0).sum())
    print("Zero UnitPrice rows:", (df["UnitPrice"] == 0).sum())

    print("\nNegative quantity examples:")
    print(df[df["Quantity"] < 0].head(10))
    print("\nNegative price examples:")
    print(df[df["UnitPrice"] < 0].head(10))
    print("\nCancelled invoice examples:")
    print(df[cancelled].head(10))

    print("\nZero-price records:")
    print(df[df["UnitPrice"] == 0].head(15))
    print("\nDuplicate record examples:")
    print(df[df.duplicated(keep=False)].head(10))

    print("\nUnique StockCode count:", df["StockCode"].nunique())
    print("\nRecords with missing descriptions:")
    print(df[df["Description"].isna()].head(10))

    product_summary = (
        df.groupby("StockCode")
        .agg(
            Description=("Description", "first"),
            Occurrences=("StockCode", "size"),
        )
        .sort_values("Occurrences", ascending=False)
    )

    print("\nMost frequent stock codes:")
    print(product_summary.head(30))

    print("\nStockCodes with non-standard descriptions:")
    print(
        product_summary[
            product_summary["Description"].str.contains(
                "POST|DOTCOM|DISCOUNT|ADJUST|BANK|CHARGE|CARRIAGE|MANUAL",
                case=False,
                na=False,
            )
        ].head(40)
    )

    print("\nNon-product StockCodes to exclude:", len(NON_PRODUCT_CODES))

    non_product_mask = df["StockCode"].astype(str).isin(NON_PRODUCT_CODES)
    print("Rows matching non-product codes:", non_product_mask.sum())
    print("Remaining rows if excluded:", len(df) - non_product_mask.sum())
    print("\nExcluded entries breakdown:")
    print(
        df[non_product_mask]["StockCode"]
        .value_counts()
        .to_frame("Rows to exclude")
    )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 40)
    print("DATA PREPROCESSING")
    print("=" * 40)

    df_clean = df.copy()

    duplicates_before = df_clean.duplicated().sum()
    df_clean = df_clean.drop_duplicates()
    print("Duplicates removed:", duplicates_before)
    print("Rows remaining:", len(df_clean))

    cancelled_mask = df_clean["InvoiceNo"].astype(str).str.startswith("C")
    cancelled_removed = cancelled_mask.sum()
    df_clean = df_clean[~cancelled_mask]
    print("Cancelled invoice rows removed:", cancelled_removed)
    print("Rows remaining:", len(df_clean))

    invalid_quantity_count = (df_clean["Quantity"] <= 0).sum()
    df_clean = df_clean[df_clean["Quantity"] > 0]
    print("Invalid quantity rows removed:", invalid_quantity_count)
    print("Rows remaining:", len(df_clean))

    invalid_price_count = (df_clean["UnitPrice"] < 0).sum()
    df_clean = df_clean[df_clean["UnitPrice"] >= 0]
    print("Invalid price rows removed:", invalid_price_count)
    print("Rows remaining:", len(df_clean))

    non_product_mask = df_clean["StockCode"].astype(str).isin(NON_PRODUCT_CODES)
    non_product_removed = non_product_mask.sum()
    df_clean = df_clean[~non_product_mask]
    print("Non-product rows removed:", non_product_removed)
    print("Rows remaining:", len(df_clean))

    missing_desc_count = df_clean["Description"].isna().sum()
    print("\nMissing descriptions remaining:", missing_desc_count)
    print("\nExamples of missing descriptions:")
    print(df_clean[df_clean["Description"].isna()].head(10))

    df_clean["Description"] = df_clean["Description"].fillna(
        "Unknown Product (" + df_clean["StockCode"].astype(str) + ")"
    )
    print("\nMissing descriptions filled:", missing_desc_count)
    print("Missing descriptions remaining:", df_clean["Description"].isna().sum())

    print("\n" + "=" * 40)
    print("FINAL CLEANING VALIDATION")
    print("=" * 40)
    print("Dataset shape:", df_clean.shape)
    print("Remaining duplicates:", df_clean.duplicated().sum())
    print("Missing values per column:")
    print(df_clean.isnull().sum())
    print(
        "\nCancelled invoices remaining:",
        df_clean["InvoiceNo"].astype(str).str.startswith("C").sum(),
    )
    print("Non-positive quantities remaining:", (df_clean["Quantity"] <= 0).sum())
    print("Negative prices remaining:", (df_clean["UnitPrice"] < 0).sum())
    print(
        "Non-product entries remaining:",
        df_clean["StockCode"].astype(str).isin(NON_PRODUCT_CODES).sum(),
    )

    return df_clean


def analyse_transactions(
    basket_data: pd.DataFrame,
    transaction_sizes: pd.Series,
) -> pd.Series:
    print("=" * 40)
    print("TRANSACTION ANALYSIS")
    print("=" * 40)

    print("Basket data shape:", basket_data.shape)
    print(basket_data.head(10))

    print("\nTotal transactions:", transaction_sizes.shape[0])
    print("\nTransaction size statistics:")
    print(transaction_sizes.describe())

    print("\nLargest transactions (number of unique items):")
    print(transaction_sizes.sort_values(ascending=False).head(10))

    plt.figure(figsize=(10, 6))
    sns.histplot(transaction_sizes, bins=50, color="steelblue")
    plt.title("Distribution of Transaction Sizes")
    plt.xlabel("Number of Unique Products per Invoice")
    plt.ylabel("Number of Transactions")
    save_plot("Distribution of Transaction Sizes(V1).png")

    plt.figure(figsize=(10, 6))
    sns.histplot(transaction_sizes, bins=50, color="steelblue")
    plt.xlim(0, 100)
    plt.title("Distribution of Transaction Sizes (Zoomed)")
    plt.xlabel("Number of Unique Products per Invoice")
    plt.ylabel("Number of Transactions")
    save_plot("Distribution of Transaction Sizes(V2).png")

    # Outlier analysis using the IQR method.
    q1 = transaction_sizes.quantile(0.25)
    q3 = transaction_sizes.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = transaction_sizes[
        (transaction_sizes < lower_bound) | (transaction_sizes > upper_bound)
    ]

    print("\nQ1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Number of potential outliers:", len(outliers))
    print(
        "Percentage of transactions:",
        round(len(outliers) / len(transaction_sizes) * 100, 2),
        "%",
    )

    print("\n10 Largest Transactions:")
    print(transaction_sizes.sort_values(ascending=False).head(10))

    outliers.to_csv(
        DATA_OUT / "transaction_size_outliers.csv",
        header=["Unique_Product_Count"],
    )
    print("\nOutlier analysis saved successfully!")

    return outliers


def build_basket_matrix(basket_data: pd.DataFrame) -> pd.DataFrame:
    print("=" * 40)
    print("BASKET MATRIX CONSTRUCTION")
    print("=" * 40)

    basket_matrix = (
        basket_data.groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
    )
    basket_matrix = (basket_matrix > 0).astype(bool)

    print("Basket matrix shape:", basket_matrix.shape)
    print("\nSample basket matrix:")
    print(basket_matrix.iloc[:5, :10])

    first_invoice = basket_matrix.iloc[0]
    purchased_items = first_invoice[first_invoice]
    print("\nInvoice:", basket_matrix.index[0])
    print("Number of products purchased:", len(purchased_items))
    print("\nProducts purchased:")
    print(purchased_items)

    print("\nNumber of transactions:", basket_matrix.shape[0])
    print("Number of unique products:", basket_matrix.shape[1])
    print("Total purchase entries (1s):", basket_matrix.sum().sum())
    print("Total absence entries (0s):", (~basket_matrix).sum().sum())
    print("Average products per basket:", basket_matrix.sum(axis=1).mean())
    print("Minimum products per basket:", basket_matrix.sum(axis=1).min())
    print("Maximum products per basket:", basket_matrix.sum(axis=1).max())

    return basket_matrix


def mine_rules(basket_matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 40)
    print("FREQUENT ITEMSET MINING")
    print("=" * 40)
    print("Minimum support:", MIN_SUPPORT)
    print(
        "Minimum occurrence count:",
        int(np.ceil(MIN_SUPPORT * len(basket_matrix))),
    )

    frequent_itemsets = apriori(
        basket_matrix,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        low_memory=True,
    )

    print("Frequent itemsets found:", len(frequent_itemsets))
    print(frequent_itemsets.head(10))
    print("\nTotal frequent itemsets:", len(frequent_itemsets))
    print("Minimum support found:", frequent_itemsets["support"].min())
    print(
        "All itemsets meet minimum support:",
        (frequent_itemsets["support"] >= MIN_SUPPORT).all(),
    )

    print("\n" + "=" * 40)
    print("ASSOCIATION RULE GENERATION")
    print("=" * 40)
    print("Minimum confidence:", MIN_CONFIDENCE)

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )

    print("Association rules found:", len(rules))
    print(rules.head(10))
    print("\nRule metric summary:")
    print(rules[["support", "confidence", "lift"]].describe())

    return frequent_itemsets, rules


def plot_rules(rules: pd.DataFrame) -> None:
    rules_sorted = rules.sort_values(by="lift", ascending=False)

    print("\nTop 10 association rules by lift:")
    print(
        rules_sorted[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ].head(10)
    )

    top_10_rules = rules_sorted.head(10).copy()
    top_10_rules["rule"] = (
        top_10_rules["antecedents"].apply(lambda x: ", ".join(x))
        + " → "
        + top_10_rules["consequents"].apply(lambda x: ", ".join(x))
    )

    plt.figure(figsize=(12, 7))
    sns.barplot(data=top_10_rules, x="lift", y="rule")
    plt.title("Top 10 Association Rules by Lift")
    plt.xlabel("Lift")
    plt.ylabel("Association Rule")
    save_plot("Top 10 Association Rules by Lift.png")

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=rules,
        x="support",
        y="confidence",
        hue="lift",
        palette="viridis",
        size="lift",
        sizes=(30, 150),
    )
    plt.title("Association Rules: Support vs Confidence")
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    save_plot("Association Rules_Support vs Confidence.png")

    rules_by_confidence = rules.sort_values(by="confidence", ascending=False)

    print("\nTop 10 association rules by confidence:")
    print(
        rules_by_confidence[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ].head(10)
    )

    top_10_confidence = rules_by_confidence.head(10).copy()
    top_10_confidence["rule"] = (
        top_10_confidence["antecedents"].apply(lambda x: ", ".join(x))
        + " → "
        + top_10_confidence["consequents"].apply(lambda x: ", ".join(x))
    )

    plt.figure(figsize=(14, 8))
    sns.barplot(data=top_10_confidence, x="confidence", y="rule")
    plt.xlim(0.85, 1.0)
    plt.title("Top 10 Association Rules by Confidence")
    plt.xlabel("Confidence")
    plt.ylabel("Association Rule")
    save_plot("Top 10 Association Rules by Confidence.png")


def plot_top_products(basket_matrix: pd.DataFrame) -> pd.Series:
    product_frequency = basket_matrix.sum().sort_values(ascending=False)
    top_10_products = product_frequency.head(10)

    print("\nTop 10 Most Frequently Purchased Products:")
    print(top_10_products)

    plt.figure(figsize=(12, 7))
    sns.barplot(x=top_10_products.values, y=top_10_products.index)
    plt.title("Top 10 Most Frequently Purchased Products")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Product")
    save_plot("Top 10 Most Frequently Purchased Products.png")

    return top_10_products


def validate_on_test(
    basket_matrix: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 40)
    print("TRAINING AND TESTING")
    print("=" * 40)

    train_data = basket_matrix.sample(frac=0.8, random_state=RANDOM_STATE)
    test_data = basket_matrix.drop(train_data.index)

    print("Training transactions:", len(train_data))
    print("Testing transactions:", len(test_data))
    print("Total transactions:", len(train_data) + len(test_data))

    train_frequent_itemsets = apriori(
        train_data,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        low_memory=True,
    )

    train_rules = association_rules(
        train_frequent_itemsets,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )

    print("\nTraining frequent itemsets:", len(train_frequent_itemsets))
    print("Training association rules:", len(train_rules))

    test_supports = []
    for _, rule in train_rules.iterrows():
        antecedent = list(rule["antecedents"])
        consequent = list(rule["consequents"])
        matching = test_data[antecedent].all(axis=1) & test_data[consequent].all(
            axis=1
        )
        test_supports.append(matching.mean())

    train_rules["test_support"] = test_supports

    print("\nRules evaluated:", len(train_rules))
    print(
        "Rules appearing in test data:",
        (train_rules["test_support"] > 0).sum(),
    )
    print("Average test support:", train_rules["test_support"].mean())

    test_confidences = []
    test_lifts = []
    for _, rule in train_rules.iterrows():
        antecedent = list(rule["antecedents"])
        consequent = list(rule["consequents"])

        antecedent_support = test_data[antecedent].all(axis=1).mean()
        consequent_support = test_data[consequent].all(axis=1).mean()

        test_confidence = (
            rule["test_support"] / antecedent_support
            if antecedent_support > 0
            else 0
        )
        test_lift = (
            test_confidence / consequent_support if consequent_support > 0 else 0
        )

        test_confidences.append(test_confidence)
        test_lifts.append(test_lift)

    train_rules["test_confidence"] = test_confidences
    train_rules["test_lift"] = test_lifts

    print("Average test confidence:", train_rules["test_confidence"].mean())
    print("Average test lift:", train_rules["test_lift"].mean())

    train_rules.to_csv(DATA_OUT / "train_rules_test_validation.csv", index=False)
    print("\nValidation results saved successfully!")

    print("\nTRAINING vs TEST PERFORMANCE")
    print("--------------------------------")
    print("Training Average Support:", train_rules["support"].mean())
    print("Test Average Support:", train_rules["test_support"].mean())
    print("Training Average Confidence:", train_rules["confidence"].mean())
    print("Test Average Confidence:", train_rules["test_confidence"].mean())
    print("Training Average Lift:", train_rules["lift"].mean())
    print("Test Average Lift:", train_rules["test_lift"].mean())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [
        ("support", "test_support", "Support"),
        ("confidence", "test_confidence", "Confidence"),
        ("lift", "test_lift", "Lift"),
    ]

    for ax, (train_col, test_col, title) in zip(axes, metrics):
        values = pd.DataFrame(
            {
                "Dataset": ["Training", "Testing"],
                "Average Value": [
                    train_rules[train_col].mean(),
                    train_rules[test_col].mean(),
                ],
            }
        )
        sns.barplot(data=values, x="Dataset", y="Average Value", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Average Value")

    plt.suptitle("Training vs Testing Performance")
    save_plot("Training vs Testing Performance.png")

    top_10_test_rules = train_rules.sort_values(
        by="test_lift", ascending=False
    ).head(10)

    print("\nTop 10 rules by test lift:")
    print(
        top_10_test_rules[
            [
                "antecedents",
                "consequents",
                "test_support",
                "test_confidence",
                "test_lift",
            ]
        ]
    )
    top_10_test_rules.to_csv(DATA_OUT / "top_10_test_rules.csv", index=False)
    print("\nTop 10 test rules saved successfully!")

    top_10_test_plot = top_10_test_rules.copy()
    top_10_test_plot["rule"] = (
        top_10_test_plot["antecedents"].apply(lambda x: ", ".join(x))
        + " → "
        + top_10_test_plot["consequents"].apply(lambda x: ", ".join(x))
    )

    plt.figure(figsize=(14, 9))
    ax = sns.barplot(data=top_10_test_plot, x="test_lift", y="rule")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=5, fontsize=10)

    plt.title("Top 10 Association Rules by Test Lift")
    plt.xlabel("Test Lift")
    plt.ylabel("Association Rule")
    plt.xlim(0, top_10_test_plot["test_lift"].max() + 12)
    save_plot("Top 10 Association Rules by Test Lift.png")

    return train_rules, test_data


def recommend_products(
    basket: list[str],
    rules_df: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    basket = set(basket)

    matching_rules = rules_df[
        rules_df["antecedents"].apply(lambda items: items.issubset(basket))
    ].copy()

    matching_rules["recommended_products"] = matching_rules["consequents"].apply(
        lambda items: sorted(items - basket)
    )

    matching_rules = matching_rules[
        matching_rules["recommended_products"].apply(len) > 0
    ]

    matching_rules = matching_rules.sort_values(
        by=["confidence", "lift"], ascending=False
    )

    return matching_rules[
        ["antecedents", "recommended_products", "confidence", "lift"]
    ].head(top_n)


def validate_recommendations(
    train_rules: pd.DataFrame,
    test_data: pd.DataFrame,
) -> None:
    print("=" * 40)
    print("PRODUCT RECOMMENDATION AND VALIDATION")
    print("=" * 40)

    example_basket = ["HERB MARKER THYME"]
    recommendations = recommend_products(example_basket, train_rules)
    print("Example basket:", example_basket)
    print(recommendations)

    matching_test_baskets = test_data[test_data["HERB MARKER THYME"]]
    print(
        "\nTest transactions containing HERB MARKER THYME:",
        len(matching_test_baskets),
    )

    if len(matching_test_baskets) == 0:
        print("No matching test transactions; skipping validation plot.")
        recommendations.to_csv(
            DATA_OUT / "example_recommendations.csv", index=False
        )
        return

    labels = []
    hit_rates = []
    for product in recommendations["recommended_products"].explode().unique():
        count = int(matching_test_baskets[product].sum())
        rate = count / len(matching_test_baskets)
        label = product.replace("HERB MARKER ", "").title()
        labels.append(label)
        hit_rates.append(rate * 100)
        print(f"{product}: {count} transactions ({rate:.2%})")

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, hit_rates)
    plt.title("Recommendation Validation on Test Transactions")
    plt.xlabel("Recommended Products")
    plt.ylabel("Test Hit Rate (%)")
    plt.ylim(0, 105)

    for bar, rate in zip(bars, hit_rates):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{rate:.2f}%",
            ha="center",
        )

    save_plot("Recommendation Validation on Test Transactions.png")

    recommendations.to_csv(DATA_OUT / "example_recommendations.csv", index=False)
    print("\nRecommendation results saved successfully!")


def main() -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    PLOTS_OUT.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    explore_dataset(df)
    df_clean = clean_dataset(df)

    selected_features = ["InvoiceNo", "Description", "Quantity"]
    print("\nSelected features:", selected_features)
    print("Number of selected features:", len(selected_features))

    basket_data = df_clean[selected_features].copy()
    transaction_sizes = basket_data.groupby("InvoiceNo")["Description"].nunique()

    analyse_transactions(basket_data, transaction_sizes)

    basket_matrix = build_basket_matrix(basket_data)
    frequent_itemsets, rules = mine_rules(basket_matrix)

    plot_rules(rules)
    top_10_products = plot_top_products(basket_matrix)

    frequent_itemsets.to_csv(DATA_OUT / "frequent_itemsets.csv", index=False)
    rules.to_csv(DATA_OUT / "association_rules.csv", index=False)
    top_10_products.to_csv(DATA_OUT / "top_10_products.csv")
    print("\nAll results saved successfully!")

    train_rules, test_data = validate_on_test(basket_matrix)
    validate_recommendations(train_rules, test_data)

    print("\nDone. Tables are in", DATA_OUT)
    print("Figures are in", PLOTS_OUT)


if __name__ == "__main__":
    main()
