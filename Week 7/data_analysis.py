import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    try:
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        df = pd.read_csv(url)
        print("✅ Dataset loaded successfully!")
    except FileNotFoundError:
        print("❌ File not found.")
        return
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    print("\nFirst 5 rows:\n", df.head())
    print("\nInfo:\n")
    print(df.info())
    print("\nMissing values:\n", df.isnull().sum())

    df = df.dropna()

    print("\nSummary statistics:\n", df.describe())
    print("\nAverage sepal length per species:\n", df.groupby("species")["sepal_length"].mean())

    # Plots
    sns.set(style="whitegrid")

    # Line chart
    plt.plot(df.index, df["sepal_length"], color="orange", label="Sepal Length")
    plt.title("Sepal Length Trend Over Samples")
    plt.xlabel("Sample Index")
    plt.ylabel("Sepal Length (cm)")
    plt.legend()
    plt.show()

    # Bar chart
    df.groupby("species")["petal_length"].mean().plot(kind="bar", color=["purple","green","blue"])
    plt.title("Average Petal Length per Species")
    plt.xlabel("Species")
    plt.ylabel("Average Petal Length (cm)")
    plt.show()

    # Histogram
    plt.hist(df["sepal_width"], bins=15, color="skyblue", edgecolor="black")
    plt.title("Distribution of Sepal Width")
    plt.xlabel("Sepal Width (cm)")
    plt.ylabel("Frequency")
    plt.show()

    # Scatter plot
    sns.scatterplot(data=df, x="sepal_length", y="petal_length", hue="species", palette="Set2")
    plt.title("Sepal Length vs Petal Length by Species")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.legend(title="Species")
    plt.show()

if __name__ == "__main__":
    main()
