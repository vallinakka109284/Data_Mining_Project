# ==============================
# 1. Import Required Libraries
# ==============================
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# 2. Load the CSV Datasets
# ==============================
df_a = pd.read_csv("Dataset_1.csv")
df_b = pd.read_csv("Dataset_2.csv")

# ==============================
# 3. Add Dataset Column
# ==============================
df_a["Dataset"] = "Dataset 1"
df_b["Dataset"] = "Dataset 2"

# ==============================
# 4. Combine the Datasets
# ==============================
combined_df = pd.concat([df_a, df_b], ignore_index=True)

print("Combined dataset shape:", combined_df.shape)

# ==============================
# 5. Text Processing (Feature Creation)
# ==============================

# Content length (number of words)
combined_df["Content_Length"] = combined_df["content"].apply(
    lambda x: len(str(x).split())
)

# Title length (number of words)
combined_df["Title_Length"] = combined_df["title"].apply(
    lambda x: len(str(x).split())
)

# ==============================
# 6. GRAPH 1: Fake vs Real News Count
# ==============================
label_count = combined_df["label"].value_counts()

plt.figure()
plt.bar(label_count.index, label_count.values)
plt.xlabel("Label (Real / Fake)")
plt.ylabel("Number of News Articles")
plt.title("Fake vs Real News Distribution")
plt.show()

# ==============================
# 7. GRAPH 2: Dataset-wise News Distribution
# ==============================
dataset_label = combined_df.groupby(["Dataset", "label"]).size().unstack()

plt.figure()
dataset_label.plot(kind="bar")
plt.xlabel("Dataset")
plt.ylabel("Number of Articles")
plt.title("Dataset-wise Fake vs Real News")
plt.show()

# ==============================
# 8. GRAPH 3: Average Content Length by Label
# ==============================
content_avg = combined_df.groupby("label")["Content_Length"].mean()

plt.figure()
plt.bar(content_avg.index, content_avg.values)
plt.xlabel("Label")
plt.ylabel("Average Word Count")
plt.title("Average Content Length (Real vs Fake)")
plt.show()

# ==============================
# 9. GRAPH 4: Average Title Length by Label
# ==============================
title_avg = combined_df.groupby("label")["Title_Length"].mean()

plt.figure()
plt.bar(title_avg.index, title_avg.values)
plt.xlabel("Label")
plt.ylabel("Average Title Word Count")
plt.title("Average Title Length (Real vs Fake)")
plt.show()

# ==============================
# 10. Save Combined Dataset
# ==============================
combined_df.to_csv("Combined_News_Dataset.csv", index=False)

print("Datasets combined and graphs generated successfully!")

# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# 2. Load Individual Datasets
# ==============================
df1 = pd.read_csv("Dataset_1.csv")
df2 = pd.read_csv("Dataset_2.csv")

# ==============================
# 3. Feature Engineering (Dataset 1)
# ==============================

df1["Content_Length"] = df1["content"].apply(lambda x: len(str(x).split()))
df1["Title_Length"] = df1["title"].apply(lambda x: len(str(x).split()))

# ==============================
# 4. GRAPH 1: Real vs Fake (Dataset 1)
# ==============================
label_count_1 = df1["label"].value_counts()

plt.figure()
plt.bar(label_count_1.index, label_count_1.values)
plt.xlabel("Label")
plt.ylabel("Number of Articles")
plt.title("Dataset 1: Real vs Fake News Count")
plt.show()

# ==============================
# 5. GRAPH 2: Avg Content Length (Dataset 1)
# ==============================
content_avg_1 = df1.groupby("label")["Content_Length"].mean()

plt.figure()
plt.bar(content_avg_1.index, content_avg_1.values)
plt.xlabel("Label")
plt.ylabel("Average Word Count")
plt.title("Dataset 1: Avg Content Length")
plt.show()

# ==============================
# 6. GRAPH 3: Avg Title Length (Dataset 1)
# ==============================
title_avg_1 = df1.groupby("label")["Title_Length"].mean()

plt.figure()
plt.bar(title_avg_1.index, title_avg_1.values)
plt.xlabel("Label")
plt.ylabel("Average Title Word Count")
plt.title("Dataset 1: Avg Title Length")
plt.show()

# =====================================================
# ================= DATASET 2 =========================
# =====================================================

# ==============================
# 7. Feature Engineering (Dataset 2)
# ==============================

df2["Content_Length"] = df2["content"].apply(lambda x: len(str(x).split()))
df2["Title_Length"] = df2["title"].apply(lambda x: len(str(x).split()))

# ==============================
# 8. GRAPH 4: Real vs Fake (Dataset 2)
# ==============================
label_count_2 = df2["label"].value_counts()

plt.figure()
plt.bar(label_count_2.index, label_count_2.values)
plt.xlabel("Label")
plt.ylabel("Number of Articles")
plt.title("Dataset 2: Real vs Fake News Count")
plt.show()

# ==============================
# 9. GRAPH 5: Avg Content Length (Dataset 2)
# ==============================
content_avg_2 = df2.groupby("label")["Content_Length"].mean()

plt.figure()
plt.bar(content_avg_2.index, content_avg_2.values)
plt.xlabel("Label")
plt.ylabel("Average Word Count")
plt.title("Dataset 2: Avg Content Length")
plt.show()

# ==============================
# 10. GRAPH 6: Avg Title Length (Dataset 2)
# ==============================
title_avg_2 = df2.groupby("label")["Title_Length"].mean()

plt.figure()
plt.bar(title_avg_2.index, title_avg_2.values)
plt.xlabel("Label")
plt.ylabel("Average Title Word Count")
plt.title("Dataset 2: Avg Title Length")
plt.show()

print("Individual dataset analysis completed successfully!")