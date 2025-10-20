import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Download latest version
path = kagglehub.dataset_download("kazanova/sentiment140")
print("Path to dataset files:", path)

# Load the dataset
# Sentiment140 has 6 columns: target, ids, date, flag, user, text
# Column names are not in the CSV, so we need to specify them
column_names = ['target', 'ids', 'date', 'flag', 'user', 'text']

# The dataset uses encoding 'latin-1' or 'ISO-8859-1'
df = pd.read_csv(f"{path}/training.1600000.processed.noemoticon.csv",
                 encoding='latin-1',
                 names=column_names)

print("\n" + "="*80)
print("DATASET CHARACTERISTICS")
print("="*80)

# 1. Basic Information
print("\n1. BASIC INFORMATION:")
print(f"   Dataset Shape: {df.shape}")
print(f"   Number of Rows: {df.shape[0]}")
print(f"   Number of Columns: {df.shape[1]}")

# 2. Column Names and Data Types
print("\n2. COLUMNS AND DATA TYPES:")
print(df.dtypes)

# 3. First Few Rows
print("\n3. FIRST 5 ROWS:")
print(df.head())

# 4. Missing Values
print("\n4. MISSING VALUES:")
print(df.isnull().sum())
print(f"   Total Missing Values: {df.isnull().sum().sum()}")

# 5. Target Distribution (Sentiment Classes)
print("\n5. SENTIMENT DISTRIBUTION:")
print(df['target'].value_counts())
print("\n   Note: 0 = Negative, 4 = Positive")

# Convert target from 0,4 to 0,1 for binary classification
df['sentiment'] = df['target'].map({0: 0, 4: 1})
print("\n   After mapping (0=Negative, 1=Positive):")
print(df['sentiment'].value_counts())

# 6. Statistical Summary
print("\n6. STATISTICAL SUMMARY:")
print(df.describe())

# 7. Text Length Analysis
df['text_length'] = df['text'].apply(len)
print("\n7. TEXT LENGTH STATISTICS:")
print(f"   Average Text Length: {df['text_length'].mean():.2f} characters")
print(f"   Minimum Text Length: {df['text_length'].min()} characters")
print(f"   Maximum Text Length: {df['text_length'].max()} characters")
print(f"   Median Text Length: {df['text_length'].median():.2f} characters")

# 8. Sample Texts
print("\n8. SAMPLE TEXTS:")
print("\n   Negative Sentiment Examples:")
for i, text in enumerate(df[df['sentiment'] == 0]['text'].head(3), 1):
    print(f"   {i}. {text}")

print("\n   Positive Sentiment Examples:")
for i, text in enumerate(df[df['sentiment'] == 1]['text'].head(3), 1):
    print(f"   {i}. {text}")

# 9. 80/20 Train-Test Split
print("\n" + "="*80)
print("TRAIN-TEST SPLIT (80/20)")
print("="*80)

X = df['text']  # Features (text data)
y = df['sentiment']  # Target (sentiment labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # Ensures balanced distribution in both sets
)

print(f"\nOriginal Dataset Size: {len(df)}")
print(f"Training Set Size: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
print(f"Test Set Size: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")

print(f"\nTraining Set Sentiment Distribution:")
print(y_train.value_counts())
print(f"  Negative: {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.1f}%)")
print(f"  Positive: {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.1f}%)")

print(f"\nTest Set Sentiment Distribution:")
print(y_test.value_counts())
print(f"  Negative: {(y_test == 0).sum()} ({(y_test == 0).sum()/len(y_test)*100:.1f}%)")
print(f"  Positive: {(y_test == 1).sum()} ({(y_test == 1).sum()/len(y_test)*100:.1f}%)")

# 10. Visualization of Data Characteristics
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

# Create a figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Sentiment140 Dataset Characteristics', fontsize=16, fontweight='bold')

# Plot 1: Sentiment Distribution
sentiment_counts = df['sentiment'].value_counts()
axes[0, 0].bar(['Negative (0)', 'Positive (1)'], sentiment_counts.values, color=['red', 'green'])
axes[0, 0].set_title('Sentiment Distribution')
axes[0, 0].set_ylabel('Count')
axes[0, 0].set_xlabel('Sentiment Class')
for i, v in enumerate(sentiment_counts.values):
    axes[0, 0].text(i, v, str(v), ha='center', va='bottom')

# Plot 2: Text Length Distribution
axes[0, 1].hist(df['text_length'], bins=50, color='skyblue', edgecolor='black')
axes[0, 1].set_title('Text Length Distribution')
axes[0, 1].set_xlabel('Text Length (characters)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].axvline(df['text_length'].mean(), color='red', linestyle='--', label=f'Mean: {df["text_length"].mean():.0f}')
axes[0, 1].legend()

# Plot 3: Train-Test Split Distribution
split_data = pd.DataFrame({
    'Dataset': ['Training', 'Test'],
    'Size': [len(X_train), len(X_test)]
})
axes[1, 0].pie(split_data['Size'], labels=split_data['Dataset'], autopct='%1.1f%%',
               colors=['lightblue', 'lightcoral'], startangle=90)
axes[1, 0].set_title('Train-Test Split (80/20)')

# Plot 4: Text Length by Sentiment
df.boxplot(column='text_length', by='sentiment', ax=axes[1, 1])
axes[1, 1].set_title('Text Length by Sentiment')
axes[1, 1].set_xlabel('Sentiment (0=Negative, 1=Positive)')
axes[1, 1].set_ylabel('Text Length (characters)')
plt.sca(axes[1, 1])
plt.xticks([1, 2], ['Negative (0)', 'Positive (1)'])

plt.tight_layout()
plt.savefig('dataset_characteristics.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'dataset_characteristics.png'")

plt.show()

print("\n" + "="*80)
print("DATA LOADING AND EXPLORATION COMPLETE!")
print("="*80)
print("\nNext Steps:")
print("1. Text Preprocessing (remove punctuation, stop words, etc.)")
print("2. TF-IDF Vectorization")
print("3. Train Logistic Regression Model")
print("4. Evaluate Model Performance")
