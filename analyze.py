import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



plt.figure(figsize=(12, 6))
sns.barplot(x='주제분류_bin', y='대출건수', data=df_grouped, palette='viridis')
plt.title('Total Loan Count by Subject Category Bin (Bar Chart)')
plt.xlabel('Subject Category Bin')
plt.ylabel('Total Loan Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()