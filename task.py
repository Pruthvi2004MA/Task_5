
import pandas as ps
import matplotlib.pyplot as ma
import seaborn as sns
sns.set(style="whitegrid")
df=ps.read_csv("train.csv")
df.head()
df.info()
df.describe()
#Target Variable Analysis
df['Survived'].value_counts()
sns.countplot(x='Survived', data=df)
ma.title("Survival Count")
ma.show()
#Survival by Gender
sns.countplot(x='Sex',data=df)
ma.title("Survival by Gender")
ma.xticks([0,1],['not survived','survived'])
ma.xlabel("Survival Status")
ma.show()
#Survival by Passenger Class
sns.countplot(x='Pclass',hue='Survived',data=df)
ma.title("Survival by Passenger Class")
ma.show()
#Age Distribution (Histogram)
df['Age'].hist(bins=30)
ma.title("Age Distribution of Passengers")
ma.xlabel("Age")
ma.ylabel("Count")
ma.show()
#Age vs Survival
sns.boxplot(x='Survived', y='Age', data=df)
ma.title("Age vs Survival")
ma.show()
#Correlation Heatmap
ma.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
ma.title("Correlation Heatmap")
ma.show()
