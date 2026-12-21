from sklearn.datasets import fetch_california_housing
import pandas as pd 

housing=fetch_california_housing(as_frame=True)
df=housing.frame

print("olcusu",df.shape)
print(list(df.columns))
print(df.head())
print(df.isnull().sum())
print(df.describe().round(2))
