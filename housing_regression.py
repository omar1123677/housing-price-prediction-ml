# %% Cell 1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# %% Cell 2
pd.set_option("display.max_columns", 30)
df = pd.read_csv("/content/Housing_1.csv")
df.head()

# %% Cell 3
df.shape

# %% Cell 4
df.info()

# %% Cell 5
df.describe()

# %% Cell 6
df.isna().sum()

# %% Cell 7
df = df.drop("Unnamed: 0", axis=1)
df.head()

# %% Cell 8
X = df.drop("price", axis=1)
y = df["price"]

# %% Cell 9
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# %% Cell 10
model = DecisionTreeRegressor(
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# %% Cell 11
y_pred = model.predict(X_test)
