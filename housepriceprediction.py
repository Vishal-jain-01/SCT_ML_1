import pandas as pd

# Load training data
try:
	df = pd.read_csv("train.csv")
except FileNotFoundError:
	print(" 'train.csv' file not found. Please make sure the file exists in the working directory.")
	exit(1)

# Preview
print(df.head())
df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath']

data = df[['GrLivArea', 'BedroomAbvGr', 'TotalBathrooms', 'SalePrice']]

print(data.isnull().sum())
data = data.dropna()


import seaborn as sns
import matplotlib.pyplot as plt

sns.pairplot(data)
plt.show()

print(data.corr())



from sklearn.model_selection import train_test_split

X = data[['GrLivArea', 'BedroomAbvGr', 'TotalBathrooms']]
y = data['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse}")
print(f"R² Score: {r2}")

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

new_house = [[1655, 3, 2.5]]
new_house_scaled = scaler.transform(new_house)
predicted_price = model.predict(new_house_scaled)
print(f"Predicted Price: ${predicted_price[0]:,.2f}")
