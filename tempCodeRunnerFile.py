

print(data.corr())



from sklearn.model_selection import train_test_split

X = data[['GrLivArea', 'BedroomAbvGr', 'TotalBathrooms']]
y = data['SalePrice']