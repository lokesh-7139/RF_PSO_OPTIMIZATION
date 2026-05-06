from sklearn.metrics import mean_squared_error

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    mse_power = mean_squared_error(y_test.iloc[:,0], y_pred[:,0])
    mse_freq  = mean_squared_error(y_test.iloc[:,1], y_pred[:,1])

    print("MSE Power:", mse_power)
    print("MSE Frequency:", mse_freq)

    return y_pred