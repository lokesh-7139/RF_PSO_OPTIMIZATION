import matplotlib.pyplot as plt

def plot_power(y_test, y_pred):
    plt.figure()
    plt.plot(y_test.iloc[:,0].values)
    plt.xlabel("Sample Index")
    plt.ylabel("Power(MegaWatts)")
    plt.title("Actual Power")
    plt.show()

    plt.figure()
    plt.plot(y_pred[:,0], color='orange')
    plt.xlabel("Sample Index")
    plt.ylabel("Power(MegaWatts)")
    plt.title("Predicted Power")
    plt.show()

    plt.figure()
    plt.plot(y_test.iloc[:,0].values, label='Actual Power')
    plt.plot(y_pred[:,0], label='Predicted Power')
    plt.xlabel("Sample Index")
    plt.ylabel("Power(Megawatts)")
    plt.title("Actual vs Predicted Power")
    plt.legend()
    plt.show()

    error_pow = y_test.iloc[:,0].values - y_pred[:,0]

    plt.figure()
    plt.plot(error_pow, label='Power Error', color='red')
    plt.xlabel("Sample Index")
    plt.ylabel("Error(MW)")
    plt.title("Power Prediction Error")
    plt.legend()
    plt.show()


def plot_frequency(y_test, y_pred):
    plt.figure()
    plt.plot(y_test.iloc[:,1].values, label='Actual Frequency')
    plt.plot(y_pred[:,1], label='Predicted Frequency')
    plt.xlabel("Sample Index")
    plt.ylabel("Frequency(GHz)")
    plt.title("Actual vs Predicted Frequency")
    plt.legend()
    plt.show()

    plt.figure()
    plt.plot(y_test.iloc[:,1].values)
    plt.xlabel("Sample Index")
    plt.ylabel("Frequency(GHz)")
    plt.title("Actual Frequency")
    plt.show()

    plt.figure()
    plt.plot(y_pred[:,1], color='orange')
    plt.xlabel("Sample Index")
    plt.ylabel("Frequency(GHz)")
    plt.title("Predicted Frequency")
    plt.show()

    error_freq = y_test.iloc[:,1].values - y_pred[:,1]

    plt.figure()
    plt.plot(error_freq, label='Frequency Error', color='red')
    plt.xlabel("Sample Index")
    plt.ylabel("Error(GHz)")
    plt.title("Frequency Prediction Error")
    plt.legend()
    plt.show()


def plot_feature_importance(model, X):
    importances = model.feature_importances_

    plt.bar(X.columns, importances)
    plt.xticks(rotation=45)
    plt.title("Feature Importance")
    plt.show()