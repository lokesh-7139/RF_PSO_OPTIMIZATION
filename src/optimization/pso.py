import numpy as np
from pyswarm import pso
import warnings

warnings.filterwarnings("ignore")

def optimize(model, X, config):
    target = config["pso"]["target_power"]

    def objective(x):
        x = np.array(x).reshape(1, -1)
        power = model.predict(x)[0][0]
        return (power - target)**2

    lb = X.min().values
    ub = X.max().values

    best_x, _ = pso(objective, lb, ub)

    best_x = np.array(best_x).reshape(1, -1)
    pred = model.predict(best_x)

    print("Best Inputs:", best_x)
    print("Predicted Power:", pred[0][0])
    print("Predicted Frequency:", pred[0][1])