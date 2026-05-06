from src.utils.io import save_model, load_config
from src.data.preprocess import load_and_clean_data, split_features_targets
from src.models.train import train_model
from src.evaluation.evaluate import evaluate_model
from src.optimization.pso import optimize
from src.inference.predict import predict
from src.visualization.plots import plot_power, plot_frequency, plot_feature_importance


def main():
    config = load_config()

    df = load_and_clean_data(config)
    X, y = split_features_targets(df)

    model, X_train, X_test, y_train, y_test = train_model(X, y, config)

    y_pred = evaluate_model(model, X_test, y_test)


    plot_power(y_test, y_pred)
    plot_frequency(y_test, y_pred)
    plot_feature_importance(model, X)

    save_model(model, "models/random_forest.pkl")

    predict(model, config)
    optimize(model, X, config)


if __name__ == "__main__":
    main()