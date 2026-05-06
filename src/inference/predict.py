def predict(model, config):
    sample = [config["prediction"]["sample_input"]]
    pred = model.predict(sample)

    print("Predicted Power:", pred[0][0])
    print("Predicted Frequency:", pred[0][1])