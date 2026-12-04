from model_pipeline import (
    prepare_data,
    train_model,
    log_experiment,
)


def main():
    x_train, x_test, y_train, y_test = prepare_data(
        "Churn_Modelling.csv"
    )

    for n_trees in [50, 100, 200]:
        print(f"\nTraining Random Forest with {n_trees} trees")

        model = train_model(
            x_train,
            y_train,
            n_estimators=n_trees,
        )

        log_experiment(model, x_test, y_test)


if __name__ == "__main__":
    main()
