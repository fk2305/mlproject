import os
import sys

import pandas as pd
import numpy as np
import dill

from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, model):
    try:
        report = {}
        for i in range(len(model)):
            model_name = list(model.keys())[i]
            model_obj = list(model.values())[i]

            # Train model
            model_obj.fit(X_train, y_train)

            # Predict testing data
            y_test_pred = model_obj.predict(X_test)

            # Get r2 score for test data
            test_model_score = r2_score(y_test, y_test_pred)

            report[model_name] = test_model_score

        return report

    except Exception as e:
        raise CustomException(e, sys)