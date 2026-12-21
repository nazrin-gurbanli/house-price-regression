from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
import pandas as pd
from sklearn.metrics import root_mean_squared_error 

def get_data():
    housing=fetch_california_housing(as_frame=True)
    df=housing.frame
    X=housing.data
    y=housing.target
    return train_test_split(X,y,test_size=0.2,random_state=42)

if __name__=="__main__":
    X_train,X_test,y_train,y_test=get_data()
    print("train: ", X_train.shape," |||| test: ",X_test.shape)
    print("\n ",round(y_train.mean(),3),"|||| test: ",round(y_test.mean(),3))

    baseline=DummyRegressor(strategy="mean")
    baseline.fit(X_train,y_train)

    rmse_train=root_mean_squared_error(y_train,baseline.predict(X_train))
    rmse_test=root_mean_squared_error(y_test,baseline.predict(X_test))
    print("\n baseline train rmse: ",round(rmse_train,3),"|||| test: ",round(rmse_test,3))
    print("\n sapmasi (train): ",round(y_train.std(),3),"|||| test: ",round(y_test.std(),3))