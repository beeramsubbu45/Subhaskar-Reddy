"""Train, evaluate, tune and save the TensorFlow/Keras ANN salary regressor."""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras

DATA=Path("data/final_salary_dataset.csv")
MODEL_DIR=Path("models"); OUT=Path("outputs"); FIG=OUT/"figures"
MODEL_DIR.mkdir(exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
NUM=["experience_years"]
CAT=["job_title","education","skills","company_size","employment_type","location"]
TARGET="salary_usd"

def build_model(input_dim, learning_rate=0.001, neurons=128, hidden_layers=2):
    model=keras.Sequential([keras.layers.Input(shape=(input_dim,))])
    for _ in range(hidden_layers):
        model.add(keras.layers.Dense(neurons,activation="relu"))
        model.add(keras.layers.Dropout(0.15))
    model.add(keras.layers.Dense(1,activation="linear"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="mse",metrics=["mae"])
    return model

def main():
    if not DATA.exists(): raise FileNotFoundError("Run: python prepare_data.py")
    df=pd.read_csv(DATA).dropna(subset=[TARGET])
    X=df[NUM+CAT].copy(); y=df[TARGET].astype(float).values
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
    pre=ColumnTransformer([("num",numeric,NUM),("cat",categorical,CAT)],sparse_threshold=0)
    Xtr=pre.fit_transform(X_train).astype("float32")
    Xte=pre.transform(X_test).astype("float32")
    # Small, documented tuning experiment over hidden width and learning rate.
    best=None
    experiments=[]
    for neurons, lr in [(64,0.001),(128,0.001),(128,0.0005)]:
        tf.keras.utils.set_random_seed(42)
        model=build_model(Xtr.shape[1],learning_rate=lr,neurons=neurons)
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss",patience=12,restore_best_weights=True)]
        hist=model.fit(Xtr,y_train,validation_split=0.2,epochs=120,batch_size=32,verbose=0,callbacks=callbacks)
        val=float(min(hist.history["val_loss"]))
        experiments.append({"neurons":neurons,"learning_rate":lr,"best_validation_loss":val})
        if best is None or val<best[0]: best=(val,model,hist,neurons,lr)
    _,model,hist,neurons,lr=best
    pred=model.predict(Xte,verbose=0).ravel()
    metrics={"MAE":float(mean_absolute_error(y_test,pred)),
             "MSE":float(mean_squared_error(y_test,pred)),
             "RMSE":float(np.sqrt(mean_squared_error(y_test,pred))),
             "R2":float(r2_score(y_test,pred)),
             "test_rows":int(len(y_test)),"training_rows":int(len(y_train)),
             "neurons_per_hidden_layer":neurons,"hidden_layers":2,"learning_rate":lr,
             "data_note":"Metrics reflect the dataset in data/final_salary_dataset.csv. If it is the included synthetic demo dataset, results are not real-world evidence."}
    model.save(MODEL_DIR/"salary_ann.keras")
    joblib.dump(pre,MODEL_DIR/"preprocessor.joblib")
    with open(MODEL_DIR/"feature_columns.json","w") as f: json.dump(NUM+CAT,f,indent=2)
    with open(OUT/"metrics.json","w") as f: json.dump(metrics,f,indent=2)
    with open(OUT/"tuning_results.json","w") as f: json.dump(experiments,f,indent=2)
    plt.figure(); plt.plot(hist.history["loss"],label="Training Loss"); plt.plot(hist.history["val_loss"],label="Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.title("ANN Training and Validation Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG/"training_validation_loss.png",dpi=150); plt.close()
    plt.figure(); plt.scatter(y_test,pred,alpha=.6); lo=min(y_test.min(),pred.min()); hi=max(y_test.max(),pred.max())
    plt.plot([lo,hi],[lo,hi]); plt.xlabel("Actual salary (USD)"); plt.ylabel("Predicted salary (USD)")
    plt.title("Actual vs Predicted Salary"); plt.tight_layout(); plt.savefig(FIG/"actual_vs_predicted.png",dpi=150); plt.close()
    print(json.dumps(metrics,indent=2)); print("Saved models/salary_ann.keras and models/preprocessor.joblib")
if __name__=="__main__": main()
