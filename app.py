from fastapi import FastAPI
import joblib
import pandas as pd
app=FastAPI(title="Bank Deposit prediction API")
model=joblib.load("model.pkl")
columns=joblib.load("columns.pkl")
@app.get("/")
def home():
    return{"message":"Bank Deposit API is Running!"}
@app.post("/predict")
def predict(data:dict):   
    df=pd.DataFrame([0]*len(columns),index=columns).T
    for key,value in data.items():
        if key in df.columns:
            df.loc[0,key]=value
    if 'job' in data:       
            col=f"job_{data['job']}"
            if col in df.columns:
                df.loc[0,col]=1
            predicition=int(model.predict(df)[0])    
            prob=float(model.predict_proba(df)[0][1])
            return {
                "prediction": predicition,
                "result":"yes- deposit yes" if predicition == 1 else "No- deposit no",
                "probability": round(prob, 3)
    }
            
                
                