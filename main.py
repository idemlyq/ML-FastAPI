
from fastapi import FastAPI

# Создаем приложение FastAPI
app = FastAPI()


# Главный эндпоинт
@app.get("/")
def home():
    return {"message": "ml churn service is running"}

