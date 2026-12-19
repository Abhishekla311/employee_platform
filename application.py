import os
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.lld.inference_mediator import InferenceMediator

os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

app = FastAPI(title="MLSecOps Employee Intelligence Platform", version="2.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

mediator = InferenceMediator()

# --- Pydantic Schemas ---
class SalaryMLRequest(BaseModel):
    clean_name: str = Field(..., min_length=1, max_length=100)
    gender: str = Field(..., pattern="^(Male|Female)$")
    age: int = Field(..., ge=18, le=100)

class SalaryANNRequest(SalaryMLRequest):
    pf_number: str = Field(..., min_length=4, max_length=30)

class TransactionRequest(BaseModel):
    gender: str = Field(..., pattern="^(Male|Female)$")
    age: int = Field(..., ge=18, le=100)
    salary: float = Field(..., ge=0)

class BankStatusRequest(BaseModel):
    gender: str = Field(..., pattern="^(Male|Female)$")
    age: int = Field(..., ge=18, le=100)

class SequenceTextRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=300)

# --- Jinja2 Frontend Route ---
@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "title": "MLSecOps Employee Intelligence Platform",
            "lld_patterns": [
                "Thread-Safe Singleton",
                "Factory Pattern",
                "Strategy Pattern",
                "Null Object Fallback",
                "Mediator Guardrails",
                "SHA-256 Verified",
            ],
        },
    )

@app.get("/health")
def health_check():
    return {"status": "healthy", "ui": "Jinja2 Enabled"}

# --- API Endpoints (All routed through LLD InferenceMediator) ---
@app.post("/predict/ml/salary")
def predict_ml_salary(req: SalaryMLRequest):
    return mediator.execute_prediction("ml_salary", req.model_dump())

@app.post("/predict/ml/transaction")
def predict_ml_tx(req: TransactionRequest):
    return mediator.execute_prediction("ml_tx", req.model_dump())

@app.post("/predict/ann/salary")
def predict_ann_salary(req: SalaryANNRequest):
    return mediator.execute_prediction("ann_salary", req.model_dump())

@app.post("/predict/ann/bank-status")
def predict_ann_bank(req: BankStatusRequest):
    return mediator.execute_prediction("ann_bank", req.model_dump())

@app.post("/predict/rnn/many-to-many")
def predict_rnn_m2m(req: SequenceTextRequest):
    return mediator.execute_prediction("rnn_m2m", req.model_dump())

@app.get("/predict/rnn/one-to-many/{transaction_id}")
def predict_rnn_o2m(transaction_id: str):
    return mediator.execute_prediction("rnn_o2m", {"transaction_id": transaction_id})

@app.post("/predict/rnn/many-to-one")
def predict_rnn_m2o(req: SequenceTextRequest):
    return mediator.execute_prediction("rnn_m2o", req.model_dump())

@app.get("/predict/rnn/one-to-one/{transaction_id}")
def predict_rnn_o2o(transaction_id: str):
    return mediator.execute_prediction("rnn_o2o", {"transaction_id": transaction_id})

@app.post("/predict/ocr/screenshot")
async def predict_ocr_screenshot(file: UploadFile = File(...)):
    content = await file.read()
    return mediator.execute_prediction("ocr_screenshot", {"image_bytes": content})
