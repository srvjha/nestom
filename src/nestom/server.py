from fastapi import FastAPI
app = FastAPI()

@app.get("/hello")
def say_hello() -> dict[str, str]:
    return {"message":"hello wassup"}

@app.get("/health")
def health() -> dict[str, str]:
    return {"status":"ok"}