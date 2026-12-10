# Pixel Pulse - Offline AI Screening Aid for Rural PHCs

100% offline clinical screening workbench for Diabetic Retinopathy (DR) and Skin Lesion Triage, designed for rural Primary Health Centres (PHCs) in Karnataka.

## Key Features
- Offline ONNX Inference (CPU):
  - Retina (DR) Ensemble (dr_b0 + dr_b3): 0.895 QWK, 95% sensitivity / 90% specificity at cut-off 1.2.
  - 8-Class Skin Model (skin_b0): Trained on HAM10000 + PAD-UFES-20 (0.954 combined AUC, 0.966 smartphone AUC) with safety cut-off 0.04066.
  - 3-Class Offline Gatekeeper (gatekeeper.onnx): Rejects non-medical photos and cross-modality swaps (100% validation accuracy).
- Explainable Visual Proof: Interactive Split-Compare Grad-CAM heatmaps.
- 1-Page A4 Patient & Referral PDFs: Plain-language explanations (What Has Happened, Why & How This Happens, and Consult Doctor / Next Steps).
- Bilingual UI (English + Kannada) + Local SQLite History + Active Learning Doctor Feedback Loop.

## Run Locally (Windows PowerShell)

    cd backend
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Then open http://127.0.0.1:8000 in your browser.
