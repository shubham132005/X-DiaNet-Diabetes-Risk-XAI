# Model Checkpoints Directory

Place your pre-trained checkpoint files extracted from `checkpoints_backup.zip` directly in this folder before deploying to Streamlit Community Cloud:

- `D2_DPD100K_meta.joblib`, `D2_DPD100K_resnet.pt`, `D2_DPD100K_xdianet.pt`
- `D1_BRFSS2015_meta.joblib`, `D1_BRFSS2015_resnet.pt`, `D1_BRFSS2015_xdianet.pt`
- `D1_CDV1_meta.joblib`, `D1_CDV1_resnet.pt`, `D1_CDV1_xdianet.pt`
- `D2_CDV2_meta.joblib`, `D2_CDV2_resnet.pt`, `D2_CDV2_xdianet.pt`
- *(Optional)* `D3_Hospitals130_meta.joblib`, `D3_Hospitals130_resnet.pt`, `D3_Hospitals130_xdianet.pt`

Once pushed to GitHub, the deployed Streamlit web app loads these weights immediately at startup with zero retraining.
