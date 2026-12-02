1D CNN - Unknown Signal Parameter Estimator

1) Export your trained Colab model:
   model.save('sine_cnn_model.keras')
   from google.colab import files
   files.download('sine_cnn_model.keras')

2) Put sine_cnn_model.keras in this folder beside app.py.
3) Install: pip install -r requirements.txt
4) Run: streamlit run app.py

Upload a CSV with t and y columns. The app does not ask for a or omega.
Current model assumptions: 101 points over 0–10 seconds, amplitude 1–10,
angular frequency 1–10 rad/s, pure sine signal with optional small noise.
The app resamples input to 101 points and requires approximately 10 seconds
of data. It uses no FFT. Phase is estimated by time-domain least squares
only for plotting the reconstructed waveform.
