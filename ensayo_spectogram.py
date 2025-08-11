import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def generar_espectrograma(audio_bytes, output_image_path, sr=16000):
    try:
        # Convertir a numpy array
        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        audio /= 32768.0  # Normalizar a [-1, 1]
        
        # Verificar silencio
        if np.max(np.abs(audio)) < 0.01:
            print("Audio silencioso detectado")
            return False

        # Configurar figura
        plt.figure(figsize=(8, 4), dpi=150)
        plt.axis('off')
        
        # Parámetros del espectrograma
        n_fft = 2048
        hop_length = 512
        n_mels = 128
        
        S = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            fmax=8000
        )
        
        S_db = librosa.power_to_db(S, ref=np.max, top_db=70)
        
        # Mostrar espectrograma invertido
        librosa.display.specshow(
            S_db,
            sr=sr,
            hop_length=hop_length,
            x_axis='time',
            y_axis='mel',
            cmap='gray_r',  # Invertido
            vmin=-70,
            vmax=0
        )
        
        plt.savefig(output_image_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        return True
        
    except Exception as e:
        print(f"Error espectrograma: {str(e)}")
        return False