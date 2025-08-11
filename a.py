import socket
import sounddevice as sd
import numpy as np
from collections import deque
import threading
import time

# Configuración
HOST = '192.168.1.5'
PORT = 8080
CHUNK = 1024
FORMAT = np.int16
CHANNELS = 1
RATE = 16000
BUFFER_SIZE = 20
GAIN = 6.0
LIMITER_THRESHOLD = 0.9

class AudioProcessor:
    def __init__(self):
        print("Inicializando procesador de audio...")
        self.buffer = deque(maxlen=BUFFER_SIZE * CHUNK)
        self.stream = sd.OutputStream(
            samplerate=RATE,
            channels=CHANNELS,
            dtype=np.float32,
            blocksize=CHUNK,
            device=sd.default.device[1]
        )
        self.stream.start()
        self.lock = threading.Lock()
        self.last_level = 0.0

    def process_audio(self, data):
        try:
            audio = np.frombuffer(data, dtype=FORMAT)
            audio = audio.astype(np.float32) / 32768.0
            
            # Procesamiento de audio
            audio *= GAIN
            audio = np.clip(audio, -LIMITER_THRESHOLD, LIMITER_THRESHOLD)
            audio = np.convolve(audio, [0.1]*10, mode='same')
            
            with self.lock:
                self.buffer.extend(audio)
                
            # Monitoreo
            current_level = np.max(np.abs(audio))
            if abs(current_level - self.last_level) > 0.1:
                print(f"Nivel: {current_level:.2f} | Buffer: {len(self.buffer)/CHUNK:.1f} chunks")
                self.last_level = current_level
                
        except Exception as e:
            print(f"Error procesamiento: {e}")

    def play_audio(self):
        print("Iniciando reproducción...")
        while True:
            if len(self.buffer) >= CHUNK:
                with self.lock:
                    chunk = np.array(
                        [self.buffer.popleft() for _ in range(CHUNK)],
                        dtype=np.float32
                    )
                try:
                    self.stream.write(chunk)
                except Exception as e:
                    print(f"Error reproducción: {e}")
            else:
                sd.sleep(5)

def handle_client(conn, processor):
    print(f"Conexión desde {conn.getpeername()}")
    try:
        while True:
            data = conn.recv(CHUNK * 2)
            if not data:
                print("Cliente desconectado")
                break
            processor.process_audio(data)
            print(f"Recibido: {len(data)} bytes", end='\r')
    except Exception as e:
        print(f"\nError conexión: {e}")
    finally:
        conn.close()

def main():
    print("=== Servidor de Audio en Tiem Real ===")
    processor = AudioProcessor()
    player_thread = threading.Thread(target=processor.play_audio, daemon=True)
    player_thread.start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen(5)
        print(f"Escuchando en {HOST}:{PORT}")

        while True:
            conn, addr = s.accept()
            print(f"\nNueva conexión: {addr}")
            client_thread = threading.Thread(
                target=handle_client,
                args=(conn, processor),
                daemon=True
            )
            client_thread.start()

if __name__ == "__main__":
    main()