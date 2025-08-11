import socket
import struct
import sounddevice as sd
import numpy as np

# Configuración del servidor
SERVER_IP = "10.253.12.15"  # Cambia esto por la IP del servidor
SERVER_PORT = 9001
AUDIO_SIZE = 96000  # Tamaño del audio en bytes (3 segundos a 16 kHz, 16 bits)

# Configuración del micrófono
DURATION = 3  # Duración de la grabación en segundos
SAMPLE_RATE = 16000  # Frecuencia de muestreo (16 kHz)

def list_audio_devices():
    """Lista todos los dispositivos de entrada disponibles."""
    print("[INFO] Dispositivos de entrada disponibles:")
    devices = sd.query_devices()
    for idx, device in enumerate(devices):
        if device['max_input_channels'] > 0:  # Solo mostrar dispositivos de entrada
            print(f"{idx}: {device['name']}")
    print()

def select_audio_device():
    """Permite al usuario seleccionar un dispositivo de entrada."""
    list_audio_devices()
    while True:
        try:
            device_index = int(input("[INPUT] Selecciona el índice del dispositivo de entrada: "))
            device_info = sd.query_devices(device_index)
            if device_info['max_input_channels'] > 0:
                print(f"[INFO] Dispositivo seleccionado: {device_info['name']}")
                return device_index
            else:
                print("[ERROR] El dispositivo seleccionado no es válido. Intenta nuevamente.")
        except Exception as e:
            print(f"[ERROR] Entrada inválida: {e}. Intenta nuevamente.")

def generate_audio_from_microphone(device_index):
    """Captura audio desde el micrófono seleccionado."""
    print("[INFO] Grabando audio desde el micrófono...")
    try:
        # Capturar audio desde el micrófono seleccionado
        audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16', device=device_index)
        sd.wait()  # Esperar a que termine la grabación
        print("[INFO] Grabación completada.")
        
        # Convertir el audio a bytes
        audio_bytes = audio.flatten().tobytes()
        print(f"[DEBUG] Audio capturado: {len(audio_bytes)} bytes")
        return audio_bytes
    except Exception as e:
        print(f"[ERROR] Error al capturar audio desde el micrófono: {e}")
        return None

def send_audio_to_server(server_ip, server_port, device_index):
    """Captura audio desde el micrófono y lo envía al servidor."""
    try:
        # Capturar audio
        audio_data = generate_audio_from_microphone(device_index)
        if audio_data is None or len(audio_data) != AUDIO_SIZE:
            print("[ERROR] El audio capturado no tiene el tamaño esperado.")
            return
        
        # Conectar al servidor
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            print(f"[INFO] Conectando al servidor en {server_ip}:{server_port}...")
            client_socket.connect((server_ip, server_port))
            
            # Enviar tamaño del audio
            print("[INFO] Enviando tamaño del audio...")
            client_socket.sendall(struct.pack("I", len(audio_data)))
            
            # Enviar audio
            print("[INFO] Enviando audio...")
            client_socket.sendall(audio_data)
            
            # Recibir respuesta del servidor
            response = client_socket.recv(1024).decode()
            print(f"[INFO] Respuesta del servidor: {response}")
    except Exception as e:
        print(f"[ERROR] Error al enviar audio al servidor: {e}")

if __name__ == "__main__":
    # Seleccionar dispositivo de entrada
    selected_device = select_audio_device()
    
    # Enviar audio al servidor en un bucle
    while True:
        send_audio_to_server(SERVER_IP, SERVER_PORT, selected_device)