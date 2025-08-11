#include <WiFi.h>
#include <WiFiClient.h>

// Configuración WiFi
const char* ssid = "TREJOS";          // Cambia por el nombre de tu red WiFi
const char* password = "Leonardo";  // Cambia por la contraseña de tu red WiFi

// Configuración del servidor proxy
const char* proxy_host = "192.168.1.5";  // Dirección IP del proxy
const int proxy_port = 8080;             // Puerto del proxy

// Configuración de audio
#define AUDIO_PIN 34  // Pin del micrófono (ADC)
#define SAMPLE_RATE 16000  // Frecuencia de muestreo (16 kHz)
#define DURATION 3         // Duración del audio en segundos
#define MAX_REQUESTS 7     // Máximo de peticiones antes de reconectar

WiFiClient client;

void setup() {
  Serial.begin(115200);
  pinMode(AUDIO_PIN, INPUT);

  // Conectar a WiFi
  conectarWiFi();
}

void loop() {
  int peticiones_realizadas = 0;

  while (peticiones_realizadas < MAX_REQUESTS) {
    // Capturar audio
    Serial.println("Grabando audio...");
    uint16_t audio_data[SAMPLE_RATE * DURATION];
    capturarAudio(audio_data, SAMPLE_RATE * DURATION);

    // Enviar audio al proxy
    if (enviarAudio(audio_data, SAMPLE_RATE * DURATION)) {
      peticiones_realizadas++;
    } else {
      Serial.println("Error al enviar audio. Reconectando...");
      break;
    }

    delay(1000);  // Esperar 1 segundo antes de la siguiente petición
  }

  // Desconectar y reconectar después de 7 peticiones
  Serial.println("Límite de peticiones alcanzado. Reconectando...");
  client.stop();
  delay(3000);  // Esperar 3 segundos antes de reconectar
}

void conectarWiFi() {
  Serial.print("Conectando a WiFi...");
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.print(".");
  }

  Serial.println("\nConexión WiFi establecida.");
  Serial.print("Dirección IP: ");
  Serial.println(WiFi.localIP());
}

void capturarAudio(uint16_t* buffer, size_t length) {
  for (size_t i = 0; i < length; i++) {
    buffer[i] = analogRead(AUDIO_PIN);  // Leer datos del micrófono
    delayMicroseconds(1000000 / SAMPLE_RATE);  // Ajustar frecuencia de muestreo
  }
}

bool enviarAudio(uint16_t* audio_data, size_t length) {
  if (!client.connect(proxy_host, proxy_port)) {
    Serial.println("Error al conectar con el proxy.");
    return false;
  }

  // Enviar tamaño del audio (en bytes)
  uint32_t audio_size = length * sizeof(uint16_t);
  client.write((uint8_t*)&audio_size, sizeof(audio_size));

  // Enviar datos de audio
  client.write((uint8_t*)audio_data, audio_size);

  // Esperar respuesta del proxy
  String respuesta = client.readStringUntil('\n');
  Serial.print("Respuesta del proxy: ");
  Serial.println(respuesta);

  return true;
}