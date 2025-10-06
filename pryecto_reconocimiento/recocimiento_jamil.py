import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
import json
import os
import sys 

UMBRAL_SIMILITUD = 0.60
MAX_FALLOS = 3

def grabar_voz(nombre_archivo="mi_voz.wav", duracion=15):
    print("--- 🎙️ INICIANDO GRABACIÓN DE REFERENCIA ---")
    try:
        frecuencia_muestreo = 44100
        print(f"Grabando por {duracion} segundos. Hable claramente...")
        grabacion = sd.rec(int(duracion * frecuencia_muestreo), samplerate=frecuencia_muestreo, channels=2, dtype='int16')
        sd.wait()
        write(nombre_archivo, frecuencia_muestreo, grabacion)
        print(f"✅ Grabación terminada y guardada en {nombre_archivo}")
        return True
    except Exception:
        print(" ERROR: Fallo crítico durante la grabación. Verifique su micrófono.")
        sys.exit(1)


def verificar_y_transcribir(nombre_archivo_referencia="mi_voz.wav"):

    try:
        from vosk import Model, KaldiRecognizer
        from resemblyzer import VoiceEncoder, preprocess_wav
    except ImportError:
        print(" ERROR: Faltan librerías críticas.")
        sys.exit(1)

    try:
        model = Model("model")
        rec = KaldiRecognizer(model, 16000)
        encoder = VoiceEncoder()

        print("Cargando perfil de voz...")
        your_voice = preprocess_wav(nombre_archivo_referencia)
        your_embedding = encoder.embed_utterance(your_voice)
        print("Voz de Jamil cargada.")
    except Exception:
        print(" ERROR: Fallo al cargar modelos .")
        sys.exit(1)

    samplerate = 16000
    fallos_consecutivos = 0
    acceso_concedido = False

    try:
        with sd.InputStream(samplerate=samplerate, channels=1, dtype='float32') as stream: 
            print(f"🎧 Escuchando... (Verificando Usuario | Umbral: > {UMBRAL_SIMILITUD})")
            
            while True:
                data, _ = stream.read(4000)
                data_bytes = (data * 32767).astype(np.int16).tobytes()

                if rec.AcceptWaveform(data_bytes):
                    result = json.loads(rec.Result())
                    text = result.get("text", "")
                    
                    if not text: continue
                    
                    if acceso_concedido:
                        if "adiós skynet" in text.lower():
                            print("\n👋 Comandante recibido. Hasta pronto jefe.")
                            sys.exit(0)
                            
                        print(f"✅ Escuchando...: {text}")
                        continue
                    
                    audio_np = data.flatten()
                    try:
                        embedding = encoder.embed_utterance(audio_np)
                        similarity = np.dot(your_embedding, embedding)

                        if similarity > UMBRAL_SIMILITUD: 
                            print(f"\n🟢 ACCESO CONCEDIDO (Similitud: {similarity:.2f}).")
                            acceso_concedido = True 
                            print("💻 ESCUCHANDO MODO ACCESO. Skynet a tus órdenes...")
                        else:
                            fallos_consecutivos += 1
                            print(f"(Ignorado | Similitud: {similarity:.2f} | Fallos: {fallos_consecutivos}/{MAX_FALLOS})")

                            if fallos_consecutivos >= MAX_FALLOS:
                                print(f"\n VOZ RECHAZADA - {MAX_FALLOS} Skynet ATACARA!0. Cerrando.")
                                sys.exit(1) 

                    except Exception:
                        pass 
                         
    except Exception:
        sys.exit(1)
        

def main():

    nombre_archivo_referencia = "mi_voz.wav"
    
    print("--- INICIO DEL PROGRAMA DE VOZ ---")

    if not os.path.exists(nombre_archivo_referencia):
        grabar_voz(nombre_archivo=nombre_archivo_referencia, duracion=15) 
    else:
        print(f"✅ Archivo de voz de referencia '{nombre_archivo_referencia}' encontrado.")

    if os.path.exists(nombre_archivo_referencia):
        verificar_y_transcribir(nombre_archivo_referencia)
        
    print("--- FIN DEL PROGRAMA DE VOZ ---")

if __name__ == "__main__":
    main()