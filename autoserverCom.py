import subprocess

puertos = [9001, 9002, 9003]  # Lista de puertos para los servidores

procesos = []
try:
    for puerto in puertos:
        print(f"Iniciando servidor en el puerto {puerto}...")
        proceso = subprocess.Popen(["python", "serverCom.py", str(puerto)])
        procesos.append(proceso)

    print("Todos los servidores están en ejecución. Presiona Ctrl+C para detenerlos.")
    for proceso in procesos:
        proceso.wait()
except KeyboardInterrupt:
    print("Deteniendo servidores...")
    for proceso in procesos:
        proceso.terminate()