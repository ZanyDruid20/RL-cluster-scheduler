import socket
import json
import sys


HOST = "127.0.0.1"
PORT = 5000


def get_scheduler_name():
    if len(sys.argv) > 1:
        return sys.argv[1]
    print("Choose scheduler: fifo, roundrobin, resource_aware")
    value = input("Scheduler [fifo]: ").strip()
    return value or "fifo"


job_data = {
    "job_id": 1001,
    "cpu_required": 2,
    "memory_required": 4,
    "runtime": 5,
    "scheduler": get_scheduler_name(),
}


with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.connect((HOST, PORT))
    message = json.dumps(job_data)
    s.sendall(message.encode())
    response = s.recv(1024)
    print(json.loads(response.decode()))