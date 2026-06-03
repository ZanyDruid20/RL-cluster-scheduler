import json
import socket

from bridge import build_default_workers, submit_job
from cluster.queue import JobQueue
from cluster.runtime import build_scheduler

HOST = "127.0.0.1"
PORT = 5000

job_queue = JobQueue()
workers = build_default_workers()

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind((HOST, PORT))
    s.listen()
    print(f"Server listening on {HOST}:{PORT}")
    conn, addr = s.accept()
    with conn:
        print(f"Connected by {addr}")
        while True:
            data = conn.recv(1024)
            if not data:
                break
            job_json = json.loads(data.decode())
            print(f"Received Job Data: {job_json}")
            scheduler = build_scheduler(job_json.get("scheduler", "fifo"))
            result = submit_job(job_json, job_queue, scheduler, workers)
            print(
                f"Queued jobs: {job_queue.queue_size()} | "
                f"Assigned worker: {result['assigned_worker']}"
            )
            conn.sendall(json.dumps(result).encode())
