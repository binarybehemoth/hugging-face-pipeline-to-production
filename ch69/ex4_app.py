"""Exercise 4: service.py with both int8 ONNX models."""
import ch69.service as service
from ch69.ex4_onnx import read_int8

service.read_tickets = read_int8       # used by lifespan and endpoint
app = service.app
