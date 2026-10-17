# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8097/v1/chat/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prefill ms | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1552.0 | 2930.60 | 530.76 | 47.68 | 65.4% |
| populate | 1530.0 | 30.0 | 868.21 | 34.55 | 59.42 | 78.3% |
| cached | 1530.0 | 29.0 | 866.98 | 33.45 | 56.79 | 71.3% |

Cached request evaluates 1.87% as many prompt tokens as the cold request.
