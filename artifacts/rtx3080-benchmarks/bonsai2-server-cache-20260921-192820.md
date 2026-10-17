# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8097/v1/chat/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prefill ms | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1552.0 | 2920.16 | 532.78 | 48.03 | 65.4% |
| populate | 1530.0 | 30.0 | 868.11 | 34.56 | 59.81 | 78.3% |
| cached | 1530.0 | 29.0 | 865.98 | 33.49 | 64.23 | 86.4% |

Cached request evaluates 1.87% as many prompt tokens as the cold request.
